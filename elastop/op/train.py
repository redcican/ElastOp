"""Trains the operator-predicting network through the coarse spectral solver (multiple shooting: every window
starts from a reference state at a random stored frame), and reports full-trajectory errors on unseen media
against the classical coarse models (point-sampled, Voigt, Reuss) on the same grid."""
import argparse, json, math, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
from op import spectral as S, data as D
from op.model import CoeffNet, wave_speed, tight_speed

p = argparse.ArgumentParser()
p.add_argument("--name", required=True); p.add_argument("--data", nargs="+", required=True); p.add_argument("--device", default="cuda:0")
p.add_argument("--nc", type=int, default=64); p.add_argument("--nf", type=int, default=512); p.add_argument("--epochs", type=int, default=30); p.add_argument("--batch", type=int, default=8)
p.add_argument("--window", type=int, default=2); p.add_argument("--lr", type=float, default=3e-4); p.add_argument("--val_every", type=int, default=2)
p.add_argument("--quad", type=int, default=1); p.add_argument("--stencil", type=int, default=1); p.add_argument("--init", default=""); p.add_argument("--cgrid", type=int, default=0, help="size of the coefficient grid if not quad * nc (needs --quad > 1)")
p.add_argument("--no_density", action="store_true"); p.add_argument("--isotropic", action="store_true"); p.add_argument("--limit", type=int, default=0); p.add_argument("--frac", type=float, default=1.0, help="fraction of the training media of every part"); p.add_argument("--seed", type=int, default=0); p.add_argument("--save_every", type=float, default=150.0, help="seconds between saves of the state inside an epoch"); p.add_argument("--resume", action="store_true", help="continue from runs/<name>/state.pt if it exists"); p.add_argument("--tight", action="store_true", help="time step at 60 % of the stability limit of the operator, for every model")
a = p.parse_args()
dev = a.device
torch.manual_seed(a.seed)
out = os.path.join("runs", a.name); os.makedirs(out, exist_ok=True)
train, val = D.SourceSet(a.data, "train", limit=a.limit or None, frac=a.frac), D.SourceSet(a.data, "val", limit=(a.limit // 4) or None)
loader = torch.utils.data.DataLoader(train, batch_size=a.batch, shuffle=True, drop_last=True, num_workers=4)
vloader = torch.utils.data.DataLoader(val, batch_size=a.batch, shuffle=False, num_workers=2)
model = CoeffNet(factor=a.nf // a.nc, density=not a.no_density, anisotropic=not a.isotropic, stencil=a.stencil, quad=a.quad, cgrid=a.cgrid).to(dev)
if a.init:                                                                       # warm start; head channels the checkpoint lacks stay at zero
    sd = torch.load(a.init, map_location=dev); own = model.state_dict()
    for k, v in sd.items():
        if own[k].shape == v.shape:
            own[k] = v
        else:
            own[k][:v.shape[0]] = v
    model.load_state_dict(own)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
total, warm = a.epochs * len(loader), max(1, int(0.05 * a.epochs * len(loader)))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, i / total))))
T = train.F[0].shape[1] - 1
dtf = train.t_total / T
print(f"{a.name}: {sum(q.numel() for q in model.parameters()) / 1e6:.2f} M parameters, {len(train)} training and {len(val)} validation trajectories, coarse grid {a.nc}^2", flush=True)
strain = lambda q: torch.stack([S.grad(q[:, i, 2:]) for i in range(q.shape[1])], 1)
rms = lambda q: q.flatten(2).norm(dim=2).pow(2).mean(dim=1, keepdim=True).sqrt()


def roll(u, v, C, ri, frames, **kw):
    """coarse solve; models without a density field use the Fourier-space stepper (same scheme)"""
    return (S.rollout_fast if ri is None else S.rollout)(u, v, C, ri, frames, dtf, tight_speed(C, ri, u.shape[-1]) if a.tight else wave_speed(C, ri), **kw)


def prep(b):
    ref = S.lowpass(b["fields"].to(dev), a.nc)                                   # [B, T + 1, 4, nc, nc]
    return b["s"].to(dev), ref, S.lowpass(b["force"].to(dev), a.nc), b["f0"].to(dev), (rms(ref[:, 1:, :2]), rms(strain(ref[:, 1:])))


def err(y, r, sc):
    """relative L2 of velocity and of strain per frame, scaled by the rms over the whole trajectory; [B, frames]"""
    return 0.5 * ((y[:, :, :2] - r[:, :, :2]).flatten(2).norm(dim=2) / sc[0] + (strain(y) - strain(r)).flatten(2).norm(dim=2) / sc[1])


@torch.no_grad()
def evaluate():
    model.eval()
    acc = {}
    for b in vloader:
        s, ref, force, f0, sc = prep(b)
        r = a.nf // a.nc
        E = S.iso(*S.lame(torch.exp(s)))                                           # fine stiffness [B,3,3,nf,nf]
        box = lambda q: torch.nn.functional.avg_pool2d(torch.roll(q, (r // 2, r // 2), (-2, -1)).flatten(1, 2), r).unflatten(1, (3, 3))
        inv = lambda q: torch.linalg.inv(q.permute(0, 3, 4, 1, 2)).permute(0, 3, 4, 1, 2)
        one = torch.ones(s.shape[0], 1, a.nc, a.nc, device=dev)
        cand = {"model": model(s), "point-sampled": (S.iso(*S.lame(torch.exp(s[..., ::r, ::r]))), one), "Voigt": (box(E), one), "Reuss": (inv(box(inv(E))), one)}
        z = torch.zeros_like(ref[:, 0, :2])
        for k, (C, ri) in cand.items():
            y = roll(z, z, C, ri, T, force=force, f0=f0)
            acc.setdefault(k, []).append(err(y, ref[:, 1:], sc).cpu())
    model.train()
    return {k: torch.cat(v).mean(0) for k, v in acc.items()}


log, t0, best, step = {"args": vars(a), "history": []}, time.time(), math.inf, 0
first, sp = 1, os.path.join(out, "state.pt")
mid = 0


def save_state(ep, step=0):
    """state after `ep` complete epochs and `step` steps of the next one; written atomically"""
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "best": best, "log": log, "epoch": ep, "step": step, "elapsed": time.time() - t0}, sp + ".tmp"); os.replace(sp + ".tmp", sp)


if a.resume and os.path.exists(sp):
    st = torch.load(sp, map_location=dev)
    model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
    log, best, first, t0 = st["log"], st["best"], st["epoch"] + 1, time.time() - st.get("elapsed", st["log"]["history"][-1]["time"] if st["log"]["history"] else 0.0); mid = st.get("step", 0)
    print(f"resumed after epoch {st['epoch']}" + (f", step {mid}" if mid else ""), flush=True)
for ep in range(first, a.epochs + 1):
    tot, nb = 0.0, 0
    torch.manual_seed(a.seed * 100003 + ep); done, tsave = 0, time.time()                 # the order of an epoch depends on its number only, so an epoch can be continued
    for b in loader:
        done += 1
        if done <= mid:
            continue
        s, ref, force, f0, sc = prep(b)
        C, ri = model(s)
        i0 = int(torch.randint(0, T - a.window + 1, (1,)))
        y = roll(ref[:, i0, 2:], ref[:, i0, :2], C, ri, a.window, force=force, f0=f0, t0=i0 * dtf)
        loss = err(y, ref[:, i0 + 1:i0 + 1 + a.window], sc).mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        tot += loss.item(); nb += 1
        if time.time() - tsave > a.save_every:
            save_state(ep - 1, done); tsave = time.time()
    row = {"epoch": ep, "time": time.time() - t0, "train_loss": tot / max(nb, 1)}
    if ep % a.val_every == 0 or ep == a.epochs or ep == 1:
        res = evaluate()
        row["val"] = {k: {"mean": v.mean().item(), "final": v[-1].item(), "frames": v.tolist()} for k, v in res.items()}
        torch.save(model.state_dict(), os.path.join(out, "last.pt"))
        if row["val"]["model"]["mean"] < best:
            best = row["val"]["model"]["mean"]; torch.save(model.state_dict(), os.path.join(out, "best.pt"))
        print(f"== epoch {ep} ({row['time']:.0f}s) window loss {row['train_loss']:.4f} | unseen media, mean over frames (final frame): " +
              ", ".join(f"{k} {v['mean']:.4f} ({v['final']:.4f})" for k, v in row["val"].items()), flush=True)
    else:
        print(f"epoch {ep} ({row['time']:.0f}s) window loss {row['train_loss']:.4f}", flush=True)
    log["history"].append(row); json.dump(log, open(os.path.join(out, "log.json"), "w"), indent=1)
    mid = 0; save_state(ep)

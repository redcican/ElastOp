"""PHASE recipe as a baseline on the corpus of the operator-predicting model.

The model of elastop/solid (PHASE's scOT model with our constraint layer): pretrained Poseidon-T backbone, widened
input and output layers, gated conditioning on a scalar regime parameter (here the stiffness contrast), lead-time
conditioning, hard constraint on the output (compatible strain, zero total momentum).  Training as in PHASE: two
learning rates (transferred weights low, new weights high), relative-L2 objective on the primary fields plus
derived-field terms (rotation rate, dilatation rate, stress), gradient clipping.

Direct in time on the stored 128^2 grid: (medium, force pattern, source frequency, time, contrast) -> (v, strain).
The fine medium is low-passed to 128^2 (the model has one static channel).  Same split and error measure as
op/train.py: the output is low-passed to the nc grid and compared there.
"""
import argparse, json, math, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
from op import spectral as S, data as D
from solid import loss as L
from solid.model import SolidOperator

p = argparse.ArgumentParser()
p.add_argument("--name", required=True); p.add_argument("--data", nargs="+", required=True); p.add_argument("--device", default="cuda:0")
p.add_argument("--nc", type=int, default=64); p.add_argument("--epochs", type=int, default=20); p.add_argument("--traj", type=int, default=4); p.add_argument("--n_times", type=int, default=8)
p.add_argument("--lr_pre", type=float, default=5e-6); p.add_argument("--lr_new", type=float, default=5e-4); p.add_argument("--scratch", action="store_true"); p.add_argument("--lr_scratch", type=float, default=5e-4)
p.add_argument("--no_constraints", action="store_true"); p.add_argument("--no_derived", action="store_true")
p.add_argument("--val_every", type=int, default=2); p.add_argument("--limit", type=int, default=0); p.add_argument("--seed", type=int, default=0); p.add_argument("--eval_only", action="store_true", help="load runs/<name>/best.pt and evaluate on --suites"); p.add_argument("--suites", nargs="*", default=[]); p.add_argument("--split", default="test"); p.add_argument("--out", default=""); p.add_argument("--save_every", type=float, default=150.0, help="seconds between saves of the state inside an epoch"); p.add_argument("--resume", action="store_true")
a = p.parse_args()
dev, NG = a.device, 128
torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
out = os.path.join("runs", a.name); os.makedirs(out, exist_ok=True)
train, val = D.SourceSet(a.data, "train", limit=a.limit or None), D.SourceSet(a.data, "val", limit=(a.limit // 4) or None)
loader = torch.utils.data.DataLoader(train, batch_size=a.traj, shuffle=True, drop_last=True, num_workers=4)
vloader = torch.utils.data.DataLoader(val, batch_size=4, shuffle=False, num_workers=2)
T = train.F[0].shape[1] - 1
kap = np.concatenate([m["kappa"][:int(m["done"])] for m in train.meta]); lk = np.log10(kap)
strain = lambda q: torch.stack([S.grad(q[:, i, 2:]) for i in range(q.shape[1])], 1)
rms = lambda q: q.flatten(2).norm(dim=2).pow(2).mean(dim=1, keepdim=True).sqrt()


def state(fields):
    """stored (v, u) [B, n, 4, H, W] -> (v, strain) [B, n, 5, H, W]"""
    return torch.cat([fields[:, :, :2], strain(fields)], 2)


with torch.no_grad():                                                             # global scales of velocity and strain
    x = torch.stack([train[i]["fields"][1::4] for i in range(0, len(train), max(1, len(train) // 64))]); y = state(x)
    sv, se = y[:, :, :2].pow(2).mean().sqrt().item(), y[:, :, 2:].pow(2).mean().sqrt().item()
scale = torch.tensor([sv, sv, se, se, se], device=dev).view(1, 5, 1, 1)
model = SolidOperator(pretrained=not a.scratch, cond="gated", constraints=not a.no_constraints, image_size=NG,
                      log_kappa_stats=(float(lk.mean()), float(max(lk.std(), 0.3))), residual=False).to(dev)
if a.scratch:
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr_scratch, weight_decay=1e-2)
else:
    opt = torch.optim.AdamW(model.get_optimizer_parameters({"lr": a.lr_pre, "weight_decay": 1e-2, "param_groups": {
        "enabled": True, "pretrained_lr": a.lr_pre, "new_lr": a.lr_new, "pretrained_weight_decay": 1e-2, "new_weight_decay": 0.0}}))
crit = L.WaveLoss(derived=not a.no_derived)
print(f"{a.name}: {sum(q.numel() for q in model.parameters()) / 1e6:.2f} M parameters, {len(train)} training and {len(val)} validation trajectories, "
      f"{T} frames, model grid {NG}^2, error on {a.nc}^2, scales {sv:.3g} {se:.3g}", flush=True)


def inputs(b):
    s, kappa = b["s"].to(dev), b["kappa"].to(dev).float()
    med = S.lowpass(s / (0.5 * torch.log(kappa)).view(-1, 1, 1, 1), NG)                      # in (-1, 1), as in the corpus of elastop/solid
    frc = b["force"].to(dev); f0 = (b["f0"].to(dev).float() / 2.0).view(-1, 1, 1, 1).expand(-1, 1, NG, NG)
    return torch.cat([frc, f0, torch.zeros_like(frc), med], 1), med, kappa                  # five state slots (force, frequency, two empty) + medium


def predict(x, kappa, frames):
    """x [B, 6, H, W], frames [n] -> scaled (v, strain) [B, 5, n, H, W]"""
    B, n = x.shape[0], len(frames)
    t = (torch.as_tensor(frames, device=dev).float() / T).repeat(B)
    y = model(x.repeat_interleave(n, 0), time=t, re=kappa.repeat_interleave(n))
    return y.reshape(B, n, 5, NG, NG).permute(0, 2, 1, 3, 4)


@torch.no_grad()
def evaluate(loader_=None):
    model.eval(); acc = []
    for b in (loader_ or vloader):
        x, med, kappa = inputs(b); fields = b["fields"].to(dev); ref = S.lowpass(fields, a.nc)
        y = torch.cat([predict(x, kappa, list(range(k, min(k + 5, T + 1)))) for k in range(1, T + 1, 5)], 2).permute(0, 2, 1, 3, 4) * scale.unsqueeze(1)
        y = S.lowpass(y, a.nc)                                                               # [B, T, 5, nc, nc]
        sc = (rms(ref[:, 1:, :2]), rms(strain(ref[:, 1:])))
        acc.append((0.5 * ((y[:, :, :2] - ref[:, 1:, :2]).flatten(2).norm(dim=2) / sc[0] + (y[:, :, 2:] - strain(ref[:, 1:])).flatten(2).norm(dim=2) / sc[1])).cpu())
    model.train()
    return torch.cat(acc)


if a.eval_only:                                                                 # zero-shot on test suites or on a split of a corpus (same grid and horizon only)
    model.load_state_dict(torch.load(os.path.join(out, "best.pt"), map_location=dev)); table = {}
    for suite in a.suites:
        ds = D.part(suite, a.split)
        if ds.F[0].shape[1] - 1 != T or int(ds.meta[0].get("domain", 1)) != 1:
            print(f"{suite}: other horizon or domain, not applicable to a direct-in-time model on a fixed grid", flush=True); continue
        v = evaluate(torch.utils.data.DataLoader(ds, batch_size=4, shuffle=False, num_workers=2))
        table[suite] = {"mean": v.mean().item(), "final": v[:, -1].mean().item(), "per_sample": v.mean(1).tolist()}
        print(f"{suite} [{a.split}]: {len(ds)} trajectories: {a.name} {v.mean():.4f} ({v[:, -1].mean():.4f})", flush=True)
    if a.out:
        json.dump(table, open(a.out, "w"), indent=1)
    sys.exit(0)


log, t0, best, first, sp = {"args": vars(a), "history": []}, time.time(), math.inf, 1, os.path.join(out, "state.pt")
mid = 0


def save_state(ep, step=0):
    """state after `ep` complete epochs and `step` steps of the next one; written atomically"""
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "best": best, "log": log, "epoch": ep, "step": step, "elapsed": time.time() - t0}, sp + ".tmp"); os.replace(sp + ".tmp", sp)


if a.resume and os.path.exists(sp):
    st = torch.load(sp, map_location=dev)
    model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
    log, best, first, t0 = st["log"], st["best"], st["epoch"] + 1, time.time() - st.get("elapsed", st["log"]["history"][-1]["time"] if st["log"]["history"] else 0.0); mid = st.get("step", 0)
    print(f"resumed after epoch {st['epoch']}" + (f", step {mid}" if mid else ""), flush=True)
for ep in range(first, a.epochs + 1):
    tot, comp, nb = 0.0, {}, 0
    torch.manual_seed(a.seed * 100003 + ep); done, tsave = 0, time.time()                 # the order of an epoch depends on its number only, so an epoch can be continued
    for b in loader:
        done += 1
        if done <= mid:
            continue
        x, med, kappa = inputs(b)
        frames = np.sort(rng.choice(np.arange(1, T + 1), a.n_times, replace=False))
        tgt = state(b["fields"][:, frames].to(dev)).permute(0, 2, 1, 3, 4) / scale.unsqueeze(2)       # [B, 5, n, H, W]
        pred = predict(x, kappa, frames.tolist())
        c = {"v": L.rel(pred[:, :2], tgt[:, :2]), "e": L.rel(pred[:, 2:], tgt[:, 2:])}
        loss = 10.0 * (c["v"] + 5.0 * c["e"])                                                # weights of PHASE's objective (elastop/solid/loss.py), without the initial-time term: the state starts from rest
        if not a.no_derived:
            dp, dt = crit.derived_fields(pred, med, kappa), crit.derived_fields(tgt, med, kappa)
            c["rotation"], c["dilatation"], c["stress"] = L.rel(dp[0], dt[0]), L.rel(dp[1], dt[1]), L.rel(dp[2], dt[2])
            loss = loss + 2.0 * c["rotation"] + 2.0 * c["dilatation"] + 5.0 * c["stress"]
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        tot += loss.item(); nb += 1
        if time.time() - tsave > a.save_every:
            save_state(ep - 1, done); tsave = time.time()
        for k, v in c.items():
            comp[k] = comp.get(k, 0.0) + v.item()
    row = {"epoch": ep, "time": time.time() - t0, "train_loss": tot / max(nb, 1), "train": {k: v / max(nb, 1) for k, v in comp.items()}}
    if ep % a.val_every == 0 or ep == a.epochs or ep == 1:
        e = evaluate().mean(0); row["val"] = {"mean": e.mean().item(), "final": e[-1].item(), "frames": e.tolist()}
        torch.save(model.state_dict(), os.path.join(out, "last.pt"))
        if row["val"]["mean"] < best:
            best = row["val"]["mean"]; torch.save(model.state_dict(), os.path.join(out, "best.pt"))
        print(f"== epoch {ep} ({row['time']:.0f}s) train v {row['train'].get('v', math.nan):.4f} e {row['train'].get('e', math.nan):.4f} | unseen media, mean over frames (final frame): PHASE recipe {row['val']['mean']:.4f} ({row['val']['final']:.4f})", flush=True)
    else:
        print(f"epoch {ep} ({row['time']:.0f}s) train v {row['train'].get('v', math.nan):.4f} e {row['train'].get('e', math.nan):.4f}", flush=True)
    log["history"].append(row); json.dump(log, open(os.path.join(out, "log.json"), "w"), indent=1)
    mid = 0; save_state(ep)

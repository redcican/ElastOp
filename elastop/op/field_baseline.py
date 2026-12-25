"""Field-predicting baselines on the corpus of the operator-predicting model.

    --mode direct   (medium, force pattern, source frequency, time) -> state at that time, the usual surrogate
    --mode ar       (medium, force pattern, source frequency, time, state at frame k) -> state at frame k + 1, rolled
                    out from the stored initial state; trained on `--unroll` consecutive steps with gradients
                    through the roll-out and with input noise, the usual stabilisation
    --arch fno      neuralop.models.FNO (github.com/neuraloperator/neuraloperator)
    --arch unet     convolutional U-Net with periodic padding and residual blocks (written here, a few lines)
  It receives everything the operator-predicting network
receives: the fine-scale log stiffness enters as r x r values per coarse node (pixel-unshuffled), not a blurred map.
Same split, same error measure (velocity and strain against the low-passed reference, per-trajectory rms scale).
"""
import argparse, json, math, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
from neuralop.models import FNO
from op import spectral as S, data as D

p = argparse.ArgumentParser()
p.add_argument("--name", required=True); p.add_argument("--data", nargs="+", required=True); p.add_argument("--device", default="cuda:0")
p.add_argument("--nc", type=int, default=64); p.add_argument("--nf", type=int, default=512); p.add_argument("--epochs", type=int, default=60); p.add_argument("--batch", type=int, default=32)
p.add_argument("--width", type=int, default=64); p.add_argument("--modes", type=int, default=24); p.add_argument("--layers", type=int, default=4); p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--val_every", type=int, default=5); p.add_argument("--seed", type=int, default=0)
p.add_argument("--dump", default="", help="eval only: npz with the per-frame errors, energy curves and last-frame velocity of every sample, for the figures"); p.add_argument("--mode", default="direct"); p.add_argument("--arch", default="fno"); p.add_argument("--unroll", type=int, default=4); p.add_argument("--noise", type=float, default=0.01)
p.add_argument("--save_every", type=float, default=150.0, help="seconds between saves of the state inside an epoch"); p.add_argument("--frac", type=float, default=1.0, help="fraction of the training media of every part"); p.add_argument("--eval_only", action="store_true", help="load runs/<name>/last.pt and evaluate on --suites"); p.add_argument("--suites", nargs="*", default=[]); p.add_argument("--split", default="test"); p.add_argument("--measure", default="", help="operator run whose energy measures the predicted states (2D)"); p.add_argument("--out", default=""); p.add_argument("--resume", action="store_true", help="continue from runs/<name>/state.pt if it exists"); p.add_argument("--limit", type=int, default=0, help="use only the first trajectories of the training split (data-need curve)")
a = p.parse_args()
dev, r = a.device, a.nf // a.nc
torch.manual_seed(a.seed)
out = os.path.join("runs", a.name); os.makedirs(out, exist_ok=True)


def load(split):
    """whole split in memory on the coarse grid: medium [N, r*r, nc, nc], force [N,2,nc,nc], f0 [N], fields [N, T+1, 4, nc, nc]"""
    ds = D.SourceSet(a.data, split, frac=a.frac)
    med, frc, f0, fld = [], [], [], []
    for b in torch.utils.data.DataLoader(ds, batch_size=32, shuffle=False, num_workers=4):
        med.append(torch.nn.functional.pixel_unshuffle(torch.roll(b["s"], (r // 2, r // 2), (-2, -1)), r).half())
        frc.append(S.lowpass(b["force"], a.nc)); f0.append(b["f0"]); fld.append(S.lowpass(b["fields"], a.nc))
    return torch.cat(med), torch.cat(frc), torch.cat(f0), torch.cat(fld), ds.t_total


Mv, Qv, fv, Fv, t_total = load("val"); Mt, Qt, ft, Ft = (Mv, Qv, fv, Fv) if a.eval_only else load("train")[:4]
if a.limit:
    Mt, Qt, ft, Ft = Mt[:a.limit], Qt[:a.limit], ft[:a.limit], Ft[:a.limit]
T = Ft.shape[1] - 1
St = torch.stack([Ft[:, 1:, :2].flatten(2).norm(dim=2).pow(2).mean(1).sqrt(), Ft[:, 1:, 2:].flatten(2).norm(dim=2).pow(2).mean(1).sqrt()], 1)   # [N, 2]
sv, su = Ft[:, 1:, :2].pow(2).mean().sqrt().item(), Ft[:, 1:, 2:].pow(2).mean().sqrt().item()       # global scales of velocity and displacement
if a.eval_only:                                                                 # scales of the training run
    sv, su = json.load(open(os.path.join(out, "log.json")))["scale"]
scale = torch.tensor([sv, sv, su, su], device=dev).view(1, 4, 1, 1)
AR = a.mode == "ar"; cin = r * r + 4 + (4 if AR else 0)


class Res(torch.nn.Module):
    def __init__(self, c):
        super().__init__()
        self.a = torch.nn.Conv2d(c, c, 3, padding=1, padding_mode="circular"); self.b = torch.nn.Conv2d(c, c, 3, padding=1, padding_mode="circular")
        self.n1, self.n2 = torch.nn.GroupNorm(8, c), torch.nn.GroupNorm(8, c)

    def forward(self, x):
        return x + self.b(torch.nn.functional.gelu(self.n2(self.a(torch.nn.functional.gelu(self.n1(x))))))


class UNet(torch.nn.Module):
    def __init__(self, cin, cout, w=(64, 128, 256, 256)):
        super().__init__()
        C = lambda i, o, k=3, s=1: torch.nn.Conv2d(i, o, k, stride=s, padding=k // 2, padding_mode="circular")
        self.inp = C(cin, w[0]); self.out = torch.nn.Conv2d(w[0], cout, 1)
        self.enc = torch.nn.ModuleList([torch.nn.Sequential(Res(c), Res(c)) for c in w])
        self.down = torch.nn.ModuleList([C(w[i], w[i + 1], 3, 2) for i in range(len(w) - 1)])
        self.up = torch.nn.ModuleList([torch.nn.ConvTranspose2d(w[i + 1], w[i], 2, stride=2) for i in range(len(w) - 1)])
        self.merge = torch.nn.ModuleList([C(2 * w[i], w[i], 1) for i in range(len(w) - 1)])
        self.dec = torch.nn.ModuleList([torch.nn.Sequential(Res(c), Res(c)) for c in w[:-1]])

    def forward(self, x):
        x = self.inp(x); skip = []
        for i, e in enumerate(self.enc):
            x = e(x)
            if i < len(self.down):
                skip.append(x); x = self.down[i](x)
        for i in reversed(range(len(self.up))):
            x = self.dec[i](self.merge[i](torch.cat([self.up[i](x), skip[i]], 1)))
        return self.out(x)


model = (FNO(n_modes=(a.modes, a.modes), in_channels=cin, out_channels=4, hidden_channels=a.width, n_layers=a.layers) if a.arch == "fno" else UNet(cin, 4)).to(dev)
print(f"{a.name}: {a.arch} ({a.mode}) {sum(q.numel() for q in model.parameters()) / 1e6:.2f} M parameters, {len(Mt)} training and {len(Mv)} validation trajectories, grid {a.nc}^2", flush=True)
steps = a.epochs * (len(Mt) * (T - a.unroll + 1 if AR else T) // a.batch)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.05)
strain = lambda q: torch.stack([S.grad(q[:, i, 2:]) for i in range(q.shape[1])], 1)
rms = lambda q: q.flatten(2).norm(dim=2).pow(2).mean(dim=1, keepdim=True).sqrt()


def predict(med, frc, f0, frame, state=None):
    """direct: frame [B] long -> state at that frame; ar: state at `frame` -> state at frame + 1.  Physical units."""
    b = med.shape[0]
    extra = torch.stack([f0 / 2.0, frame.float() / T], 1).view(b, 2, 1, 1).expand(-1, -1, *med.shape[-2:])
    if state is None:
        return model(torch.cat([med.float(), frc, extra], 1)) * scale
    return state + model(torch.cat([med.float(), frc, extra, state / scale], 1)) * scale


@torch.no_grad()
def evaluate():
    model.eval(); acc = []
    for i in range(0, len(Mv), 8):
        med, frc, f0, ref = Mv[i:i + 8].to(dev), Qv[i:i + 8].to(dev), fv[i:i + 8].to(dev), Fv[i:i + 8].to(dev)
        if AR:
            y, x = [], ref[:, 0]
            for k in range(T):
                x = predict(med, frc, f0, torch.full((med.shape[0],), k, device=dev), x); y.append(x)
            y = torch.stack(y, 1)
        else:
            y = torch.stack([predict(med, frc, f0, torch.full((med.shape[0],), k, device=dev)) for k in range(1, T + 1)], 1)
        sc = (rms(ref[:, 1:, :2]), rms(strain(ref[:, 1:])))
        acc.append((0.5 * ((y[:, :, :2] - ref[:, 1:, :2]).flatten(2).norm(dim=2) / sc[0] + (strain(y) - strain(ref[:, 1:])).flatten(2).norm(dim=2) / sc[1])).cpu())
    model.train()
    return torch.cat(acc).mean(0)


if a.eval_only:                                                                 # zero-shot on test suites or on a split of a corpus
    model.load_state_dict(torch.load(os.path.join(out, "last.pt"), map_location=dev)); model.eval(); table = {}
    if a.measure:
        from op.model import CoeffNet
        cfg = json.load(open(f"runs/{a.measure}/log.json"))["args"]
        cn = CoeffNet(factor=cfg["nf"] // cfg["nc"], density=not cfg["no_density"], anisotropic=not cfg["isotropic"], stencil=cfg.get("stencil", 1), quad=cfg.get("quad", 1)).to(dev)
        cn.load_state_dict(torch.load(f"runs/{a.measure}/best.pt", map_location=dev)); cn.eval()
    dump = {}
    for suite in a.suites:
        ds = D.part(suite, a.split); L = int(ds.meta[0].get("domain", 1)); nc = a.nc * L; Ts = ds.F[0].shape[1] - 1; acc, en, last = [], [], []; fw = {}
        k0 = int(3.0 / (ds.t_total / Ts)) + 1
        with torch.no_grad():
            for b in torch.utils.data.DataLoader(ds, batch_size=4, shuffle=False, num_workers=2):
                med = torch.nn.functional.pixel_unshuffle(torch.roll(b["s"], (r // 2, r // 2), (-2, -1)), r).to(dev)
                frc, f0, ref = S.lowpass(b["force"], nc).to(dev), b["f0"].to(dev), S.lowpass(b["fields"], nc).to(dev)
                if AR:
                    y, x = [], ref[:, 0]
                    for k in range(Ts):
                        x = predict(med, frc, f0, torch.full((med.shape[0],), k, device=dev), x); y.append(x)
                    y = torch.stack(y, 1)
                else:
                    y = torch.stack([predict(med, frc, f0, torch.full((med.shape[0],), k, device=dev)) for k in range(1, Ts + 1)], 1)
                sc = (rms(ref[:, 1:, :2]), rms(strain(ref[:, 1:])))
                acc.append((0.5 * ((y[:, :, :2] - ref[:, 1:, :2]).flatten(2).norm(dim=2) / sc[0] + (strain(y) - strain(ref[:, 1:])).flatten(2).norm(dim=2) / sc[1])).cpu()); last.append(y[:, -1, :2].float().cpu())
                fw.setdefault("frames_v", []).append(((y[:, :, :2] - ref[:, 1:, :2]).flatten(2).norm(dim=2) / sc[0]).cpu()); fw.setdefault("frames_e", []).append(((strain(y) - strain(ref[:, 1:])).flatten(2).norm(dim=2) / sc[1]).cpu())
                fw.setdefault("frames_u", []).append(((y[:, :, 2:] - ref[:, 1:, 2:]).flatten(2).norm(dim=2) / rms(ref[:, 1:, 2:])).cpu())
                if a.measure and Ts > k0 + 2:                              # energy of the predicted states, measured with the operator of that run
                    C, ri = cn(b["s"].to(dev)); E = []
                    for i in range(k0 - 1, Ts):
                        e = S.grad(y[:, i, 2:])
                        E.append(0.5 * (y[:, i, :2] ** 2).flatten(2).mean(2).sum(1) + 0.5 * (e * S.stress(e, C)).flatten(2).mean(2).sum(1))
                    en.append(torch.stack(E, 1).cpu())
        v = torch.cat(acc); table[suite] = {"mean": v.mean().item(), "final": v[:, -1].mean().item(), "per_sample": v.mean(1).tolist()}
        key = os.path.basename(suite); dump[key + "/frames"] = v.numpy(); dump[key + "/last_velocity"] = torch.cat(last).numpy()
        for nm, arr in fw.items():
            dump[key + "/" + nm] = torch.cat(arr).numpy()
        if en:
            dump[key + "/energy"] = torch.cat(en).numpy()
        msg = f"{suite} [{a.split}]: {len(ds)} trajectories, {Ts} frames, grid {nc}: {a.name} {v.mean():.4f} ({v[:, -1].mean():.4f})"
        if en:
            rel = torch.cat(en); rel = rel / rel[:, :1] - 1.0
            table[suite]["energy"] = {"max_dev_mean": rel.abs().amax(1).mean().item(), "net_mean": rel[:, -1].mean().item()}
            msg += f" | energy after the source: largest deviation {rel.abs().amax(1).mean():.2e}, net change {rel[:, -1].mean():+.2e}"
        print(msg, flush=True)
    if a.out:
        json.dump(table, open(a.out, "w"), indent=1)
    if a.dump:
        np.savez_compressed(a.dump, **dump)
    sys.exit(0)


log, t0, n = {"args": vars(a), "scale": [sv, su], "history": []}, time.time(), len(Mt)
first, sp = 1, os.path.join(out, "state.pt")
mid = 0


def save_state(ep, step=0):
    """state after `ep` complete epochs and `step` steps of the next one; written atomically"""
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "log": log, "epoch": ep, "step": step, "elapsed": time.time() - t0}, sp + ".tmp"); os.replace(sp + ".tmp", sp)


if a.resume and os.path.exists(sp):
    st = torch.load(sp, map_location=dev)
    model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
    log, first, t0 = st["log"], st["epoch"] + 1, time.time() - st.get("elapsed", st["log"]["history"][-1]["time"] if st["log"]["history"] else 0.0); mid = st.get("step", 0)
    print(f"resumed after epoch {st['epoch']}" + (f", step {mid}" if mid else ""), flush=True)
for ep in range(first, a.epochs + 1):
    Tp = T - a.unroll + 1 if AR else T
    torch.manual_seed(a.seed * 100003 + ep); perm = torch.randperm(n * Tp); tot, nb, tsave = 0.0, 0, time.time()   # the order of an epoch depends on its number only, so an epoch can be continued
    for i in range(mid * a.batch, n * Tp - a.batch + 1, a.batch):
        idx = perm[i:i + a.batch]; tr, fr = idx // Tp, idx % Tp + (0 if AR else 1)
        med, frc, f0 = Mt[tr].to(dev), Qt[tr].to(dev), ft[tr].to(dev)
        w = St[tr].to(dev)                                                       # per-trajectory rms of velocity and displacement over all frames, as in the error measure
        part = lambda y, tgt: 0.5 * ((y[:, :2] - tgt[:, :2]).flatten(1).norm(dim=1) / w[:, 0] + (y[:, 2:] - tgt[:, 2:]).flatten(1).norm(dim=1) / w[:, 1]).mean()
        if AR:
            x = Ft[tr, fr].to(dev); x = x + a.noise * scale * torch.randn_like(x); loss = 0.0
            for j in range(a.unroll):
                x = predict(med, frc, f0, (fr + j).to(dev), x); loss = loss + part(x, Ft[tr, fr + j + 1].to(dev)) / a.unroll
        else:
            loss = part(predict(med, frc, f0, fr.to(dev)), Ft[tr, fr].to(dev))
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        tot += loss.item(); nb += 1
        if time.time() - tsave > a.save_every:
            save_state(ep - 1, i // a.batch + 1); tsave = time.time()
    row = {"epoch": ep, "time": time.time() - t0, "train_loss": tot / max(nb, 1)}
    if ep % a.val_every == 0 or ep == a.epochs or ep == 1:
        e = evaluate(); row["val"] = {"mean": e.mean().item(), "final": e[-1].item(), "frames": e.tolist()}
        torch.save(model.state_dict(), os.path.join(out, "last.pt"))
        print(f"== epoch {ep} ({row['time']:.0f}s) train loss {row['train_loss']:.4f} | unseen media, mean over frames (final frame): {a.arch} {a.mode} {row['val']['mean']:.4f} ({row['val']['final']:.4f})", flush=True)
    else:
        print(f"epoch {ep} ({row['time']:.0f}s) train loss {row['train_loss']:.4f}", flush=True)
    log["history"].append(row); json.dump(log, open(os.path.join(out, "log.json"), "w"), indent=1)
    mid = 0; save_state(ep)
torch.save(model.state_dict(), os.path.join(out, "last.pt"))

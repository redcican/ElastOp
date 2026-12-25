"""Writes the release folders of the trained models from the run directories (runs/<run>/best.pt, log.json):
<out>/<name>/model.safetensors and config.json.  This is how the files on the Hugging Face Hub were produced.

Usage:  python scripts/export_weights.py --runs runs --out hf_export
"""
import argparse, json, os, sys
import torch
from safetensors.torch import save_file
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "elastop"))
import weights as W

p = argparse.ArgumentParser(); p.add_argument("--runs", default="runs"); p.add_argument("--out", default="hf_export")
a = p.parse_args()
for name, info in W.MODELS.items():
    src = os.path.join(a.runs, info["run"]); log = json.load(open(os.path.join(src, "log.json")))
    args = {k: v for k, v in log["args"].items() if k not in ("device", "resume", "save_every", "limit")}
    cfg = dict(name=name, run=info["run"], dim=info["dim"], note=info["note"], fine_grid=args["nf"], solution_grid=args["nc"],
               coefficient_grid=(args.get("cgrid") or args["nc"] * (args.get("quad") or 1)), model=W.model_kwargs(log["args"], info["dim"]),
               training_args=args, test_error_percent=info["test_error"])
    sd = torch.load(os.path.join(src, "best.pt"), map_location="cpu"); m = W.build(cfg); m.load_state_dict(sd)     # strict: the config rebuilds the network
    d = os.path.join(a.out, name); os.makedirs(d, exist_ok=True)
    save_file({k: v.contiguous() for k, v in m.state_dict().items()}, os.path.join(d, "model.safetensors"), metadata={"format": "pt", "name": name})
    json.dump(cfg, open(os.path.join(d, "config.json"), "w"), indent=1)
    print(f"{name:18s} <- {src}: {sum(v.numel() for v in sd.values()) / 1e6:.2f} M parameters, coefficient grid {cfg['coefficient_grid']}")

"""Downloads released models and writes them in the layout that the scripts of elastop/op and elastop/op3 expect:
runs/<run>/best.pt (state dict) and runs/<run>/log.json (training arguments).

Usage:  python scripts/download_weights.py [--models 2d-n64-p2 3d-n32-p1.5] [--repo <user>/ElastOp] [--local hf_export]
"""
import argparse, json, os, sys
import torch
from safetensors.torch import load_file
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "elastop"))
import weights as W

p = argparse.ArgumentParser()
p.add_argument("--models", nargs="*", default=list(W.MODELS)); p.add_argument("--repo", default=""); p.add_argument("--local", default="", help="folder with the model folders, in place of the Hub")
p.add_argument("--runs", default="runs")
a = p.parse_args()
for name in a.models:
    d = W.fetch(os.path.join(a.local, name) if a.local else name, a.repo or None); cfg = json.load(open(os.path.join(d, "config.json")))
    out = os.path.join(a.runs, cfg["run"]); os.makedirs(out, exist_ok=True)
    torch.save(load_file(os.path.join(d, "model.safetensors")), os.path.join(out, "best.pt"))
    json.dump({"args": cfg["training_args"], "history": []}, open(os.path.join(out, "log.json"), "w"))
    print(f"{name} -> {out}/best.pt (test error of the paper: {cfg['test_error_percent']} %)")

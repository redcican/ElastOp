"""Released weights of ElastOp: registry, loading from a local folder or from the Hugging Face Hub.

Each model is a folder with `model.safetensors` (the state dict of the network) and `config.json` (dimension, grids,
keyword arguments of the network, the training arguments and the measured test error).

    import sys; sys.path.insert(0, "elastop")
    from weights import load
    model, cfg = load("2d-n64-p2")            # downloads from the Hub on first use
    C, _ = model(s)                           # s [B,1,512,512]: log Young's modulus of the fine medium

`C` is the predicted operator (op.spectral.QuadOp), to be used with op.spectral.rollout_fast or any routine of
op/ that takes a stiffness.
"""
import json, os

HF_REPO = os.environ.get("ELASTOP_HF_REPO", "")           # set to "<user>/ElastOp" once the weights are on the Hub

# name -> run directory used by the scripts (runs/<run>/best.pt), dimension, and the error on the test split in percent
MODELS = {
    "2d-n64-p2":       dict(run="Q64",       dim=2, note="default model of the paper: 64^2 unknowns, stiffness on 128^2 nodes", test_error=0.96),
    "2d-n64-p2-seed1": dict(run="Q64_s1",    dim=2, note="same as 2d-n64-p2, random seed 1", test_error=0.95),
    "2d-n64-p2-seed2": dict(run="Q64_s2",    dim=2, note="same as 2d-n64-p2, random seed 2", test_error=0.95),
    "2d-n64-p1.5":     dict(run="Q64c96s",   dim=2, note="64^2 unknowns, stiffness on 96^2 nodes", test_error=1.08),
    "2d-n64-p1.25":    dict(run="Q64c80s",   dim=2, note="64^2 unknowns, stiffness on 80^2 nodes", test_error=1.31),
    "2d-n64-p1":       dict(run="N64",       dim=2, note="ablation: stiffness on the solution grid (per-node form)", test_error=2.66),
    "2d-n32-p2":       dict(run="Q32",       dim=2, note="32^2 unknowns, stiffness on 64^2 nodes", test_error=3.34),
    "3d-n32-p1.5":     dict(run="Q3c48_e40", dim=3, note="default 3D model: 32^3 unknowns, stiffness on 48^3 nodes", test_error=1.08),
    "3d-n32-p1.25":    dict(run="Q3c40_e40", dim=3, note="32^3 unknowns, stiffness on 40^3 nodes", test_error=1.15),
}


def model_kwargs(args, dim):
    """keyword arguments of the network from the arguments of the training run (as in op/evaluate.py, op3/evaluate.py)"""
    if dim == 2:
        return dict(factor=args["nf"] // args["nc"], density=not args["no_density"], anisotropic=not args["isotropic"],
                    stencil=args.get("stencil", 1) or 1, quad=args.get("quad", 1) or 1, cgrid=args.get("cgrid", 0) or 0)
    return dict(factor=args["nf"] // args["nc"], quad=args["quad"], width=args["width"], depth=args["depth"],
                anisotropic=not args["isotropic"], cgrid=args.get("cgrid", 0) or 0)


def build(cfg):
    if cfg["dim"] == 2:
        from op.model import CoeffNet
        return CoeffNet(**cfg["model"])
    from op3.model import CoeffNet3
    return CoeffNet3(**cfg["model"])


def fetch(name, repo=None):
    """local folder of a released model; `name` is a folder or a key of MODELS (then downloaded from the Hub)"""
    if os.path.isdir(name):
        return name
    repo = repo or HF_REPO
    if not repo:
        raise RuntimeError("no Hugging Face repository given: pass repo='<user>/ElastOp', set ELASTOP_HF_REPO, or give a local folder")
    from huggingface_hub import snapshot_download
    return os.path.join(snapshot_download(repo, allow_patterns=[f"{name}/*"]), name)


def load(name="2d-n64-p2", repo=None, device="cpu"):
    """(network in eval mode, config) of a released model"""
    from safetensors.torch import load_file
    d = fetch(name, repo); cfg = json.load(open(os.path.join(d, "config.json")))
    m = build(cfg); m.load_state_dict(load_file(os.path.join(d, "model.safetensors")))
    return m.to(device).eval(), cfg

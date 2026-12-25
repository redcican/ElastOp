"""Trajectories written by op/gen_src.py.  Split by medium (90 / 5 / 5), so validation media are never seen."""
import os
import numpy as np, torch
from torch.utils.data import Dataset


class SourceSet(Dataset):
    def __init__(self, roots, split="train", seed=0, limit=None, frac=1.0):
        self.F, self.M, self.Q, self.meta, self.items = [], [], [], [], []
        for ri, root in enumerate(roots):
            meta = dict(np.load(os.path.join(root, "meta.npz")))
            per, done = int(meta["per"]), int(meta["done"])
            nm = done // per
            perm = np.random.default_rng(seed + ri).permutation(nm)
            a, b = int(0.9 * nm), int(0.95 * nm)
            sel = {"train": perm[:a], "val": perm[a:b], "test": perm[b:], "all": np.arange(nm)}[split]
            if frac < 1.0 and split == "train":                                    # random subset of the training media of every part (data-need curve)
                sel = sel[:max(1, int(round(frac * len(sel))))]
            self.F.append(np.load(os.path.join(root, "fields.npy"), mmap_mode="r")); self.M.append(np.load(os.path.join(root, "medium.npy"), mmap_mode="r"))
            self.Q.append(np.load(os.path.join(root, "force.npy"), mmap_mode="r")); self.meta.append(meta)
            self.items += [(ri, int(m) * per + j) for m in sel for j in range(per)]
        if limit:
            self.items = self.items[:limit]
        self.t_total = float(self.meta[0]["t_total"])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ri, k = self.items[i]
        meta = self.meta[ri]
        kappa = float(meta["kappa"][k])
        med = torch.from_numpy(np.asarray(self.M[ri][k // int(meta["per"])]).astype(np.float32))
        return {"s": (0.5 * np.log(kappa) * med).unsqueeze(0),                                       # log Young modulus, [1, nf, nf]
                "fields": torch.from_numpy(np.asarray(self.F[ri][k]).astype(np.float32)).permute(0, 3, 1, 2),   # [T + 1, 4, 128, 128]: v, u
                "force": torch.from_numpy(np.asarray(self.Q[ri][k]).astype(np.float32)).permute(2, 0, 1),
                "f0": torch.tensor(float(meta["f0"][k])), "kappa": torch.tensor(kappa)}


CORPUS = ["data/op/src_1", "data/op/src_2", "data/op/v2_levels", "data/op/v2_grf_a", "data/op/v2_smooth", "data/op/v2_smooth_b"]


def part(suite, split, corpus=CORPUS):
    """One part of the training corpus with the split it has in training, or a test suite.  The split of a part is
    drawn with seed + (position of the part in the list of parts), so a part opened on its own must be given its
    position; opened with position 0 its "test" media would mostly be training media."""
    names = [os.path.normpath(c) for c in corpus]; key = os.path.normpath(suite)
    return SourceSet([suite], split, seed=names.index(key) if split != "all" and key in names else 0)

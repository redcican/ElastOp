"""Trajectories written by op3/gen.py.  Split by medium (90 / 5 / 5), so validation and test media are never seen."""
import os
import numpy as np, torch
from torch.utils.data import Dataset


class SourceSet3(Dataset):
    def __init__(self, roots, split="train", seed=0, limit=None):
        self.F, self.M, self.Q, self.meta, self.items = [], [], [], [], []
        for ri, root in enumerate(roots):
            meta = dict(np.load(os.path.join(root, "meta.npz")))
            per, done = int(meta["per"]), int(meta["done"])
            nm = done // per
            perm = np.random.default_rng(seed + ri).permutation(nm)
            a, b = int(0.9 * nm), int(0.95 * nm)
            sel = {"train": perm[:a], "val": perm[a:b], "test": perm[b:], "all": np.arange(nm)}[split]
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
        return {"s": (0.5 * np.log(kappa) * med).unsqueeze(0),                                           # log Young modulus, [1, nf, nf, nf]
                "fields": torch.from_numpy(np.asarray(self.F[ri][k]).astype(np.float32)).permute(0, 4, 1, 2, 3),   # [T + 1, 6, ns, ns, ns]: v, u
                "force": torch.from_numpy(np.asarray(self.Q[ri][k]).astype(np.float32)).permute(3, 0, 1, 2),
                "f0": torch.tensor(float(meta["f0"][k])), "kappa": torch.tensor(kappa)}

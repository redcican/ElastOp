"""Lists the batch starts of a 3D corpus that contain an invalid trajectory (non-finite, empty, or a rigid-body
motion without strain, the signature of a constant force pattern), for gen.py --redo."""
import sys, numpy as np
root, batch = sys.argv[1], int(sys.argv[2])
F = np.load(root + "/fields.npy", mmap_mode="r"); n = int(np.load(root + "/meta.npz")["done"]); bad = set()
for i in range(n):
    x = np.asarray(F[i, 1:]); u = x[..., 3:]
    if not np.isfinite(x).all() or np.sqrt((x[..., :3] ** 2).mean()) < 1e-6 or np.sqrt(((u - u.mean(axis=(1, 2, 3), keepdims=True)) ** 2).mean()) < 1e-4:
        bad.add(i // batch * batch)
print(" ".join(str(b) for b in sorted(bad)))

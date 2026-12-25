"""Downloads the reference data of the paper from the Hugging Face Hub into the layout that the scripts expect
(data/op/<set>, data/op3/<set>).

Usage:  python scripts/download_data.py                        (everything, 37 GB)
        python scripts/download_data.py --sets suites          (two-dimensional test suites, 4 GB)
        python scripts/download_data.py --sets op/suite_disks op3/test_1
Groups: all | corpus (two-dimensional training corpus, 24 GB) | suites | 3d (9.3 GB); any other name is a folder
of the dataset.  The download resumes after an interruption.
"""
import argparse, os
from huggingface_hub import snapshot_download

GROUPS = {"all": ["op/*", "op3/*"], "corpus": ["op/src_*/*", "op/v2_*/*"], "suites": ["op/suite_*/*"], "3d": ["op3/*"]}
p = argparse.ArgumentParser()
p.add_argument("--sets", nargs="*", default=["all"]); p.add_argument("--repo", default=os.environ.get("ELASTOP_HF_DATA", "Shikun/ElastOp-data")); p.add_argument("--out", default="data")
a = p.parse_args()
patterns = [q for s in a.sets for q in GROUPS.get(s, [s.rstrip("/") + "/*"])]
path = snapshot_download(a.repo, repo_type="dataset", local_dir=a.out, allow_patterns=patterns)
print("data in", path, "for the patterns", patterns)

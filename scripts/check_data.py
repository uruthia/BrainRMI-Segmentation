"""Check that the dataset and the split CSVs are the ones the results were produced with.

    python scripts/check_data.py
    python scripts/check_data.py --set paths.data_root=/path/to/kaggle_3m
"""

import argparse
import hashlib
import sys

from brain_mri_seg.config import load_config, resolve_path
from brain_mri_seg.data import data_root, load_split

EXPECTED = {"patients": 110, "slices": 3929}
SPLIT_SHA256 = {
    "train_balanced.csv": "035b9f8d488494773aa230fd685ff8f0e0768865b72d4ef01249c305a0761d31",
    "val.csv": "fe9fb78a5a957a4ab5a460b58ce37393150592867ae4d1c58c1634af523d608f",
    "test.csv": "d842cb1603152901664af075f1248713a67a11d2d54ca399ff748c2c7bd62c35",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config values")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    problems = []

    splits_dir = resolve_path(cfg["paths"]["splits_dir"])
    for name, expected in SPLIT_SHA256.items():
        digest = hashlib.sha256((splits_dir / name).read_bytes()).hexdigest()
        if digest != expected:
            problems.append(f"{name} differs from the reference split (sha256 {digest[:12]}...)")

    root = data_root(cfg)
    found = {"patients": sum(p.is_dir() for p in root.iterdir()), "slices": len(list(root.glob("*/*_mask.tif")))}
    for key, expected in EXPECTED.items():
        if found[key] != expected:
            problems.append(f"{found[key]} {key} in {root}, expected {expected}")

    for split in cfg["data"]["split_csvs"]:
        df = load_split(cfg, split)
        missing = [p for p in [*df["image_path"], *df["mask_path"]] if not resolve_path(p).is_file()]
        if missing:
            problems.append(f"{split}: {len(missing)} files listed in the split are missing, e.g. {missing[0]}")

    if problems:
        print("Data check failed:\n  " + "\n  ".join(problems))
        sys.exit(1)
    print(f"Data OK: {found['patients']} patients, {found['slices']} slices, split CSVs match the reference.")


if __name__ == "__main__":
    main()

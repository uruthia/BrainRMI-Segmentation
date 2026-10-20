"""Build a patient-level train/val/test split from the raw dataset.

Same rules as the reference split in data/splits/, but not the same patients (the original
assignment was not kept). Writes to data/splits_new/ by default, so the reference CSVs stay untouched.

    python scripts/make_splits.py
    python scripts/make_splits.py --out data/splits_new --set seed=1
    python scripts/train.py --config ... --set paths.splits_dir=data/splits_new   # train on it
"""

import cv2
import numpy as np
import pandas as pd

from brain_mri_seg.cli import make_parser
from brain_mri_seg.config import load_config, resolve_path
from brain_mri_seg.data import data_root


def list_slices(root) -> pd.DataFrame:
    """One row per slice, with paths relative to the dataset root and diagnosis = 1 if the mask has tumor."""
    rows = []
    for mask_path in sorted(root.glob("*/*_mask.tif")):
        patient = mask_path.parent.name
        image_path = mask_path.with_name(mask_path.name.replace("_mask.tif", ".tif"))
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        rows.append({
            "patient": patient,
            "image_path": f"{patient}/{image_path.name}",
            "mask_path": f"{patient}/{mask_path.name}",
            "slice_num": int(image_path.stem.rsplit("_", 1)[1]),
            "diagnosis": int(mask.max() > 0),
            "patient_clean": "_".join(patient.split("_")[:3]),
        })
    df = pd.DataFrame(rows)
    clinical = pd.read_csv(root / "data.csv").rename(columns={"Patient": "patient_clean"})
    return df.merge(clinical, on="patient_clean", how="left")


def balance(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Every tumor slice plus as many non-tumor slices, drawn at random from the same patients."""
    tumor = df[df["diagnosis"] == 1]
    healthy = df[df["diagnosis"] == 0]
    n = min(len(tumor), len(healthy))
    return pd.concat([tumor, healthy.iloc[np.sort(rng.choice(len(healthy), n, replace=False))]])


def main() -> None:
    parser = make_parser(__doc__, "config file", config_default="configs/default.yaml")
    parser.add_argument("--out", default="data/splits_new", help="output folder for the split CSVs")
    parser.add_argument("--val-patients", type=int, default=16)
    parser.add_argument("--test-patients", type=int, default=17)
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)

    df = list_slices(data_root(cfg))
    rng = np.random.default_rng(cfg["seed"])
    patients = rng.permutation(sorted(df["patient"].unique()))
    n_test, n_val = args.test_patients, args.val_patients
    groups = {"test": patients[:n_test], "val": patients[n_test:n_test + n_val], "train": patients[n_test + n_val:]}

    splits = {name: df[df["patient"].isin(group)] for name, group in groups.items()}
    splits["train"] = balance(splits["train"], rng)
    assert not set.intersection(*(set(s["patient"]) for s in splits.values())), "a patient is in two splits"

    out = resolve_path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(df)} slices, {df['patient'].nunique()} patients -> {out}")
    print(f"{'split':<6} {'patients':>8} {'slices':>7} {'tumor':>6}")
    for name in ("train", "val", "test"):
        split = splits[name].sort_values(["patient", "image_path"])
        split.to_csv(out / cfg["data"]["split_csvs"][name], index=False)
        print(f"{name:<6} {split['patient'].nunique():>8} {len(split):>7} {split['diagnosis'].sum():>6}")


if __name__ == "__main__":
    main()

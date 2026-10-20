# Data

## Download

The [LGG MRI Segmentation dataset](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) (Buda et al., 2019): brain MRI slices of 110 lower-grade glioma patients from TCGA / TCIA, each with a manual mask of the FLAIR abnormality.

```bash
kaggle datasets download -d mateuszbuda/lgg-mri-segmentation -p data/raw --unzip   # needs a Kaggle API token
python scripts/check_data.py
```

Or download the zip from the Kaggle page and unzip it into `data/raw/`. `check_data.py` verifies the patient and slice counts and that the split CSVs are the reference ones. To keep the dataset elsewhere, pass `--set paths.data_root=/path/to/kaggle_3m` to any script.

Expected layout:

```
data/raw/kaggle_3m/
├── data.csv                                # one row per patient: genomic clusters, clinical data
├── TCGA_CS_4941_19960909/
│   ├── TCGA_CS_4941_19960909_1.tif         # slice 1: 256 x 256, 3 channels
│   ├── TCGA_CS_4941_19960909_1_mask.tif    # its mask (0 or 255)
│   └── ...
└── ...                                     # 110 patient folders, 3929 slices
```

## Channels

The three channels are pre-contrast, FLAIR and post-contrast; a missing sequence is replaced by FLAIR. OpenCV reads them in reverse order (BGR) and the code keeps that order. Figures show FLAIR, the sequence the masks were drawn on.

## Splits (`data/splits/`)

Patient-level: every patient is in exactly one split.

| split | file | patients | slices | tumor slices |
|---|---|---|---|---|
| train | `train_balanced.csv` | 77 | 1988 | 994 |
| val | `val.csv` | 16 | 646 | 206 |
| test | `test.csv` | 17 | 523 | 173 |

- **train**: all tumor slices of its patients plus as many of their non-tumor slices, so the classes are balanced.
- **val**, **test**: every slice of their patients.
- Columns: `patient`, `image_path` and `mask_path` (relative to `paths.data_root`), `slice_num`, `diagnosis` (1 = the mask has tumor), `patient_clean`, then the per-patient columns of `data.csv`.

The CSVs are the reference split. The code that drew it was not kept, so the exact split cannot be regenerated.

`scripts/make_splits.py` builds a new split with the same rules (patient-level, 77/16/17 patients, balanced train) from `data/raw/`. It draws different patients, and it keeps the missing values of `data.csv` as empty cells, while the reference CSVs have them filled in. It writes to `data/splits_new/` (not tracked), so the reference CSVs stay untouched:

```bash
python scripts/make_splits.py                       # --set seed=N for another draw
python scripts/train.py --config configs/experiments/unet_resnet34.yaml --set paths.splits_dir=data/splits_new
```

## License

The Kaggle dataset is distributed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): non-commercial use, with attribution, and derived data under the same license. The images come from the [TCGA-LGG](https://doi.org/10.7937/K9/TCIA.2016.L4LTD3TK) collection of The Cancer Imaging Archive (TCIA), which has its own [data usage policy](https://wiki.cancerimagingarchive.net/x/c4hF). The split CSVs in this folder are derived from the dataset and fall under the same terms.

Cite the dataset as:

> M. Buda, A. Saha, M. A. Mazurowski, "Association of genomic subtypes of lower-grade gliomas with shape features automatically extracted by a deep learning algorithm", *Computers in Biology and Medicine* 109 (2019) 218–225.

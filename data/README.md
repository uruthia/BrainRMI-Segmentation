# Data

## Download

The [LGG MRI Segmentation dataset](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) (Buda et al., 2019) holds brain MRI slices of 110 lower-grade glioma patients from TCGA / TCIA. Each slice has a manual mask of the FLAIR abnormality.

With the [Kaggle CLI](https://www.kaggle.com/docs/api) (needs a Kaggle API token):

```bash
kaggle datasets download -d mateuszbuda/lgg-mri-segmentation -p data/raw --unzip
```

Alternatively, download the zip from the Kaggle page and unzip it into `data/raw/`. The code expects this layout:

```
data/raw/kaggle_3m/
├── data.csv                                # one row per patient: genomic clusters, clinical data
├── TCGA_CS_4941_19960909/
│   ├── TCGA_CS_4941_19960909_1.tif         # slice 1, 3 channels
│   ├── TCGA_CS_4941_19960909_1_mask.tif    # its mask (0 or 255)
│   └── ...
└── ...                                     # 110 patient folders, 3929 slices
```
## Channels

Each `.tif` stores three MRI sequences as channels: pre-contrast, FLAIR and post-contrast, in that order. Where a sequence was missing, the dataset repeats FLAIR in its place.
OpenCV reads the channels in reverse order (BGR). The code keeps that order, as the original training did. The figures show the FLAIR channel, the sequence the masks were drawn on.

## Splits (`data/splits/`, tracked)

A **patient-level** split: every patient belongs to exactly one split.

| split | file | patients | slices | tumor slices | percentage |
|---|---|---|---|---|---|
| train | `train_balanced.csv` | 77 | 1988 | 994 | 70% |
| val | `val.csv` | 16 | 646 | 206 | 14.5% |
| test | `test.csv` | 17 | 523 | 173 | 15.5% |
- **train** contains all 994 tumor slices of its patients plus 994 of their 1766 non-tumor slices, so the classes are balanced.
- **val** and **test** contain every slice of their patients.
- **Columns**:
  - `patient`;
  - `image_path` and `mask_path`, relative to `paths.data_root`;
  - `slice_num`;
  - `diagnosis`: 1 when the mask contains tumor;
  - `patient_clean`;
  - then the per-patient columns of `data.csv`.

# Dataset — provenance and reproduction

This project ships **no raw training images** (they are large and licensed by
their authors). Instead it ships the download/prepare tooling and a generated
report, so a reviewer can verify exactly what data was used and reproduce it.

## Sources

| Dataset | Classes | Size | License | Download |
| --- | --- | --- | --- | --- |
| **Underwater Drowning Detection Dataset** (Alzaabi et al., 2025, Figshare) | Swimming / Struggling / Drowning | 5,613 images, ~1.6 GB | CC BY 4.0 | `python tools/download_datasets.py --figshare-underwater` |
| Swimming and Drowning DataSet (Kaggle) | Swimming / Drowning | see page | see page | `python tools/download_datasets.py --kaggle alanoudawaji/swimming-and-drowning-dataset` |
| Person Detection in Water (Roboflow) | person | ~4,474 images | see project | `python tools/download_datasets.py --roboflow drowning-detection/person-detection-in-water/1` |
| Swimming and Drowning Detection (Roboflow) | swimmer / drowning | ~7,295 images | see project | `python tools/download_datasets.py --roboflow university-g3h71/swimming-and-drowning-detection/1` |

The primary source used for the underwater work is the **Figshare** set.

## What is committed

| Committed | Not committed |
| --- | --- |
| `tools/download_datasets.py` | `datasets/**` (raw images) |
| `tools/prepare_dataset.py` | `crops/**` (person crops) |
| `tools/dataset_report.py` | `models/*.onnx` (trained weights) |
| `docs/dataset_report.md` | |
| `docs/dataset_stats.json` | |
| `docs/dataset_samples.jpg` | |

## Keeping the dataset in Google Drive (Colab)

Colab's `/content` is wiped when the runtime disconnects. To keep the dataset
permanently, store one zip in Drive and unzip it only for training:

```python
from google.colab import drive
drive.mount('/content/drive')

# Save once (after downloading into /content)
import os, zipfile
dst = '/content/drive/MyDrive/aquaguard_datasets/underwater_drowning.zip'
os.makedirs(os.path.dirname(dst), exist_ok=True)
with zipfile.ZipFile(dst, 'w', zipfile.ZIP_DEFLATED) as zf:
    for root, _, files in os.walk('datasets/underwater_drowning'):
        for name in files:
            path = os.path.join(root, name)
            zf.write(path, os.path.relpath(path, 'datasets'))
```

```python
# Restore in a new session
import zipfile
with zipfile.ZipFile(dst) as zf:
    zf.extractall('datasets')
```

`tools/colab_finetune.ipynb` does this automatically (cells 3b and 5c).

> Drive free space is 15 GB. The zip is ~1.6 GB; keep the models and reports
> in the same Drive account, not on `/content`.

## Reproduce

```powershell
# 1. Download (≈1.6 GB)
python tools/download_datasets.py --figshare-underwater

# 2. Convert to COCO + generate D-FINE configs
python tools/prepare_dataset.py --format yolo `
  --source datasets/underwater_drowning `
  --out datasets/drowning `
  --data-yaml datasets/underwater_drowning/data.yaml `
  --class-mode person

# 3. Generate the reviewer report + sample grid
python tools/dataset_report.py --dataset datasets/underwater_drowning --source figshare
```

## What the report contains

- **Provenance** — name, authors, URL, license, download command.
- **Splits** — images / boxes per split.
- **Class distribution** — boxes and images per class.
- **Box statistics** — boxes per image, image sizes, small/medium/large boxes.
- **Sample grid** — labelled images with ground-truth boxes (`dataset_samples.jpg`).

## Citation

```bibtex
@dataset{alzaabi2025underwater,
  title     = {Underwater Drowning Detection Dataset},
  author    = {Alzaabi, et al.},
  year      = {2025},
  publisher = {Figshare},
  doi       = {10.6084/m9.figshare.29497235},
  note      = {CC BY 4.0}
}
```

> Replace the DOI with the one shown on the Figshare page if it differs.

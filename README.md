# Sargassum detection in beach images (bag of features + color)

MATLAB code and results for the manuscript **"Detecting Sargassum in Beach Images with a Visual Bag of Features and Color Descriptors: Classical Classifiers versus a Neural Network"** (E. D. Leon Gonzalez, O. A. Aguirre Castro, E. Inzunza González; UABC, 2026).

The script classifies each beach image as **sargassum / no sargassum**. It describes each image with a bag of 200 SURF visual words plus 48 color features (248 per image) and compares five classifiers: logistic regression (baseline), SVM (RBF), k-NN, Random Forest and an MLP neural network.

![Pipeline](figures/pipeline.png)

## Main results (480 held-out test images)

| Features | Model | Accuracy | F1 | MCC | ROC AUC |
|---|---|---|---|---|---|
| SURF only | MLP (selected by CV) | 78.1% | 79.0% | 0.564 | 0.867 |
| SURF + color | Random Forest (selected by CV) | 86.7% | 86.4% | 0.734 | 0.953 |

Cross-validation F1 (5 folds, development set): 78.6 ± 1.0% (SURF only, SVM) → 89.3 ± 1.9% (SURF + color, Random Forest).
Speed: about 24.2 ms per image (≈ 41 images/s) on an Intel Core i7-8750H CPU, without a GPU.

**Integrity audit.** Before training, 47 exact duplicates (MD5), 49 near-duplicates (copies resized,
recompressed, recolored or cropped; confirmed one by one by visual review) and 2 images without usable
content were removed from the development set, which leaves 1,822 development images. The test set
(480 images) is not modified. The review decisions are stored in `results/revision_casi_duplicados.csv`
and `casi_duplicados_surf_revisados.csv`.

## Requirements

- MATLAB R2021b (tested), with Computer Vision Toolbox and Statistics and Machine Learning Toolbox.
- macOS for one step: the only CMYK JPEG in the dataset is converted with the macOS tool `sips` (function `leerImagen`). On other systems, convert that image to RGB once by hand.

## How to run

1. Download the dataset into `dataset/` (see [dataset/README.md](dataset/README.md)).
2. Open MATLAB in this folder and run `SargazoIdentification.m` section by section (`Ctrl+Enter`).
   The seed is fixed with `rng(42)`. Section 12 produces the reproducible results of the manuscript (Tables 8 and 9).

| Section | What it does | Main outputs |
|---|---|---|
| 1-2 | Read images; remove exact duplicates (MD5) from `train/` | 1,873 development + 480 test images |
| 2A | Near-duplicate candidates (32 × 32 color thumbnails) and nearly empty images, for visual review | `F0_revision_*.png`, `casi_duplicados_candidatos.csv`, `imagenes_vacias_candidatas.csv` |
| 2B | Remove confirmed near-duplicates (lists `paresDistintos`, `copiasExtra`) and invalid images | 1,822 development images, `tabla_casi_duplicados_quitados.csv` |
| 3-4 | SURF bag of 200 visual words | feature tables |
| 5A-5C | 5 classifiers; grid of 55 hyperparameter combinations (5-fold CV); 5A is optional (Classification Learner) | `tabla_rejilla.csv`, `tabla_ajuste.csv` |
| 6-7 | Test evaluation and error figures (SURF only) | `F2`, `F3`, `tabla_errores_prueba.csv` |
| 8-10 | 48 color features; same grid with SURF + color; test | `tabla_rejilla_color.csv`, `F5`–`F7` |
| 11 | Exploratory data analysis | `eda_*.csv`, `F8`–`F13` |
| 11B | Second near-duplicate check with SURF histograms (crops with another aspect ratio); skips pairs already reviewed in `casi_duplicados_surf_revisados.csv` | `F0_revision_surf_*.png`, `casi_duplicados_surf_candidatos.csv` |
| 12 | Reproducible run: 5 metrics (CV and test), ROC, timing | `tabla_cv_5metricas.csv`, `tabla_prueba_5metricas.csv`, `F14`, `entorno_matlab.txt` (local only, not tracked) |
| 13-14 | SURF examples; color-only full grid | `F15`, `F16`, `tabla_solo_color_5metricas.csv` |

## Repository structure

```
├── SargazoIdentification.m   main script (comments in Spanish)
├── casi_duplicados_surf_revisados.csv   SURF pairs already reviewed as different photos (read by section 11B)
├── dataset/                  images go here (not tracked; see dataset/README.md)
├── results/                  CSV tables produced by the script
├── figures/                  figures produced by the script
└── docs/dataset_cards/       dataset cards (D1–D3) and search log
```

## Data and license

- Code: adapted from the MathWorks File Exchange submission "Machine Learning Made Easy"
  (S. Prasanna, 2016); distributed under its BSD-style license, which limits use to
  MathWorks products (see LICENSE).
- Data: Collective View sargassum dataset, J. Arellano-Verdejo and H. E. Lazcano-Hernandez, figshare, doi: [10.6084/m9.figshare.13256174.v5](https://doi.org/10.6084/m9.figshare.13256174.v5), CC BY 4.0. Some figures show images from this dataset.

## How to cite

See [CITATION.cff](CITATION.cff) or the "Cite this repository" button on GitHub.

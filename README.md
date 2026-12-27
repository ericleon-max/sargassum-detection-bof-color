# Sargassum detection in citizen beach images (SURF, color and pretrained CNN features)

MATLAB code and results for the manuscript **"Sargassum Detection in Citizen Beach Images: A Leakage Audit and a Comparison of Color Descriptors, SURF and Pretrained CNN Features"** (preprint, version 1.3) (E. D. Leon Gonzalez, O. A. Aguirre Castro, E. Inzunza González; UABC, 2026).

The script classifies each beach image as **sargassum / no sargassum**. It describes each image with three kinds of features: a bag of 200 SURF visual words, 48 color features, and 512 features from a pretrained SqueezeNet CNN used without retraining. It compares five classifiers: logistic regression (baseline), SVM (RBF), k-NN, Random Forest and an MLP neural network.

![Pipeline](figures/pipeline.png)

## Main results (480 held-out test images)

| Features | Model | Accuracy | F1 | MCC | ROC AUC | Time per image (CPU) |
|---|---|---|---|---|---|---|
| SURF only | MLP (selected by CV) | 78.1% | 79.0% | 0.564 | 0.866 | – |
| Color only (48) | Random Forest | 86.5% | 86.4% | 0.729 | 0.943 | 8.2 ms |
| SURF + color | Random Forest (selected by CV) | 86.7% | 86.4% | 0.734 | 0.953 | 24.9 ms |
| SqueezeNet (512) | SVM (selected by CV) | 91.5% | 91.1% | 0.832 | 0.967 | 72.7 ms |

Cross-validation F1 (5 folds, development set): about 79% (SURF only) → 89.3 ± 1.9% (SURF + color, Random Forest);
89.2 ± 2.1% with color only; 92.9 ± 1.8% with SqueezeNet features (SVM). In a repeated cross-validation (5 × 10 folds),
color only and SURF + color did not differ (Nadeau–Bengio corrected t-test). SqueezeNet + SVM was significantly better than
both color models in the repeated cross-validation (Holm-adjusted p = 0.003) and on the test set (exact McNemar test,
Holm-adjusted p = 0.014 for these two comparisons; 0.057 and 0.0496 if all the McNemar tests are adjusted together). Times measured on an Intel Core i7-8750H CPU, without a GPU.

**Effect of the copies.** Training 15 models with the copies of test images raised the accuracy on the 41 affected
test images from 84.7% to 93.5% on average, but on the whole test set by only 0.7 points (`results/tabla_fuga_corregida.csv`).

**Note on the logistic regression.** With more than 100 features, `fitclinear` changes its default solver from BFGS to SGD.
The manuscript uses the results of section 18 (L-BFGS and standardized features for all the sets), which replace the logistic
regression rows of `tabla_cv_5metricas.csv`, `tabla_prueba_5metricas.csv`, `tabla_solo_color_5metricas.csv`, `tabla_cnn_*.csv`,
`tabla_cv_repetida.csv`, `tabla_mcnemar*.csv` and `tabla_fuga.csv`.

**Integrity audit.** Before training, 47 exact duplicates (MD5), 49 near-duplicates (copies resized,
recompressed, recolored or cropped; confirmed one by one by visual review) and 2 images without usable
content were removed from the development set, which leaves 1,822 development images. Before the audit, 41 of the 480 test images had an exact or
near-identical copy in the development set. The test set (480 images) is not modified; a final check found 6 pairs of
the same photograph inside it (5 redundant images). The review decisions are stored in `results/revision_casi_duplicados.csv`
and `casi_duplicados_surf_revisados.csv`.

## Requirements

- MATLAB R2021b (tested), with Computer Vision Toolbox, Image Processing Toolbox, Statistics and Machine Learning Toolbox and Deep Learning Toolbox (section 16).
- Section 16 uses MobileNetV2 if its support package is installed; otherwise it uses SqueezeNet, which is included in the Deep Learning Toolbox (MobileNetV2 is not available for macOS on Intel processors).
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
| 12 | Reproducible run: 5 metrics (CV and test), ROC, timing, McNemar | `tabla_cv_5metricas.csv`, `tabla_prueba_5metricas.csv`, `tabla_mcnemar.csv`, `F14`, `F17`, `entorno_matlab.txt` (local only, not tracked) |
| 12B | Holm adjustment of the McNemar tests | `tabla_mcnemar.csv` |
| 13-14 | SURF examples; color-only full grid | `F15`, `F16`, `tabla_solo_color_5metricas.csv` |
| 15 | Review analyses: size-only baseline, night images, GPS metadata, test images with copies, color only on the test set, refit errors, repeated CV (5 × 10), test–test near-duplicates | `tabla_solo_color_prueba.csv`, `tabla_cv_repetida.csv`, `casi_duplicados_prueba_candidatos.csv`, `F18`, `F0_revision_prueba_*.png` |
| 16 | Experiment 3: pretrained CNN features (SqueezeNet), same grid and folds, test, ROC, timing, McNemar | `tabla_rejilla_cnn.csv`, `tabla_ajuste_cnn.csv`, `tabla_cnn_cv_5metricas.csv`, `tabla_cnn_prueba.csv`, `tabla_mcnemar_cnn.csv`, `F19` |
| 17 | Effect of the copies on 15 models (10 seeds), errors and threshold of SqueezeNet + SVM, solver of the logistic regression, McNemar with the same classifier. Runs after sections 1-2, 2A and 2B if the `.mat` files of sections 4, 8 and 16 exist | `tabla_fuga.csv`, `tabla_errores_cnn.csv`, `tabla_umbral_cnn.csv`, `tabla_logistica_variantes.csv`, `tabla_mcnemar_mismo_clasificador.csv`, `F20`, `F21`, `F0_errores_cnn_*.png` |
| 18 | Corrected logistic regression (final version for the manuscript). Needs the first cell (`rng(42)`) and sections 1-2, 2A, 2B, 3, 4 and 5B, in that order, to recover the same folds | `tabla_logistica_corregida.csv`, `tabla_rejilla_logistica_corregida.csv`, `tabla_logistica_cv_repetida.csv`, `tabla_mcnemar_corregida.csv`, `tabla_mcnemar_mismo_clasificador_corregida.csv`, `tabla_fuga_corregida.csv`, `tabla_curvas_roc.csv`, `F22` |
| 19 | SqueezeNet against SURF + color and color only in the repeated cross-validation (5 × 10), Nadeau–Bengio test. Runs alone with the `.mat` files of sections 8 and 16; does not use the test set | `tabla_cnn_cv_repetida.csv`, `tabla_cnn_cv_repetida_pliegues.csv` |

## Repository structure

```
├── SargazoIdentification.m   main script (comments in Spanish)
├── casi_duplicados_surf_revisados.csv   SURF pairs already reviewed as different photos (read by section 11B)
├── dataset/                  images go here (not tracked; see dataset/README.md)
├── results/                  CSV tables produced by the script and the console log of the final run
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

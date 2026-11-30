# Dataset (not included)

The images are **not** stored in this repository (408.87 MB). Download them from figshare:

- J. Arellano-Verdejo and H. E. Lazcano-Hernandez, "sargassum_dataset.zip", figshare, version 5, 2021.
  doi: [10.6084/m9.figshare.13256174.v5](https://doi.org/10.6084/m9.figshare.13256174.v5) · License: CC BY 4.0

Unzip it so that this folder contains:

```
dataset/
├── train/
│   ├── sargassum/       (960 images)
│   └── nosargassum/     (960 images)
└── validation/          ← used as the held-out test set (480 images)
    ├── sargassum/       (240 images)
    └── nosargassum/     (240 images)
```

The script removes exact duplicates (MD5) from `train/` at run time; the files on disk are not modified.

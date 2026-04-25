# HOT

## Requirements

- torch >= 1.8.0
- numpy >= 1.19.0
- scipy >= 1.5.0
- scikit-learn >= 0.24.0
- faiss-gpu >= 1.7.0

## Dataset

Prepare the VGG-F features (`.mat` format) and place them under `datasets/`:

```
datasets/
├── OfficeHome_mat/
├── Office31_mat/
└── Digits/
```

## Quick Start

```bash
python main.py --dataset Office-Home --domain ProductToReal_World --nbit 64
```

# HiGeoNet

**From Entanglement to Orthogonality: A Hierarchical Geometric Structuring Pipeline for Cross-View Geo-Localization**

Official PyTorch implementation of **HiGeoNet**.

## Overview

<img src="assets/fig1.png" alt="HiGeoNet architecture" style="width:800px; max-width:100%;">


## Benchmark Results

Pretrained checkpoint links: to be added.

## Installation

The code was tested with Python 3.10.19, PyTorch 2.1.2, and CUDA 12.1 on an NVIDIA GeForce RTX 4090 GPU.

```bash
pip install -r requirements.txt
```


## Data Preparation

Download the benchmarks from their official repositories:

- [University-1652](https://github.com/layumi/University1652-Baseline)
- [SUES-200](https://github.com/Reza-Zhu/SUES-200-Benchmark)
- [DenseUAV](https://github.com/Dmmm1997/DenseUAV)

## Training

Before training, configure the following settings in `train.py`:

1. Set `dataset` in the `Configuration` class to one of the following options:

   ```python
   dataset: str = 'U1652-D2S'
   # 'U1652-D2S' | 'U1652-S2D' | 'Dense-D2S' | 'Dense-S2D' | 'SUES-D2S' | 'SUES-S2D'
   ```

2. Update `config.query_folder_train` and `config.gallery_folder_train` to your local dataset paths. To reproduce our results, follow the original drone/satellite ordering provided for each dataset, as reversing the order may affect the number of training samples.

3. The test query and gallery paths are selected according to `config.dataset`. Modify the predefined `config.query_folder_test` and `config.gallery_folder_test` paths to match your local dataset directories.

Run the training script:

```bash
python train.py
```

## Evaluation

Set the `dataset` and checkpoint path (`model_path`) in `predict.py`, then run:

```bash
python predict.py
```

## Citation

If you use HiGeoNet in your research, please cite our paper:

> Chao Chen et al., From Entanglement to Orthogonality: A Hierarchical Geometric Structuring Pipeline for Cross-View Geo-Localization.

BibTeX and publication information will be added when available.

## Acknowledgments

- [LRFR](https://github.com/WenjianGan/LRFR)
- [Sample4Geo](https://github.com/Skyy93/Sample4Geo)
- [SALAD](https://github.com/serizba/salad)
- [SuperGlue](https://github.com/magicleap/SuperGluePretrainedNetwork)

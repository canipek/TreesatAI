# Multi-Label Tree Species Classification on TreeSatAI with a Deep Ensemble

A heterogeneous **deep ensemble** (ResNet-50 + EfficientNet-B0 + DenseNet-121) for multi-label
tree species classification on the high-resolution aerial imagery of the
[TreeSatAI Benchmark](https://doi.org/10.5194/essd-15-681-2023). The three base models use a
4-band **RGB + NIR** input and are combined with three strategies — soft voting, weighted voting,
and a learned **stacking** meta-model — followed by per-class **threshold optimization**.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Highlights

- **Heterogeneous ensemble.** Three architectures with different inductive biases (residual,
  compound-scaled, densely connected), each ImageNet-pretrained and fine-tuned independently.
- **RGB + NIR (4 bands).** The near-infrared band is added by inflating the first convolution to
  4 input channels; pretrained RGB weights are kept and the NIR channel is initialized from the red
  channel, preserving transfer learning.
- **Learned combination (stacking).** Instead of plain averaging, a small per-class logistic
  regression learns how best to combine the three models' outputs — the literature-accepted
  *stacked generalization* approach.
- **Threshold optimization.** Per-class decision thresholds are tuned to maximize F1.
- **Leakage-free evaluation.** A separate validation split (15% of training) is used to fit the
  meta-model and select thresholds; the test set is used only for reporting.
- **Result.** The ensemble beats every single model on all five metrics, and stacking reaches
  **0.809 weighted precision**, exceeding the ~0.79 reference value *in our setup*.

---

## Results

Test set (5,043 samples), 80 epochs, 4-band input, threshold = 0.5. Best value per column in **bold**.

| Method | mAP (macro) | mAP (micro) | F1 (micro) | F1 (macro) | Weighted precision |
|---|:---:|:---:|:---:|:---:|:---:|
| ResNet-50 | 0.674 | 0.755 | 0.697 | 0.637 | 0.710 |
| EfficientNet-B0 | 0.682 | 0.773 | 0.695 | 0.632 | 0.678 |
| DenseNet-121 | 0.690 | 0.769 | 0.692 | 0.635 | 0.680 |
| **Average (soft voting)** | **0.733** | **0.814** | **0.736** | **0.689** | 0.768 |
| **Weighted** | **0.733** | **0.814** | **0.736** | 0.688 | 0.768 |
| **Stacking (meta-model)** | **0.733** | 0.801 | 0.733 | 0.666 | **0.809** |

**Threshold optimization (on the stacking ensemble):** fixed 0.5 → F1-macro 0.666 / weighted
precision 0.809; optimized → F1-macro 0.687 / weighted precision 0.775. Threshold tuning trades
precision for recall (it raises F1-macro but lowers precision) and does not affect mAP.

<p align="center">
  <img src="figures/method_comparison.png" width="85%" alt="Method comparison across metrics"><br>
  <em>Single models vs. ensemble combination methods across five metrics.</em>
</p>

<p align="center">
  <img src="figures/loss_curves.png" width="55%" alt="Training loss curves">
  <img src="figures/threshold_optimization.png" width="42%" alt="Threshold optimization">
</p>

---

## Method

```
                 ┌───────────────┐
   RGB + NIR ───▶│   ResNet-50   │──┐
   (4 bands)     ├───────────────┤  │   per-class probabilities
             ───▶│EfficientNet-B0│──┼──▶  ┌──────────────────────────┐
                 ├───────────────┤  │     │ average / weighted /     │──▶ multi-label
             ───▶│  DenseNet-121 │──┘     │ stacking  +  thresholds  │     prediction
                 └───────────────┘        └──────────────────────────┘
```

1. **Multi-label setup.** Each model outputs an independent per-class probability via sigmoid.
   Training uses BCE loss with `pos_weight` to counter class imbalance.
2. **Base models.** ResNet-50, EfficientNet-B0, DenseNet-121 (ImageNet-pretrained, fine-tuned).
3. **4-band adaptation.** First conv inflated from 3→4 channels; NIR weights copied from the red
   channel (the rest of each network is unchanged).
4. **Augmentation & training.** Horizontal/vertical flips and 90° rotations (training only); AdamW
   with weight decay `1e-4`; cosine learning-rate schedule; optional in-RAM caching to reduce I/O.
5. **Combination.**
   - *Average* — equal-weight soft voting (baseline).
   - *Weighted* — weights proportional to each model's validation macro-mAP.
   - *Stacking* — a per-class logistic regression fit on validation predictions.
6. **Threshold optimization.** Per-class thresholds chosen on validation to maximize F1.

---

## Dataset

[**TreeSatAI Benchmark Archive**](https://doi.org/10.5281/zenodo.6598390) (Ahlswede et al., 2023) —
a multi-sensor, multi-label dataset from Lower Saxony, Germany. This project uses the highest-resolution
**aerial (0.2 m)** imagery with RGB + NIR bands. Each 60×60 m patch is multi-label; the label set used
here has **15 classes** (genus-level species and cleared areas) with strong class imbalance.

The dataset is **not** included in this repository. Download it from Zenodo and point the `ROOT`
path in the notebook to its location. The code auto-discovers the aerial `.tif` files, the labels
`.json`, and the `train`/`test` `.lst` split files under `ROOT`.

---

## Repository structure

```
.
├── treesatai_ensemble.ipynb      # main notebook (training + ensemble + thresholds)
├── treesatai_ensemble_v4.py      # script version of the same pipeline
├── figures/
│   ├── method_comparison.png
│   ├── loss_curves.png
│   └── threshold_optimization.png
├── docs/
│   ├── TreeSatAI-Sunum.pptx      # presentation (optional)
│   └── TreeSatAI-Makale.pdf      # paper (optional)
├── requirements.txt
└── README.md
```

---

## Setup

```bash
git clone https://github.com/<user>/<repo>.git
cd <repo>
pip install -r requirements.txt
```

**`requirements.txt`**

```
torch
torchvision
rasterio
numpy
scikit-learn
matplotlib
```

> For GPU training, install the CUDA build of PyTorch that matches your driver
> (see https://pytorch.org). A GPU is strongly recommended; an RTX 3060 was used for the
> reported runs.

---

## Usage

1. Download TreeSatAI and set the `ROOT` path in the config cell of `treesatai_ensemble.ipynb`.
2. (Optional) Adjust the config:

   | Setting | Default | Description |
   |---|---|---|
   | `USE_BANDS` | `[1,2,3,0]` | Band order R,G,B,NIR (use `[1,2,3]` for RGB only) |
   | `EPOCHS` | `80` | Training epochs |
   | `SUBSET` | `None` | Use a smaller subset for quick tests (e.g. `5000`) |
   | `VAL_FRAC` | `0.15` | Fraction of training data held out for the meta-model & thresholds |
   | `CACHE_IN_RAM` | `True` | Cache preprocessed images in RAM (~9 GB for full data) |

3. Run all cells. The pipeline trains the three CNNs, prints a per-method comparison table, and
   reports the threshold-optimization results.

> **Note:** the three CNNs are trained on the training split (minus validation), so a full run
> re-trains all models — this is the time-consuming part. The ensemble and threshold steps run in
> seconds on top of the cached predictions.

---

## A note on fair comparison

The comparison to the reference value is **not** a strictly controlled, like-for-like benchmark.
This project uses **RGB + NIR** input, whereas the reference aerial baseline uses RGB only, and the
training budget and hardware differ. The finding should therefore be read as *"in our setup, we
exceeded the ~0.79 weighted precision reported by the reference"* rather than *"we beat their
method."* Exceeding the reference is a positive outcome, but it is not required for the project's
core contribution, which is that a heterogeneous ensemble consistently outperforms its individual
members.

---

## References

1. Ahlswede et al. (2023). *TreeSatAI Benchmark Archive: a multi-sensor, multi-label dataset for tree species classification.* Earth System Science Data, 15, 681–710.
2. Fassnacht et al. (2016). *Review of studies on tree species classification from remotely sensed data.* Remote Sensing of Environment, 186, 64–87.
3. Zhu et al. (2017). *Deep learning in remote sensing: A comprehensive review and list of resources.* IEEE GRSM, 5(4), 8–36.
4. Lakshminarayanan et al. (2017). *Simple and scalable predictive uncertainty estimation using deep ensembles.* NeurIPS.
5. Wolpert (1992). *Stacked generalization.* Neural Networks, 5(2), 241–259.

---

## Author

**Can İpek** (Student No. 255B7005)
Advisor: **Gökhan Bilgin**
Remote Sensing / Image Processing course project.

## License

Released under the MIT License. The TreeSatAI dataset is distributed under its own license — see the
[dataset page](https://doi.org/10.5281/zenodo.6598390) for terms.

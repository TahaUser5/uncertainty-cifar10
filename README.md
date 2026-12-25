# Uncertainty-Aware Image Classification on CIFAR-10

**CNN vs MC Dropout vs Deep Ensembles: calibration, OOD detection and selective prediction**

AI semester project, PUCIT, University of the Punjab. Everything in this repo is reproducible from a single notebook on a free Kaggle T4 GPU (all six networks train in about 40 minutes).

## Question

A classifier that is 94% accurate is only trustworthy if its confidence is. This project compares three ways of getting uncertainty from the same ResNet-18 and asks: **is the extra compute of MC Dropout or an ensemble worth it, compared with a free post-hoc fix (temperature scaling)?**

| Method | What it is | Test-time cost |
|---|---|---|
| CNN | plain ResNet-18 | 1 pass |
| CNN + TS | same net, logits divided by a temperature fitted on a held-out split | 1 pass |
| MC Dropout | dropout kept on at test time, 30 stochastic passes averaged | 30 passes |
| Deep Ensemble | 5 independently trained CNNs averaged | 5 passes |

Setup: train on CIFAR-10 (45k train / 5k val for temperature fitting / 10k test). OOD sets: SVHN (far-OOD) and CIFAR-100 (near-OOD), 10k images each. Metrics: ECE, NLL, Brier, reliability diagrams; AUROC / AUPR / FPR@95 using predictive entropy and mutual information; accuracy-vs-coverage and AURC for selective prediction. CNN rows are mean ± std over 5 seeds.

## Main results

| Method | Acc | NLL | Brier | ECE | AUROC SVHN | AUROC CIFAR-100 | AURC |
|---|---|---|---|---|---|---|---|
| CNN | 0.9361 | 0.2129 | 0.0984 | 0.0276 | 0.9428 | 0.8821 | 0.0070 |
| CNN + TS | 0.9361 | 0.1931 | 0.0947 | **0.0068** | 0.9506 | 0.8884 | 0.0073 |
| MC Dropout | 0.9360 | 0.2086 | 0.0985 | 0.0230 | 0.9482 | 0.8824 | 0.0073 |
| Deep Ensemble | **0.9462** | **0.1583** | **0.0779** | **0.0059** | **0.9554** | **0.9010** | **0.0050** |

(OOD AUROC uses predictive entropy. Full tables with AUPR, FPR@95 and mutual information are in `results/`.)

| Method | Forward passes | Test inference, 10k images | Training time |
|---|---|---|---|
| CNN / CNN + TS | 1 | 0.82 s | 6.7 min |
| MC Dropout | 30 | 24.7 s | 6.8 min |
| Deep Ensemble | 5 | 4.1 s | 33.6 min |

![Reliability diagrams](results/reliability.png)

## Findings

1. **Temperature scaling is the cheap win.** One fitted scalar (about 1.41) cuts ECE from 0.0276 to 0.0068 at zero extra cost, close to the full 5-model ensemble (0.0059).
2. **The ensemble is best on everything else** (+1 point accuracy, NLL, Brier, near-OOD detection, selective prediction), but costs 5x training and inference compute. Most of the gain is already there at 3 to 4 members (see ablation).
3. **MC Dropout, as configured here, is not worth its cost.** Almost the same accuracy and OOD scores as the plain CNN, a small ECE gain, and 30x inference time. Its dropout rates were not tuned, so this is a statement about this setup, not about MC Dropout in general.
4. **Mutual information was a worse OOD score than entropy** for both MC Dropout and the ensemble (e.g. ensemble on SVHN: 0.904 vs 0.955).
5. **Temperature scaling does not help selective prediction** (AURC 0.0073 vs 0.0070): it fixes confidence values, not the ranking of which images are uncertain.
6. On SVHN the differences between CNN, CNN + TS and MC Dropout are within seed-to-seed noise (std about 0.005 to 0.007), so no ranking among them should be claimed.
7. **Under image corruptions (noise, blur, contrast, brightness, pixelation), every method becomes badly miscalibrated.** At the highest severity the plain CNN has ECE 0.40 at 42% accuracy; the ensemble is the most robust (ECE 0.27, 0.25 with temperature scaling). Temperature scaling fitted on clean data recovers only part of the damage, so it does not transfer to shifted data. MC Dropout is clearly better than the plain CNN under shift even though it was almost the same on clean data.

![Calibration under shift](results/shift.png)

![Ablation](results/ablation.png)

## Reproduce

1. Create a Kaggle notebook, upload `uncertainty_cifar10.ipynb`, set **Accelerator = GPU T4** and **Internet = On**.
2. Set `QUICK = True` in the first code cell for a few-minute smoke test, then `QUICK = False` and run all cells (or *Save Version -> Save & Run All*).
3. Datasets (CIFAR-10, CIFAR-100, SVHN) download automatically. Finished models are checkpointed, so an interrupted run resumes.
4. Outputs (CSV tables and PNG figures) are written to `results/`.

To run elsewhere you need an NVIDIA GPU and `pip install -r requirements.txt`.

## Try it on your own image

The last cells of the notebook run all four methods on any photo you give them and show prediction, confidence, entropy, mutual information, and an ANSWER / ABSTAIN decision. The abstain threshold is calibrated on clean CIFAR-10 test images. Note that images are shrunk to 32x32, and anything that is not one of the 10 classes (a person, a laptop) is genuinely out-of-distribution, which is a good way to see the uncertainty scores at work.

## Repo layout

```
.
├── uncertainty_cifar10.ipynb   # full experiment, executed outputs included
├── results/                    # CSV tables and PNG figures from the final run
├── report/                     # project report (PDF)
├── requirements.txt
└── LICENSE
```

## Limitations

- One dataset, one architecture, one training schedule.
- MC Dropout dropout rates and placement were not tuned.
- MC Dropout and the ensemble are single runs without confidence intervals; ensemble-size ablation uses the first m members rather than all subsets.
- Distribution shift is tested only with five synthetic corruption types at three severities (no natural shift); results there are averaged over corruption types from single runs.

## References

- Guo et al., *On Calibration of Modern Neural Networks*, ICML 2017.
- Gal and Ghahramani, *Dropout as a Bayesian Approximation*, ICML 2016.
- Lakshminarayanan et al., *Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles*, NeurIPS 2017.
- Ovadia et al., *Can You Trust Your Model's Uncertainty?*, NeurIPS 2019.
- He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016.

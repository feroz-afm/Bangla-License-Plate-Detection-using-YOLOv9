# Results and Analysis

All numbers come from the Kaggle training log. They are measured on the **validation split**
(918 images, 4,841 boxes) with the best checkpoint (`best.pt`, epoch 46).

## Final metrics
| Metric | Value |
|---|---:|
| Precision | 0.980 |
| Recall | 0.976 |
| F1 (from P and R) | 0.978 |
| mAP@50 | 0.992 |
| mAP@50-95 | 0.645 |
| Best F1 on the curve | 0.98 at confidence 0.45 |
| Inference (Tesla T4, 640 px) | 12.7 ms per image (about 14.4 ms with pre/post-processing, ~69 FPS) |
| Training time | 2.5 hours for 50 epochs |

## Confusion matrix (validation)
| | True plate | True background |
|---|---:|---:|
| **Predicted plate** | 4,777 (TP) | 142 (FP) |
| **Predicted background** | 64 (FN) | – |

About 98.7 % of ground-truth boxes are found; false positives are about 2.9 % of predictions.

## Learning progress
| Epoch | Precision | Recall | mAP@50 | mAP@50-95 |
|---:|---:|---:|---:|---:|
| 1 | 0.779 | 0.724 | 0.798 | 0.396 |
| 5 | 0.907 | 0.930 | 0.936 | 0.551 |
| 10 | 0.945 | 0.964 | 0.969 | 0.590 |
| 20 | 0.964 | 0.975 | 0.983 | 0.615 |
| 30 | 0.970 | 0.975 | 0.988 | 0.621 |
| 40 | 0.972 | 0.982 | 0.988 | 0.632 |
| **46 (best)** | **0.980** | **0.976** | **0.992** | **0.645** |
| 50 | 0.973 | 0.981 | 0.992 | 0.644 |

The full table is in [`results/metrics_per_epoch.csv`](../results/metrics_per_epoch.csv).

![Validation metrics per epoch](../assets/graphs/epoch_metrics.png)
![Training losses per epoch](../assets/graphs/epoch_losses.png)

## Observations
- **Fast convergence:** mAP@50 passes 0.95 by epoch 8 and then improves slowly; most later gains are in mAP@50-95.
- **Localisation is the open problem:** mAP@50 is almost saturated (0.992) but mAP@50-95 is 0.645, so boxes are
  found but not always tight at strict IoU thresholds. Small text-region boxes make high-IoU matching hard.
- **Mosaic switch-off:** at epoch 41 mosaic augmentation is disabled (`close_mosaic=10`). The DFL loss jumps once
  and class loss drops, the usual effect of training on whole images for the final epochs.
- **No overfitting sign:** validation metrics are still flat-to-rising at epoch 50 and validation losses fall
  together with training losses (see `results.png`).

## All graphs
| Graph | File |
|---|---|
| Training summary (losses + metrics) | [results.png](../assets/graphs/results.png) |
| Precision–confidence | [precision_curve.png](../assets/graphs/precision_curve.png) |
| Recall–confidence | [recall_curve.png](../assets/graphs/recall_curve.png) |
| Precision–recall | [pr_curve.png](../assets/graphs/pr_curve.png) |
| F1–confidence | [f1_curve.png](../assets/graphs/f1_curve.png) |
| Confusion matrix | [confusion_matrix.png](../assets/graphs/confusion_matrix.png) |
| Confusion matrix (normalised) | [confusion_matrix_normalized.png](../assets/graphs/confusion_matrix_normalized.png) |
| Label distribution | [labels_distribution.jpg](../assets/graphs/labels_distribution.jpg) |
| Validation metrics per epoch | [epoch_metrics.png](../assets/graphs/epoch_metrics.png) |
| Training losses per epoch | [epoch_losses.png](../assets/graphs/epoch_losses.png) |
| Dataset split | [dataset_split.png](../assets/graphs/dataset_split.png) |

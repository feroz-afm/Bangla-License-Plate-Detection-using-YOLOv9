# YOLOv9 Model

This project uses **YOLOv9-C**, the "compact" variant of YOLOv9 (Wang, Yeh and Liao, ECCV 2024), through the
Ultralytics implementation.

## Why YOLOv9?
YOLO detectors predict bounding boxes and confidence scores in a single forward pass over the whole image,
which makes them fast enough for real-time traffic cameras. YOLOv9 adds two ideas:

| Idea | What it does |
|---|---|
| **Programmable Gradient Information (PGI)** | An auxiliary reversible branch supplies complete input information to the loss during training, so deep layers get reliable gradients despite the *information bottleneck*. The branch is removed at inference, so it costs nothing at deployment. |
| **GELAN** (Generalized Efficient Layer Aggregation Network) | A backbone built from `RepNCSPELAN4` blocks that combines CSPNet and ELAN, giving better accuracy per parameter using only standard convolutions. |

The authors report that train-from-scratch YOLOv9 models beat earlier real-time detectors on MS COCO;
YOLOv9-C reaches 53.0 box AP there.

## Configuration used here
| Item | Value |
|---|---|
| Variant | YOLOv9-C (`yolov9c.yaml`) |
| Layers / parameters | 358 layers, 25.5 M parameters (25.3 M fused) |
| Compute | 103.7 GFLOPs at 640x640 |
| Initialisation | From scratch (no pretrained weights were transferred) |
| Head | `Detect`, 1 class (`license_plate`), anchor-free, DFL box regression |
| Losses | Box (CIoU), classification (BCE), Distribution Focal Loss |

## Architecture summary
```
Input 640x640
 └─ Backbone: Conv → Conv → RepNCSPELAN4 → ADown → RepNCSPELAN4 → ADown → RepNCSPELAN4 → ADown → RepNCSPELAN4
     └─ SPPELAN (multi-scale pooling)
 └─ Neck: top-down + bottom-up feature fusion (Upsample / Concat / ADown + RepNCSPELAN4)
 └─ Head: Detect on P3 (stride 8), P4 (stride 16), P5 (stride 32)
```
Small objects such as distant plates are mainly found on the stride-8 (P3) feature map.

## Weights
`best.pt` (51.6 MB, epoch 46) is not stored in git because of its size. Re-create it with
`python src/train.py`, or download it from the Kaggle notebook output and put it in `weights/best.pt`.

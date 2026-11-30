<div align="center">

# Bangla License Plate Detection using YOLOv9

**Single-pass detection of Bangladeshi (Bangla) vehicle license plates with YOLOv9-C, trained from scratch on Bangla LPDB-A**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.12-EE4C2C?logo=pytorch&logoColor=white)
![YOLOv9](https://img.shields.io/badge/Model-YOLOv9--C-00FFFF)
![Ultralytics](https://img.shields.io/badge/Ultralytics-8.4-111F68)
![Kaggle](https://img.shields.io/badge/Kaggle-Tesla%20T4-20BEFF?logo=kaggle&logoColor=white)
![mAP50](https://img.shields.io/badge/mAP%4050-0.992-success)
![License](https://img.shields.io/badge/License-MIT-green)

</div>

## Abstract

Automatic license plate recognition (ALPR) is a core building block of intelligent transportation systems, but
Bangla plates are harder than Latin-script plates: they contain two text lines, Bangla words, letters and digits,
and many different layouts and vehicle types. This project trains **YOLOv9-C** (Wang et al., ECCV 2024) to
localise Bangla license plate regions using the public **Bangla LPDB-A** dataset (Shomee & Sams, DICTA 2021).
After merging both parts of the dataset (4,592 images, 24,174 boxes) and training for 50 epochs on a single
Tesla T4, the best model reaches **precision 0.980, recall 0.976, mAP@50 0.992 and mAP@50-95 0.645** on the
validation split, at about **14 ms per image**. The repository contains the full Kaggle notebook, reusable
scripts for data preparation, training and inference, all training graphs and a critical discussion of the
results and their limitations.

## Highlights

| | |
|---|---|
| **Task** | Object detection of Bangla license plate regions (1 class) |
| **Model** | YOLOv9-C, 25.5 M parameters, 103.7 GFLOPs, trained from scratch |
| **Data** | Bangla LPDB-A, 4,592 images / 24,174 boxes, split 70 / 20 / 10 |
| **Result** | mAP@50 **0.992**, mAP@50-95 **0.645**, F1 **0.98** (validation) |
| **Speed** | 12.7 ms inference per 640 px image on a Tesla T4 |
| **Next step** | OCR of the detected plate for full Bangla ALPR |

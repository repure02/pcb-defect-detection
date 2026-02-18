# PCB Defect Detection using Faster R-CNN

## Overview

This project implements an end-to-end object detection pipeline for automated PCB defect detection using PyTorch.

The system includes:

* Custom COCO dataset parsing
* Fine-tuning of a pretrained Faster R-CNN model
* Learning rate scheduling and validation monitoring
* Quantitative test analysis
* Visualization of detection results

The model is trained on the DeepPCB dataset (COCO format) and detects the following defect types:

* copper
* mousebite
* open
* pin-hole
* short
* spur

---

## Dataset

* Format: COCO
* Total images: 1500
* Splits: train / valid / test
* Each image contains multiple bounding box annotations

The dataset includes diverse PCB defect instances with varying sizes and spatial distributions.

---

## Model

* Architecture: Faster R-CNN (ResNet50-FPN backbone)
* Pretrained on: COCO dataset
* Fine-tuned for: 8 epochs
* Learning rate scheduler: StepLR (LR decay after 3 epochs)
* Best validation loss: **0.3047**

The validation loss steadily decreased during training and stabilized after learning rate decay, indicating stable convergence.

---

## Simple Test Evaluation (Confidence Threshold = 0.7)

A lightweight quantitative evaluation was performed on the test set by analyzing predictions above a confidence threshold of 0.7.

| Class     | Detections | Avg Confidence |
| --------- | ---------- | -------------- |
| copper    | 283        | 0.993          |
| mousebite | 388        | 0.988          |
| open      | 349        | 0.989          |
| pin-hole  | 323        | 0.982          |
| short     | 275        | 0.977          |
| spur      | 295        | 0.987          |

Observations:

* The number of predicted detections per class closely matches the ground-truth distribution in the test set.
* This suggests stable and balanced model behavior across defect categories.
* High average confidence scores (~0.98–0.99) indicate strong class separation.

Note: Full COCO mAP evaluation was not computed in this version.

---

## Qualitative Results

Example detections from the test set:

![Prediction Example 1](assets/preds/77000094_test_jpg.rf.b37487b4b362663ab2ece726da1bcee7.jpg)

![Prediction Example 2](assets/preds/50600052_test_jpg.rf.478d3021bf7acd1fb080ad4e129b115a.jpg)

---

## Training

```bash
python src/train.py
```

---

## Inference

```bash
python src/predict_and_visualize.py
```

Predictions are saved to:

```
outputs/preds/
```

---

## Project Structure

```
src/
  dataset.py
  train.py
  predict_and_visualize.py
```

---

## Future Improvements

* Compute full mAP using the COCO evaluation API
* Add data augmentation (horizontal flip, color jitter)
* Compare with alternative detection architectures (RetinaNet, YOLO)
* Implement IoU-based precision and recall metrics

---

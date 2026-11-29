---
title: YOLO
synonyms:
  - You Only Look Once
  - YOLOv8
related:
  - Object Detection
  - Detection Head
  - COCO
  - Tensor
---
**YOLO** (You Only Look Once) is a family of real-time [object detectors](/ai-glossary/object-detection/). A single network predicts class scores and box geometry in one forward pass; a [detection head](/ai-glossary/detection-head/) emits those as [tensors](/ai-glossary/tensor/), then non-maximum suppression (NMS) thins overlapping boxes.

Modern Ultralytics builds (YOLOv8 and later) ship as `.pt` weights you load for [inference](/ai-glossary/inference/). The stock COCO-pretrained nano model knows everyday classes (person, car, …) and has **no** `fire` / `smoke` label. Fire detection needs a fine-tune (or other weights) whose class list includes fire and smoke.

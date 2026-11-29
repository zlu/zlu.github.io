---
title: Object Detection
synonyms:
  - Detector
related:
  - YOLO
  - Detection Head
  - COCO
  - False Positive
  - Tensor
---
**Object detection** finds instances of known classes in an image and returns each as a labeled box (sometimes a mask). Classical detectors such as [YOLO](/ai-glossary/yolo/) use a [detection head](/ai-glossary/detection-head/) that outputs box [tensors](/ai-glossary/tensor/) and class scores, then NMS.

Evaluation on [COCO](/ai-glossary/coco/)-style benchmarks measures localization and classification together. A [false positive](/ai-glossary/false-positive/) is a box on something that is not a true instance of the predicted class (for example, a `fire` box on printed flame art).

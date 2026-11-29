---
title: False Positive
synonyms:
  - FP
  - Type I Error
related:
  - Object Detection
  - YOLO
  - HSV
---
A **false positive** is an alarm or prediction that fires when the target condition is absent. In [object detection](/ai-glossary/object-detection/), that is a box whose class is wrong for that region (for example, labeling printed flames as `fire`).

Classical [HSV](/ai-glossary/hsv/) fire masks and fire/smoke [YOLO](/ai-glossary/yolo/) models can both false-positive on posters, neon, and sunsets, because those scenes share color or texture with real combustion. Sensor fusion (heat or smoke as a primary gate) is one way production systems reduce that class of error.

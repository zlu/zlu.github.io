---
title: HSV
synonyms:
  - Hue Saturation Value
  - HSB
related:
  - False Positive
  - Object Detection
---
**HSV** (Hue, Saturation, Value) is a color space that separates tint (hue) from intensity (value) and colorfulness (saturation). In OpenCV, hue wraps around on a 0-179 scale for 8-bit images, so red often needs two bands near 0 and near 179.

Classical “fire-like” image masks usually threshold orange / yellow / red hues in HSV, then clean the mask with morphology. That is cheap and brittle: printed flame art, neon, and sunsets can sit in the same bands as real fire and produce a [false positive](/ai-glossary/false-positive/).

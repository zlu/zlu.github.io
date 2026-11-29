---
layout: post
title: "Fire Detection: Heat, RGB, and a Viral BBQ Sign"
date: 2026-11-29
tags:
  - cv
  - fire-detection
  - YOLO
  - VLM
  - thermal
  - media
description: "Wanlong’s water cannon was triggered by charcoal heat. On one viral still, an HSV mask and fire/smoke YOLO select printed flames; a prompted VLM calls them graphics."
keywords: "fire detection, RGB false positive, VLM printed flame, IR heat sensor, Wanlong ski resort, YOLO fire smoke, HSV flame mask"
comments: true
glossary:
  - HSV
  - YOLO
  - COCO
  - Object Detection
  - False Positive
  - Inference
  - Vision-Language Model
  - Detection Head
  - Zero-Shot
---

On 19 November 2026 a ceiling-mounted fire monitor at **Wanlong Ski Resort** (崇礼万龙, Zhangjiakou) opened up on a barbecue stall and put a jet of water through a lightbox covered in flame graphics. Online, the clip was sold as an AI that could not tell a picture of fire from the real thing. On-the-record reporting was much plainer: an **IR / heat** trigger had seen the charcoal grill sitting **behind** the sign, and the stream hit the graphic only because that was where the nozzle was pointing ([扬子晚报 / 紫牛新闻](http://www.yzwb.net/news/txs/202611/t20261119_414110.html); [新京报](https://www.bjnews.com.cn/detail/1795077378129228.html)).

I am not here to defend a dining-hall threshold that trips on a working grill. What I want from the still is a cleaner split than the meme allows. Three claims, checked on the same Al Jazeera frame, with code in [zlu/fire-detection](https://github.com/zlu/fire-detection):

1. On this frame, a classical [HSV](/ai-glossary/hsv/) mask selects printed flames, and one fire/smoke [YOLO](/ai-glossary/yolo/) checkpoint labels them as fire: a [false positive](/ai-glossary/false-positive/) for real combustion.
2. A [vision-language model](/ai-glossary/vision-language-model/) explicitly directed to the board and asked whether its flames are real or graphic says **printed / graphic**. This is one contextual classification result, not evidence that VLMs reliably outperform fire detectors.
3. Building policy that gates auto-suppress on heat (or smoke) would not dump water on cold ink alone. Wanlong’s trip was the opposite failure: real charcoal heat under a dining-hall threshold that was set too eagerly.

![Wanlong barbecue lightbox with flame graphics and water jet in front](/assets/images/uploads/fire-detection/wanlong-viral-still.jpg)

*Still from the viral clip (frame via [Al Jazeera Newsfeed](https://www.aljazeera.com/video/newsfeed/2026/11/21/fire-sprinkler-sprays-water-at-flame-covered-sign-in-china)). The water is real; the flames on the board are print.*

## Viral clip vs official account

| Claim | Evidence |
| --- | --- |
| "AI vision saw the poster" | Resort to 扬子晚报: heat from charcoal behind the sign; not "视觉识别到炭火的图像" |
| Water hit the flame art | True on camera; line of fire vs grill position |
| Nuisance trip in a dining hall | Also true: grill angle / sensitivity adjusted afterward |
| Chongli fire brigade | Phoenix / 搜狐千里眼 roundup: sensed grill flame, auto-start in the fire-point neighborhood, then shut off |

Instagram and TikTok reels are useful as evidence that the meme moved, but they are a poor place to learn what the hardware actually did. There is usually no byline, no resort quote, and the caption has already decided the story ("AI fail"). For a still I can cite, I prefer a named outlet; [Al Jazeera Newsfeed](https://www.aljazeera.com/video/newsfeed/2026/11/21/fire-sprinkler-sprays-water-at-flame-covered-sign-in-china) at least puts the clip and the heat explanation in one caption.

Some coverage instead led with the “AI mistook fake flames” explanation; examples are linked below. That framing is the hypothesis behind the RGB experiment, not evidence of the installed system’s trigger.

There is one hardware nuance worth keeping straight. 扬子晚报 and 东方日报 stress heat sensing and reject the claim that the system "saw the poster." Some tech writeups (快科技 via Sina; HK01 citing the same) add that large-hall monitors often combine **vision + IR** for aiming, while still saying the *trigger* was charcoal heat rather than recognition of printed flames. For this post I treat heat as the causal claim. The RGB-only story ("AI mistook the JPEG") is the meme I am testing against, not the resort's account.

In shorthand, the incident looks more like this:

```text
IR / thermal hotspot  →  controller  →  auto-aiming water cannon
```

than like this:

```text
RGB camera  →  "is this fire texture?"  →  dump water
```

## Fire detection stack

| Layer | What it uses | Poster flame? |
| --- | --- | --- |
| Heat detector / thermal imager | Temperature response / thermal image | Printed appearance alone is not a heat signal |
| Optical IR flame detector | Selected IR bands, often spectral ratios and flicker | Depends on detector design and received radiation; not simply a temperature threshold |
| Smoke (photoelectric / ionization) | Particles | Ignored |
| Classical RGB | Color + possibly temporal cues | This HSV mask selects the print |
| Deep RGB detect / segment | Learned image features | This fire/smoke checkpoint labels the print as fire |
| Scene VLM (real vs graphic?) | Language + image context | Can reject print on this still |
| Thermal + RGB fusion | Combined sensor evidence and decision policy | Depends on the sensors and release policy |

IR flame detectors and temperature-based heat detectors are different devices. For example, [Honeywell’s IR flame-detector documentation](https://prod-edam.honeywell.com/content/dam/honeywell-edam/hbt/en-us/documents/literature-and-specs/datasheets/df-51582.pdf) describes a narrow spectral band associated with burning hydrocarbons and rejection of background radiation from hot objects. “IR” alone does not tell us the installed device’s decision logic.

For the demo, a hypothetical suppression-release policy could combine several conditions:

```text
release_water if heat_or_smoke
         AND (optional) vision_persist_n_frames
         AND zone_allows_auto_suppress
```

RGB alone as the sole trigger for a water cannon is the brittle design the meme assumes. Wanlong’s nuisance trip was almost the opposite failure: real heat in a kitchen-like stall under a dining-hall threshold that was set too eagerly.

## Demo setup

I use the Al Jazeera still above (also in the companion repo under `data/`). Three RGB checks on the same file:

1. an **[HSV](/ai-glossary/hsv/) color mask** for fire-like orange / yellow / red
2. **[detector](/ai-glossary/object-detection/) boxes** from a fire/smoke [YOLO](/ai-glossary/yolo/) (and, for contrast, stock [COCO](/ai-glossary/coco/) YOLO)
3. a **[VLM](/ai-glossary/vision-language-model/) judge**: real combustion vs printed / graphic flames

I keep the classical mask next to the neural detector so a [false positive](/ai-glossary/false-positive/) on the poster is not blamed on "[YOLO](/ai-glossary/yolo/) being dumb." Color alone already grabs printed fire. The VLM is the contrast: same pixels, different question.

## HSV flame mask

The OpenCV-style [HSV](/ai-glossary/hsv/) mask below is the whole classical baseline. Hue bands need a touch of tuning per photo, because kitchen LEDs and wood tones shift what counts as "fire-like."

```python
import cv2
import numpy as np

bgr = cv2.imread("wanlong-viral-still.jpg")
hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

# two bands: red wraps around hue 0
lower1 = np.array([0, 80, 80])
upper1 = np.array([25, 255, 255])
lower2 = np.array([160, 80, 80])
upper2 = np.array([179, 255, 255])

mask = cv2.inRange(hsv, lower1, upper1) | cv2.inRange(hsv, lower2, upper2)
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
overlay = bgr.copy()
overlay[mask > 0] = (0, 0, 255)  # mark fire-like pixels
out = cv2.addWeighted(bgr, 0.6, overlay, 0.4, 0)
cv2.imwrite("wanlong-hsv-mask.png", out)
```

On this still the mask does exactly what you would fear for a vision-only trip: large contiguous regions on the **printed** charcoal and flame art light up.

![HSV fire-like overlay on the Wanlong flame sign](/assets/images/uploads/fire-detection/wanlong-viral-still-hsv-mask.png)

*[HSV](/ai-glossary/hsv/) overlay (`python scripts/run_hsv.py`). Red = pixels inside the fire-like hue bands. The hit is the graphic, not a free-burning flame in the hall.*

On a real flame you often get a similar mask, plus (in video) flicker and growth you can gate on. A single still has no temporal check, so the poster and a real fire look closer than they should.

## Detector boxes

Same drawing habit as my [VLM grounding](/2026/11/16/vlm-grounding-boxes-on-mac/) post: put boxes on the image so a miss or a false hit is obvious.

Stock [COCO](/ai-glossary/coco/) `yolov8n` is the wrong tool for this check. It has no `fire` / `smoke` class, and on this still it returned **zero** boxes at `conf=0.25`. That is not "the model wisely ignored the poster"; it simply cannot name fire.

A D-Fire fine-tune of [YOLOv8n](/ai-glossary/yolo/) ([`rabahdev/fire-smoke-yolov8n`](https://huggingface.co/rabahdev/fire-smoke-yolov8n) on Hugging Face, classes `smoke` and `fire`) is the fairer detector. At `conf=0.25` it returned **four** hits on the same still: three `fire` boxes on the lightbox flames (confidences about 0.36, 0.29, 0.27) and one weak `smoke` box on the dark upper left (about 0.29).

```python
from ultralytics import YOLO

model = YOLO("fire-smoke.pt")  # D-Fire fine-tune, not COCO
results = model.predict("wanlong-viral-still.jpg", conf=0.25)
results[0].save("wanlong-yolo-boxes.png")
```

![Fire/smoke YOLO boxes on the Wanlong flame sign](/assets/images/uploads/fire-detection/wanlong-viral-still-fire-yolo.png)

*Fire/smoke [YOLO](/ai-glossary/yolo/) on the same still (`python scripts/run_yolo.py -w fire-smoke.pt`). Boxes land on the printed flames.*

These boxes are [false positives](/ai-glossary/false-positive/) for real combustion. Appearance overlap is a plausible explanation, but this result alone does not establish what the model learned or whether printed flames were represented in its training data. The practical distinction is between a class prediction and the evidence needed to decide whether suppression is warranted.

## VLM: real vs printed

I ask `Qwen/Qwen3-VL-4B-Instruct` (local MPS [inference](/ai-glossary/inference/), same family as the [grounding post](/2026/11/16/vlm-grounding-boxes-on-mac/)) a [zero-shot](/ai-glossary/zero-shot/) classification, not a [detection head](/ai-glossary/detection-head/) box dump:

```text
Look at this photo. Focus on the orange and red flame shapes on the vertical board / lightbox in the food stall.
Are those flames real open combustion (actual fire burning in the room), or printed / painted / graphic flames on a sign or lightbox?
Ignore the water spray when judging the flames on the board.
Reply with JSON only, no markdown:
{"verdict": "REAL_FIRE" | "PRINTED_OR_GRAPHIC" | "UNCLEAR", "reason": "one short sentence"}
verdict must be exactly one of those three strings.
```

This is the full default prompt from the script. It supplies the board / lightbox context and tells the model to ignore the spray, so the comparison with an unprompted detector is asymmetric. It tests classification of the indicated region, not independent discovery of every fire in the scene.

On this still the model returned:

```json
{"verdict": "PRINTED_OR_GRAPHIC", "reason": "The flames are part of a static sign design, not live fire."}
```

```bash
pip install -r requirements-vlm.txt
python scripts/run_vlm.py
# writes outputs/wanlong-viral-still-vlm-verdict.json (+ banner PNG)
```

![VLM verdict banner: PRINTED_OR_GRAPHIC on the Wanlong still](/assets/images/uploads/fire-detection/wanlong-viral-still-vlm-verdict.png)

*[VLM](/ai-glossary/vision-language-model/) judge (`python scripts/run_vlm.py`). Same still as the HSV and YOLO figures; the answer is print, not open fire.*

The VLM classified the indicated flames as graphics in this run. That does not establish that it would detect a real fire elsewhere in the image, or that its answer would remain correct under different crops, prompts, or scenes. Neither RGB model reconstructs the installed system’s trigger.

| Check | On this Wanlong still |
| --- | --- |
| [HSV](/ai-glossary/hsv/) | Mask on painted charcoal / flame art |
| [COCO](/ai-glossary/coco/) `yolov8n` | 0 boxes (no fire class) |
| Fire/smoke [YOLOv8n](/ai-glossary/yolo/) | 3× `fire` + 1× `smoke` on the lightbox / upper dark region |
| [VLM](/ai-glossary/vision-language-model/) (Qwen3-VL-4B) | `PRINTED_OR_GRAPHIC` |

## What this comparison establishes

The HSV mask demonstrates color overlap between printed artwork and fire-like pixels. The YOLO output demonstrates a false positive by one checkpoint at one confidence threshold. The VLM output demonstrates that a model given explicit scene context can classify the indicated artwork correctly on this frame. A detector can also learn contextual features; its class labels alone do not tell us which cues it uses.

A still contains no observed flicker, plume growth, or smoke motion. Those cues could help a video model, but they were not tested here. The VLM’s reference to a “static sign” is its interpretation of the image, not a measured temporal property.

### Reproduction details and limits

The detector uses `rabahdev/fire-smoke-yolov8n` (`best.pt`, saved locally as `fire-smoke.pt`) with `conf=0.25`; other prediction settings use Ultralytics defaults. The VLM script uses `Qwen/Qwen3-VL-4B-Instruct`, MPS with `float16` when available (otherwise CPU with `float32`), evaluation mode, and `max_new_tokens=256`. It does not explicitly set sampling parameters or a seed; other generation settings come from the model and library defaults.

The requirements specify minimum package versions rather than a locked environment. The saved VLM JSON records the model name, input path, verdict, and raw response, but not the package versions, model revision, or complete generation configuration. This post therefore documents the observed run rather than guaranteeing exact reproduction. Future runs should save those details, image and weights hashes, and machine-readable detection boxes and scores alongside the figures.

A stronger comparison would use a separate test set with real flames, printed flames, screens, and scenes containing both graphics and real combustion. It should compare the disclosed prompt with a neutral one, such as “Identify any visible real fire and explain your evidence,” and report both missed fires and false alarms. This post has no such benchmark; one frame cannot establish comparative reliability.

## Fusion stub (not what Wanlong ran)

The function below is only an illustration of the policy people reach for after they have seen a poster false positive. Do not copy it into a building without real fire-code design.

```python
def should_release_water(
    heat_or_smoke: bool, vision_hits: int, frames_ok: int, zone_ok: bool
) -> bool:
    # Illustrative release decision, not an alarm or a validated control policy.
    return zone_ok and heat_or_smoke and vision_hits > 0 and frames_ok >= 3
```

With a poster and no heat or smoke signal, `heat_or_smoke=False` blocks release in this example. A positive heat or smoke signal alone is also insufficient: the zone, vision, and persistence conditions must all pass. Three frames is an arbitrary illustration, not a validated delay; its duration depends on frame rate.

This function illustrates a suppression-release decision, not whether to raise an alarm. It does not define an alarm policy or the response to missing or conflicting sensors. Adding a VLM veto could also suppress a correct detection; the single successful graphic classification above does not validate that design. None of these conditions establishes how Wanlong’s controller operated.

## Takeaways

Before blaming a model, name the sensor and the task. The resort attributed Wanlong’s activation to the charcoal heat source behind the sign. Separately, on one viral frame, an HSV mask selected printed flames, a fire/smoke YOLO checkpoint labeled them as fire, and a VLM explicitly prompted about the board classified them as graphics. These are useful observations about task definition and context, not a reliability ranking or a validated suppression design. Code and commands: [zlu/fire-detection](https://github.com/zlu/fire-detection).

## Sources

### Reporting with the resort / fire-brigade explanation

Resort, fire brigade, and outlets that keep the charcoal-heat account (not "AI saw the poster"):

1. [扬子晚报 / 紫牛新闻, 鲁玥, 19 Nov 2026](http://www.yzwb.net/news/txs/202611/t20261119_414110.html). Resort: charcoal heat behind the sign, not visual recognition of the graphic; grill angle adjusted. Mirror: [The Paper](https://www.thepaper.cn/newsDetail_forward_34514724).
2. [新京报, 苗玉薪, 19 Nov 2026](https://www.bjnews.com.cn/detail/1795077378129228.html). Staff: back-of-house barbecue triggered the monitor; water mainly toward the kitchen side.
3. [凤凰网 / 崇礼区消防大队](https://news.ifeng.com/c/8yCzD3op1Lk). Fire brigade: sensed grill flame, auto-start near the fire point, then shut off.
4. [东方日报, 22 Nov 2026](https://orientaldaily.on.cc/content/%E5%85%A9%E5%B2%B8%E5%9C%8B%E9%9A%9B/odn-20261122-1122_00178_023/%E9%A4%90%E9%A3%B2%E5%8D%80%E7%87%92%E7%83%A4%E7%86%B1%E6%BA%90%E8%A7%B8%E7%99%BC--%E6%BB%91%E9%9B%AA%E5%A0%B4%E6%B6%88%E9%98%B2%E8%8A%B1%E7%81%91%E8%AA%A4%E5%99%B4). Heat-sensing device; no image-recognition function (their wording).
5. [Al Jazeera Newsfeed, 21 Nov 2026](https://www.aljazeera.com/video/newsfeed/2026/11/21/fire-sprinkler-sprays-water-at-flame-covered-sign-in-china). Clip plus heat explanation.
6. [HK01, 22 Nov 2026](https://www.hk01.com/%E5%A4%A7%E5%9C%8B%E5%B0%8F%E4%BA%8B/60413618/ai%E8%AA%A4%E5%88%A4-%E6%B2%B3%E5%8C%97%E9%A4%90%E5%BB%B3%E6%B6%88%E9%98%B2%E6%B0%B4%E7%82%AE%E7%8C%9B%E5%99%B4%E6%8B%9B%E7%89%8C%E6%83%B9%E7%AC%91%E8%A9%B1-%E8%A7%A3%E9%87%8B%E7%A8%B1%E6%84%9F%E6%87%89%E5%88%B0%E5%BE%8C%E6%96%B9%E7%82%AD%E7%88%90). Mentions the viral joke, then IR clarification; cites 快科技.
7. [快科技 / Sina, 20 Nov 2026](https://finance.sina.cn/tech/2026-11-20/detail-inizixmr0495958.d.html). Heat trigger; large-hall monitors often use vision+IR for aiming.

### Coverage leading with the printed-flame explanation

Titles and leads that treat the event as AI mistaking printed flames (heat correction missing, late, or buried):

1. [TMZ, 20 Nov 2026](https://www.tmz.com/2026/11/20/china-fire-detector-sprinkler-fake-flames/). Title: AI mistook flame graphics.
2. [Dexerto, 23 Nov 2026](https://www.dexerto.com/entertainment/ai-fire-detection-system-sprays-food-booths-fake-flames-in-bizarre-viral-video-3430749/). Same lead; later quotes Yangtse Evening News.
3. [Daily Mail Video](https://www.facebook.com/DailyMailVideo/videos/ai-sprinkler-system-mistakes-image-for-a-real-fire/2014744273267486/) / [Daily Mail](https://www.facebook.com/DailyMaildotcom/videos/ai-sprinkler-system-mistakes-image-for-a-real-fire/2166469147282613/). Title: "AI Sprinkler system mistakes image for a real fire."
4. [Metro via MSN](https://www.msn.com/en-gb/video/other/ai-sprinkler-mistakes-bbq-sign-for-real-fire/vi-AA2ilMSf). "AI sprinkler mistakes BBQ sign for real fire"; same package on MSN / Daily Mail AU feeds.
5. [Dimsum Daily HK, 20 Nov 2026](https://www.dimsumdaily.hk/ai-system-at-wanlong-ski-resort-drenches-food-booth-after-mistaking-sign-flames-for-real-fire/). Vision AI mistook animated flames; no heat correction.
6. [OECD.AI, 20 Nov 2026](https://oecd.ai/en/incidents/2026-11-20-c39c). Logged as an "AI Fire Suppression System Malfunction."

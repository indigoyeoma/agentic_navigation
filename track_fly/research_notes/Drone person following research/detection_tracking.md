# Person detection, pose and single-object tracking for a Jetson AGX Orin person-following drone (2024–2026)

Scope: what detector, pose and tracker to adopt for "Track Fly" (shadow-mode person follower on Jetson AGX Orin 32 GB, JetPack 6.2, TensorRT 10.3, onnxruntime-gpu 1.20 with TRT EP, no PyTorch, 50 W, CPU 1.5 GHz cap, GPU shared with vLLM at 60–98% busy), and how to speed up inference. Baseline: YOLOv8n COCO TRT FP16 at 640, 7.9 ms quiet / 14.5 ms p50 / 21.7 ms p95 under load; RefCOCO recall 87% @0.40; 60–120 px persons 35%; head-and-shoulders crops 55%; box-bottom ranging overestimates range by 24–52% when legs are occluded.

Hardware caveat for every number below: published "AGX Orin" figures are almost always the 64 GB dev kit in MAXN with jetson_clocks on an idle GPU. Our 32 GB unit at 50 W with vLLM on the same GPU will be slower and spikier. Treat published figures as relative rankings, not absolute predictions.

## Q1. Newer real-time detectors: COCO AP, Orin latency, licences, small-person recall

### Takeaway
Among small detectors, the best accuracy for the cost is now YOLO26 (Ultralytics, Jan 2026, NMS-free, AGPL), the DETR family with Apache licences (D-FINE / DEIM-D-FINE, RF-DETR Nano–Large, RT-DETRv4), and DEIMv2 (custom licence, needs TensorRT ≥10.6 for FP16, so it is risky on our TensorRT 10.3). The only Jetson-measured number for a current small model is YOLO26n at 2.62 ms TRT FP16 on an AGX Orin 64 GB (inference only). Moving from an "n" model to an "s" model is worth about +7–9 COCO AP for roughly 1.5–2.3× the T4 latency. The licence split matters: Ultralytics models (YOLO11/12/26, and YOLOv8 which we already use) are AGPL-3.0, while D-FINE, DEIM and RF-DETR N/S/M/L are Apache-2.0.

### Cited Findings
**Ultralytics family (AGPL-3.0 or Enterprise)**
- **YOLO26** (released Jan 2026). Changes: an optional NMS-free one-to-one head (`nms=False`), no DFL, ProgLoss, STAL (Small-Target-Aware Label Assignment) and the MuSGD optimiser. COCO mAP50-95 at 640 (T4 TRT latency, NMS-free head): n 40.9 (40.1 e2e), 1.7 ms, 2.4 M params, 5.5 GFLOPs; s 48.6 (47.8 e2e), 2.5 ms; m 53.1, 4.7 ms; l 55.0, 6.2 ms; x 57.5, 11.8 ms. A P2 (small-object) head is shipped only as a YAML, with no released weights. Licence AGPL-3.0 or Enterprise — [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/)
- **YOLO26n measured on Jetson** at 640, inference only, excluding pre/post-processing. The table uses a small eval set (mAP ≈0.48, so not full COCO), and power mode is not stated:
  - AGX Orin 64 GB: TRT FP32 4.18 ms, FP16 2.62 ms, INT8 2.30 ms (mAP 0.477 → 0.479 FP16 → 0.464 INT8).
  - Orin NX 16 GB: FP16 4.13 ms, INT8 3.49 ms (INT8 mAP drop ≈3 points).
  - Orin Nano Super: FP16 4.57 ms, INT8 3.80 ms.
  - The page also says DLA "mainly improves throughput and energy efficiency, not latency", and that unsupported layers fall back to the GPU — [Ultralytics Jetson guide](https://docs.ultralytics.com/guides/nvidia-jetson/)
- **YOLO11** (released 27 Sep 2024). COCO mAP50-95 / T4 TRT10 latency: n 39.5 / 1.5 ms (2.6 M, 6.5 GFLOPs); s 47.0 / 2.5 ms; m 51.5 / 4.7 ms. AGPL-3.0 and Enterprise — [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/)
- **YOLO12** (attention-centric, community release). n 40.6 / 1.64 ms T4; s 48.0 / 2.61 ms; m 52.5 / 4.86 ms. Ultralytics calls it a release that "may exhibit training instability, elevated memory consumption, and slower CPU throughput" and recommends YOLO11 or YOLO26 for production. Pretrained weights exist for detection only. Listed as AGPL-3.0 — [Ultralytics YOLO12](https://docs.ultralytics.com/models/yolo12/)
- **YOLOv10** (May 2024, NMS-free via consistent dual assignments). n 38.5 AP / 1.84 ms T4 FP16; s 46.3 / 2.49 ms; m 51.1 / 4.74 ms — [Ultralytics YOLOv10](https://docs.ultralytics.com/models/yolov10/)

**DETR family**
- **D-FINE** (Apache-2.0). COCO AP, latency on T4 TRT 10.4 FP16 at batch 1: N 42.8 / 2.12 ms (4 M, 7 GFLOPs); S 48.5 / 3.49 ms; M 52.3 / 5.62 ms; L 54.0 / 8.07 ms. With Objects365 pretraining: S 50.7, M 55.1, L 57.3. The README warns that Objects365 checkpoints "should not be assumed to be commercially cleared". ONNX export is via `tools/deployment/export_onnx.py` (needs PyTorch) — [D-FINE repo](https://github.com/Peterande/D-FINE)
- **DEIM** (CVPR 2025, Apache-2.0 badge). Retrains D-FINE/RT-DETRv2 at the same latency. DEIM-D-FINE N 43.0 (2.12 ms), S 49.0 (3.49 ms), M 52.7, L 54.7, X 56.5. DEIM-RT-DETRv2-S 49.0 (4.59 ms) — [DEIM repo](https://github.com/ShihuaHuang95/DEIM)
- **DEIMv2** (26 Sep 2025, DINOv3 features, arXiv 2509.20787):
  - COCO AP / latency: Atto 23.8 / 1.10 ms (0.5 M); Femto 31.0 / 1.45 ms; Pico 38.5 / 2.13 ms (1.5 M); N 43.0 / 2.32 ms (3.6 M); S 50.9 / 5.78 ms (9.7 M, 49.5 GFLOPs); M 53.0 / 8.80 ms. The latency GPU is not stated.
  - Licence is a custom "DEIMv2 License"; commercial use requires contacting the authors.
  - **"TensorRT ≥ 10.6 is recommended for FP16; TensorRT 10.4 may produce incorrect FP16 outputs."**
  - No pre-exported ONNX — [DEIMv2 repo](https://github.com/Intellindust-AI-Lab/DEIMv2)
- **RF-DETR** (Roboflow, ICLR 2026, arXiv 2511.09554). T4 TRT FP16 at batch 1:
  - Nano 48.4 AP at 384×384, 2.3 ms; Small 53.0 at 512, 3.5 ms; Medium 54.7 at 576, 4.4 ms; Large 56.5 at 704, 6.8 ms.
  - Nano–Large are **Apache-2.0**. Atto/Femto/Pico/XL/2XL are under PML 1.0 (commercial self-hosting needs an Enterprise add-on).
  - A keypoint preview model gets 71.8 COCO-kp AP at 9.7 ms T4 (Apache-2.0) — [RF-DETR repo](https://github.com/roboflow/rf-detr)
  - ONNX export is via `pip install "rfdetr[onnx]"` — [RF-DETR export docs](https://rfdetr.roboflow.com/1.6.4/learn/export/)
- **RT-DETRv4** (arXiv 2510.25257, 29 Oct 2025; distils vision-foundation-model features at no inference cost). S/M/L/X 49.7/53.5/55.4/57.0 AP at 273/169/124/78 FPS on T4 TRT FP16. The README lists 3.66/5.91/8.07/12.90 ms and AP 49.8/53.7 for S/M (a 0.1 AP discrepancy with the paper) — [arXiv 2510.25257](https://arxiv.org/abs/2510.25257)

**Isaac ROS and recent pipelines (Jetson-measured)**
- **Isaac ROS (release-5.0) on AGX Orin.** RT-DETR graph (SyntheticaDETR, 720p): 87.3 fps / 13 ms latency (Orin Nano 8 GB: 40 fps / 27 ms). DetectNet graph 544p: 73.5 fps / 15 ms. The page has no YOLOv8 row — [Isaac ROS performance summary](https://nvidia-isaac-ros.github.io/performance/index.html)
- **FlyPose (WACV 2026, Jetson-measured).** RT-DETRv2-S person detector at **1280 px input on AGX Orin: 13 ms, TensorRT FP32** — [FlyPose arXiv 2601.05747v2](https://arxiv.org/html/2601.05747v2)

**Tooling**
- **trtutils** (MIT): a TensorRT wrapper with CUDA preprocessing, CUDA graphs, pagelocked/unified memory, and a model download + ONNX export CLI for "many popular architectures". Its published Jetson plots (AGX Orin 64 GB/32 GB, Orin NX, Orin Nano) cover only YOLOv8n/m — [trtutils](https://github.com/justincdavis/trtutils); RT-DETRv2 r18–r101 and RF-DETR n/s/m are covered in its [RT-DETR tutorials](https://trtutils.readthedocs.io/en/latest/tutorials/rtdetr/index.html)

### Inferences
- **Scaling to our box.** On the same model, T4 → AGX Orin 64 GB is about 1.5× (YOLO26n: 1.7 ms T4 vs 2.62 ms Orin FP16). As a crude estimate for our loaded 32 GB box, take our YOLOv8n inference (9.8 ms p50 under load) and multiply by (candidate T4 latency / YOLO11n T4 1.5 ms):
  - YOLO26n: ~11 ms
  - DEIM-D-FINE-N: ~14 ms
  - RF-DETR-Nano: ~15 ms
  - YOLO26s / YOLO11s: ~16 ms
  - DEIM-D-FINE-S: ~23 ms
  - DETR decoders and attention probably scale worse than CNNs on Orin, so treat DETR estimates as optimistic. This is our extrapolation, not a measurement.
- **Best small-person recall per ms (unverified).** Likely YOLO26s (STAL small-target assignment, NMS-free so no 2.7 ms CPU decode) or DEIM-D-FINE-S (Apache). RF-DETR-Nano's 48.4 AP is at a 384 input. Our 640×480 frames would be downscaled about 0.6×, which may hurt the 35–120 px persons we care about unless it runs at 640 (accuracy at non-native resolution is unverified).
- **TensorRT version risks.** DEIMv2 and RF-DETR use DINOv2/v3 ViT backbones, and DEIMv2 explicitly warns about FP16 errors on TensorRT < 10.6. Our TensorRT 10.3 makes the ViT-backbone detectors a risk. Validate FP16 output against FP32 before trusting them.
- **Licences.** If licence matters, D-FINE/DEIM (Apache), RF-DETR N–L (Apache) and RT-DETR(v2) are the clean options. Staying on Ultralytics keeps AGPL obligations, which we already have with YOLOv8n.
- **Drop-in path.** A switch from YOLOv8n to YOLO26n/s is the least-effort upgrade (same export toolchain and output conventions). The NMS-free head also removes the CPU decode/NMS cost, which is 2.7 ms on our 1.5 GHz CPU.

### Gaps
- No Jetson-measured latency was found for D-FINE, DEIM, DEIMv2, RF-DETR, RT-DETRv4, YOLOv12 or YOLO11 at the same settings. The Ultralytics Jetson page now shows only YOLO26n.
- The Ultralytics Jetson table does not state the dataset (looks like coco128) or the power mode.
- Not verified in this session: YOLOv9 (WongKinYiu, believed GPL-3.0), YOLOX (believed Apache-2.0), LW-DETR (believed Apache-2.0), RT-DETRv4, PP-YOLOE+, NanoDet, GOLD-YOLO and the THU-MIG YOLOv10 repo (believed AGPL-3.0). Their COCO and Jetson numbers were not fetched; check the repos.
- No published person-only small-object AP (APs) for these models was found. COCO APs columns were not reported in the README pages fetched.
- The sunsmarterjie/yolov12 repo fetch timed out, so YOLOv12-turbo numbers are not verified.

## Q2. Small/aerial person detection: datasets, resolution, tiling, ROI crops, fine-tuning

### Takeaway
Fine-tuning on aerial person data roughly doubles person AP from a drone view, but it destroys COCO-view accuracy unless COCO persons are mixed back in. A 1280-px DETR person detector runs in 13 ms (FP32) on an AGX Orin. Full-frame SAHI tiling costs roughly (number of tiles) × (single-pass latency). For a single followed target, a track-guided crop at higher effective resolution is the cheap alternative. It has no Orin numbers, so it would be our own experiment.

### Cited Findings
- **FlyPose person-detector study (WACV 2026, RT-DETRv2-S at 1280 px).**
  - COCO/O365-pretrained baseline: VisDrone person AP 10.44, Manipal-UAV 20.20, HIT-UAV (IR) 3.16.
  - VisDrone fine-tune: VisDrone 21.08 AP, but **COCO-Person val collapsed 60.75 → 21.28**.
  - Multi-dataset training (≈66.8 k extra images from SeaDronesSee, Heridal, VTSAR, DroneRGBT, VTUAV-det, HIT-UAV, TinyPerson): weighted avg AP 28.21.
  - Adding COCO-Person back restored COCO to 61.39 while keeping aerial gains. Final weighted avg AP went 14.33 → 27.96.
  - On VisDrone2019-DET at 1280 px, a ResNet-18 backbone got 28.6 mAP, with AP small/medium/large of 18.4/40.0/53.6.
  - The **13 ms detector latency on AGX Orin** is TensorRT FP32 — [FlyPose](https://arxiv.org/html/2601.05747v2)
- Over 50% of VisDrone instances are smaller than 16×16 px, which is the motivation for P2 (stride-4) heads — [LAF-YOLOv10, arXiv 2602.13378](https://www.arxiv.org/pdf/2602.13378)
- A YOLOv9 with an added P2 head trained on VisDrone2019-DET reached small-object AP 0.141 vs 0.047 for stock YOLOv9-t at 640. It is a research preview, and the author says it is "not state of the art" — [LibreYOLO9P2s-visdrone](https://huggingface.co/LibreYOLO/LibreYOLO9P2s-visdrone)
- A P2 layer added to YOLO11s (PC-YOLO11s) improves VisDrone small-target accuracy. Per-class pedestrian AP was not retrieved — [MDPI Sensors 25(2):348](https://mdpi.com/1424-8220/25/2/348)
- YOLO26 ships a P2 YAML with no weights, and STAL targets small objects — [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/)
- Altitude-aware dynamic tiling (YOLOv5 + SAHI, SeaDronesSee): +38% small-object mAP over the baseline and more than 2× faster than static tiling — [arXiv 2511.19728](https://arxiv.org/abs/2511.19728)
- ROI-gated SAHI models full-SAHI latency as tiles × per-tile time, and skips tiles without ROI content to cut cost in sparse scenes — [arXiv 2608.23923](https://arxiv.org/pdf/2608.23923)
- A practitioner summary (non-peer-reviewed, hardware unknown) claims SAHI gave +67–77% small-object accuracy on VisDrone/DOTA/UAVDT at 27× the inference cost — [LinkedIn summary via search](https://ie.linkedin.com/in/tirthraj-dharane); low-quality source.
- A comparison study reports YOLOv11-X at 15.9 AP fine-tuned on VisDrone vs 24.2 "out of the box" (all classes). These numbers look inverted or protocol-dependent — [arXiv 2608.17917](https://arxiv.org/pdf/2608.17917); treat with caution.

### Inferences
- **Small-person recall on RefCOCO.** Our 35% recall at 60–120 px is low for persons that are not "tiny" at a native 640 input. RefCOCO small persons are often background or crowded. Even so, the shrink test (31% at ~35 px) is the relevant drone-altitude proxy.
- **Track-guided crop.** Crop a square of about 3–4× the predicted target box around the Kalman-predicted position, resize it to the detector input (e.g. 320 or 640), and map boxes back. Cost:
  - At 320 input, the extra pass is about ¼ of the FLOPs of a 640 pass.
  - It upsamples a 35 px person by about 2–4×, into the 120–240 px band where we measured 78% recall.
  - It runs only when the target is small or was missed. That is far cheaper than full-frame SAHI: 640×480 at 1280-equivalent would need about 4–6 tiles, or 4–6× latency.
- **Higher full-frame input (960/1280).** This is the simplest global fix. The cost scales roughly with pixel count, about 2.25× for 960 and 4× for 1280. FlyPose shows a DETR-S at 1280 fits in 13 ms on an AGX Orin (FP32, idle GPU), but on our loaded 32 GB box that is likely 30–50 ms (extrapolated).
- **Fine-tuning recipe.** Fine-tuning on VisDrone/TinyPerson/SeaDronesSee person classes must mix in COCO-person, or near-field following (our main case, a person at 3–15 m) will regress badly, per FlyPose.
- **Camera resolution.** Our camera is 640×480. Most aerial gains in the literature come from 1080p–4K sources with tiling. With VGA input there is limited extra pixel information to recover, so crop/zoom mainly helps the network's receptive-field match, not information content.

### Gaps
- No published SAHI or ROI-crop latency on Jetson Orin for person detection was found.
- No per-class "pedestrian" AP for YOLO11/YOLO26/D-FINE on VisDrone or TinyPerson was retrieved.
- No study of track-guided crops on Orin was found; it needs our own experiment.

## Q3. Partial/occluded people: visible vs full boxes, head detectors, amodal boxes, pose-based leg visibility

### Takeaway
No off-the-shelf real-time model outputs both visible and amodal person boxes. The practical fix for range overestimation is a top-down pose model on the selected target crop: RTMPose-t/s costs 1.6–1.9 ms TRT FP16 on an AGX Orin and ships as pre-exported ONNX that needs no PyTorch. The ranging code then accepts the box bottom as the feet only when ankle/knee keypoints are confidently visible and lie near the box bottom. Otherwise it falls back to head/shoulder geometry or LiDAR. A CrowdHuman head detector can raise recall on head-and-shoulders views (currently 55%), but the available weights are community-only.

### Cited Findings
**Pose models with Jetson numbers**
- **RTMPose on Jetson** (TRT FP16, model-only latency; body, 17 keypoints):

  | Model | Input | AGX Orin | Orin NX | GTX 1660Ti |
  |---|---|---|---|---|
  | RTMPose-t | 256×192 | 1.63 ms | 1.97 ms | 1.06 ms |
  | RTMPose-s | 256×192 | 1.85 ms | 2.18 ms | — |
  | RTMPose-m | 256×192 | 2.72 ms | 3.35 ms | — |
  | RTMPose-l | 256×192 | 3.67 ms | — | — |
  | RTMPose-m | 384×288 | 3.45 ms | — | — |
  | RTMPose-l | 384×288 | 4.93 ms | — | — |

  Wholebody (133 keypoints) RTMPose-m 256×192 is 2.79 ms on AGX Orin — [MMPose RTMPose benchmark](https://github.com/open-mmlab/mmpose/blob/main/projects/rtmpose/benchmark/README.md)
- **rtmlib** (Apache-2.0) runs RTMPose, RTMO, RTMW, DWPose, ViTPose++ and YOLOX/RTMDet/RF-DETR detectors with only numpy, opencv and onnxruntime (no PyTorch or mmcv).
  - Pre-exported ONNX, e.g. RTMPose-m body7: `https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip`; RTMO-m: `.../projects/rtmo/onnx_sdk/rtmo-m_16xb16-600e_body7-640x640-39e78cc4_20231211.zip`.
  - Mirrored at huggingface.co/Tau-J/RTMPose.
  - Caveat: weights trained on non-commercial datasets carry dataset licence terms — [rtmlib](https://github.com/Tau-J/rtmlib)
- **RTMO** (one-stage, 640×640) reports 8.9/12.4/19.1 ms for s/m/l (hardware unstated in the snippet) and RTMO-l 141 FPS on a V100. It is faster than RTMPose only with more than 4 persons in the image. No Orin numbers were found — [MMPose RTMO project (mirror)](https://cdn05042023.gitlink.org.cn/OpenMMLab/mmpose/src/branch/main/projects/rtmo)
- **ViTPose on AGX Orin** (TensorRT FP32, 256×192, single person), from FlyPose:
  - ViTPose-S 6.54 ms, B 11.62 ms, L 22.35 ms.
  - Fine-tuned UAV-Human mAP: S 65.76, B 67.50, L 70.31, H 73.18.
  - Full detector + pose ≈ 19.5–20 ms on AGX Orin.
  - FlyPose used a keypoint confidence threshold of 0.4 and notes that "low-resolution keypoints often fall below it" — [FlyPose](https://arxiv.org/html/2601.05747v2)
- **YOLO26-pose** (COCO-pose mAP50-95 e2e, T4 TRT): n 57.2 / 1.8 ms (2.9 M); s 63.0 / 2.7 ms; m 68.8 / 5.0 ms. Each keypoint carries a confidence; COCO indices are knees 13/14 and ankles 15/16 — [Ultralytics pose task](https://docs.ultralytics.com/tasks/pose/)
- The YOLO26 paper claims up to +7.2 pose AP over YOLO11 (via RLE) — [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/)
- The RF-DETR keypoint preview gets 71.8 COCO-kp AP at 9.7 ms T4 (Apache-2.0) — [RF-DETR](https://github.com/roboflow/rf-detr)

**Occlusion-aware detectors and head detectors**
- CrowdHuman annotates head, visible-body and full-body boxes for every person (15 k train / 4.37 k val, about 470 k instances) — canonical paper [Shao et al., arXiv 1805.00123](https://arxiv.org/abs/1805.00123) (not re-fetched; dataset description also quoted in search results)
- V2F-Net decomposes occluded pedestrian detection into a visible-region detector plus a full-body estimator from the visible box. It reports CrowdHuman full-body AP 91.03 (marked unverified; two-stage, no real-time figures) — [V2F-Net](https://stat.paperswithcode.com/paper/v2f-net-explicit-decomposition-of-occluded)
- YOLOv8s fine-tuned on BFJDet (CrowdHuman with body + face labels) reaches 73.5% full-body AP — [ETASR 2025](https://etasr.com/index.php/ETASR/article/view/15307)
- Community CrowdHuman weights:
  - YOLOv8 head detector (Google Drive weights) — [Owen718/Head-Detection-Yolov8](https://github.com/Owen718/Head-Detection-Yolov8)
  - YOLOv8n CrowdHuman person weights — [jahongir7174/YOLOv8-human](https://github.com/jahongir7174/YOLOv8-human)
  - Darknet person + head, 2 classes — [People-R-People](https://ccoderun.ca/programming/2025-01-20_People-R-People/)
  - Licences and training details are unverified.

### Inferences
- **Feet-cue gate (recommended).** Run RTMPose-s (or -t) on the selected target crop only. On an idle AGX Orin that is ~2 ms. With our observed load inflation (14.5/7.9 ≈ 1.8×), expect ~3–4 ms. Accept the box bottom as feet only if:
  - (a) at least one ankle has confidence ≥0.4–0.5 and lies within ~5–10% of box height of the bottom edge, and
  - (b) knee → ankle → bottom ordering is plausible.

  Otherwise mark the range as "feet occluded" and use one of:
  - head-top + assumed stature (≈1.7 m) from the vertical extent from shoulders to head;
  - hip keypoints with a ~0.53× stature prior;
  - the LiDAR return inside the box (MID-360).

  This directly targets the 24–52% overestimation case. It is a design proposal; we found no paper evaluating it.
- **Alternative: combined detector + pose.** YOLO26n-pose in one pass is feasible (≈ YOLO26n cost) and gives keypoints for every person. This helps the "head-and-shoulders" and "waist-up" cases, since keypoint confidences say what is visible. It stays under AGPL.
- **Amodal boxes.** Training a visible + full two-head model on CrowdHuman is a research project. The pose gate gets most of the ranging benefit for a fraction of the effort.
- **Head detector.** A CrowdHuman head detector could raise head-and-shoulders recall from 55%, but a second model costs another ~5–10 ms on our loaded GPU. Prefer pose (shoulder/head keypoints) or fine-tuning the main detector on CrowdHuman visible boxes.
- **Upper-body crops.** For pose on upper-body-only crops, top-down models assume the box covers the person. Expand the crop downward by about 30–50% when the box hits the image bottom or ends abruptly, so the model can report low-confidence (absent) ankles instead of hallucinating them at the box edge. This hallucination tendency is a known top-down behaviour that we did not source; verify it in an experiment.

### Gaps
- No published RTMO, YOLO11-pose, YOLO26-pose, DWPose or RTMW latencies on Jetson Orin were found.
- No paper was found that evaluates keypoint visibility confidence as an occlusion detector for monocular ranging.
- The YOLO11-pose COCO table was not available on the fetched Ultralytics page.
- No real-time model with joint visible + full-body outputs and released weights was found.

## Q4. Single-object / long-term trackers on the selected target

### Takeaway
UAV-specialised ViT trackers are the only family that is realistically real-time on Jetson:
- **ORTrack** (CVPR 2025, occlusion-robust): UAV123 P/S 84.3/66.4, 226 FPS GPU, 38 FPS on AGX Xavier.
- **Aba-ViTrack / AVTrack**: UAV123 86.4/66.4 and 84.8/66.8.
- **HiT** (MIT licence): 61–75 FPS on "Jetson AGX", ONNX path included; HiT-Tiny ONNX 145 FPS.

SAM2-family trackers (SAMURAI LaSOT AUC 74.2, much better on long-term LaSOT-ext and under full occlusion) run at only about 1–4 FPS on Orin, so they are out of budget. Short-term trackers do not re-acquire after full occlusion by design, so they should only bridge short detector dropouts. The detector + re-ID loop stays responsible for recovery.

### Cited Findings
**UAV benchmarks** (precision/success; GPU/CPU FPS from the ORTrack paper's Table 1)

| Tracker | DTB70 | UAV123 | GPU FPS | CPU FPS |
|---|---|---|---|---|
| ORTrack-DeiT | 86.2/66.4 | 84.3/66.4 | 226.4 | 55.4 |
| ORTrack-D-DeiT (distilled) | 83.7/65.1 | 84.0/66.1 | 292.3 | 64.7 |
| Aba-ViTrack (ICCV'23) | 85.9/66.4 | 86.4/66.4 | 181.5 | 50.3 |
| AVTrack-DeiT (ICML'24) | 84.3/65.0 | 84.8/66.8 | 260.3 | 59.8 |
| SMAT (WACV'24) | 81.8/64.6 avg | 81.8/64.6 | 126.8 | — |

- ORTrack-DeiT has 7.9 M params and 2.4 GMac; the code is at github.com/wuyou3474/ORTrack, licence unstated — [ORTrack arXiv 2504.09228](https://arxiv.org/html/2504.09228v1)
- ORTrack-DeiT runs at 38.1 FPS on Jetson AGX Xavier (supplement, via search snippet) — [ORTrack CVPR'25 supplemental](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Wu_Learning_Occlusion-Robust_Vision_CVPR_2025_supplemental.pdf); BDTrack-DeiT (motion-blur robust) runs at 44.9 FPS on AGX Xavier — [BDTrack arXiv 2407.05383](https://arxiv.org/pdf/2407.05383)

**HiT / DyHiT** (MIT licence; ONNX export scripts in the repo)
- LaSOT AUC 64.6 (Base), 62.4 (DyHiT), 54.7 (Tiny).
- PyTorch on "Jetson AGX": 61 / 111 / 77 FPS. ONNX on Jetson AGX: Base 75, Small 119, Tiny 145 FPS. Jetson NX PyTorch: Base 32 FPS.
- The repo does not say whether "Jetson AGX" means Xavier or Orin, or the precision — [HiT repo](https://github.com/kangben258/HiT)

**General-purpose trackers** (desktop GPU)
- MixFormerV2-B: LaSOT AUC 70.6 at 165 FPS GPU. MixFormerV2-S: 60.6 at 45 FPS CPU. OSTrack-256: 69.1 at 105 FPS — [MixFormerV2, NeurIPS 2023](https://proceedings.nips.cc/paper_files/paper/2023/file/b7870bd43b2d133a1ed95582ae5d82a4-Paper-Conference.pdf)
- LaSOT AUC: ODTrack-B384 73.2, ODTrack-L384 74.0; LoRAT-B224 71.7, LoRAT-L224 74.2 (LoRAT-L378 75.1); ARTrackV2-L384 73.6 at 49 FPS — [SUTrack comparison, arXiv 2412.19138](https://arxiv.org/pdf/2412.19138); [ARTrackV2](https://arxiv.org/pdf/2312.17133)

**SAMURAI** (Apache-2.0, zero-shot on SAM 2.1 weights, Kalman motion-aware memory)

| Model | LaSOT AUC | LaSOT-ext AUC | GOT-10k AO |
|---|---|---|---|
| SAMURAI-T | 69.28 (SAM2.1-T: 66.70) | 55.1 | 79.0 |
| SAMURAI-L | 74.23 | 61.0 | 81.7 |
| ODTrack-L384 (reference) | 74.0 | 53.9 | 78.2 |
| LoRAT-L224 (reference) | 74.2 | 52.8 | — |

- Full-occlusion attribute (FOC) on LaSOT, SAMURAI-B vs SAM2.1-B: 57.6 → 63.0 AUC.
- Runtime is reported only as "consistent with baseline" on an RTX 4090; no FPS is given — [SAMURAI arXiv 2411.11922](https://arxiv.org/html/2411.11922); [repo](https://github.com/yangchris11/samurai)

**SAM 2 / EdgeTAM speed**
- SAM 2 on AGX Orin 64 GB: about 2 FPS (forum report) — [NVIDIA forum](https://forums.developer.nvidia.com/t/sam2-segmentation-on-jetson-agx-orin/325069)
- SAM 2 on Orin NX 16 GB: 0.98 → 4.25 "qps" with optimised FP16 C++ — [sam2_cpp listing](https://awesome.ecosyste.ms/projects/github.com%2Fzz990099%2Fsam2_cpp)
- EdgeTAM (CVPR 2025, Apache-2.0):
  - 16 FPS on iPhone 15 Pro Max, 150.9 FPS on A100 (torch.compile), 22× faster than SAM 2.
  - J&F: DAVIS17 87.7, SA-V test 71.7, MOSE 70.0.
  - CoreML export only, no ONNX mentioned; no Jetson number found — [EdgeTAM repo](https://github.com/facebookresearch/EdgeTAM)

**MATA (Mar 2026, arXiv 2603.03904)**
- A transformer tracker plus EKF, sparse-optical-flow ego-motion compensation and a trajectory model.
- Evaluated on UAV123 with synthetic occlusions and a new "Normalized Time to Failure" metric, implemented in ROS 2 on an AGX Orin.
- A search snippet says the latency-matched setting runs at 10 Hz, "matching the runtime observed on NVIDIA Jetson Orin" for its trackers (OSTrack/MixFormerV2 class) — [MATA abstract](https://arxiv.org/abs/2603.03904); [PDF](https://arxiv.org/pdf/2603.03904)

### Inferences
- **Which tracker, if any.** A ViT-tiny UAV tracker (ORTrack-DeiT, AVTrack, Aba-ViTrack, HiT-Tiny/Small) running on a 128–256 px search crop around the selected target is the only class that fits beside the detector. Expect about 3–10 ms per frame on our loaded AGX Orin, extrapolated from 38 FPS on Xavier, which has about half of Orin's GPU throughput. HiT has the cleanest deployment story: MIT licence, existing ONNX export, and Jetson numbers.
- **Value in our stack.** At 15 Hz camera rate, the tracker's main value is (a) bridging detector misses on small or partially occluded targets, and (b) tighter target boxes for the crop and pose stages.
- **Full occlusion.** Short-term trackers (OSTrack, MixFormerV2, HiT, ORTrack, AVTrack) search a local window and keep producing a box, so they drift onto occluders during full occlusion. Gate them with their confidence head and the detector-IoU agreement, and hand recovery to detector + re-ID. ORTrack's masking training improves partial-occlusion robustness, but none of these claim re-detection after full occlusion.
- **SAM2-family trackers.** SAMURAI, DAM4SAM and SAM2.1-tiny have the best occlusion and long-term behaviour, but at 1–4 FPS on Orin plus a PyTorch requirement they are not viable now. EdgeTAM is the only candidate that might reach about 10 FPS, but it would need ONNX/TensorRT porting with no published Jetson evidence.

### Gaps
- No Jetson AGX Orin TensorRT FPS was found for OSTrack, MixFormerV2, ORTrack, AVTrack, Aba-ViTrack, LightFC, SMAT, LoRAT, ODTrack or ARTrackV2. The HiT "Jetson AGX" model is unspecified.
- No UAV123/DTB70 results were found for SAM2-based trackers.
- DAM4SAM, EfficientTAM, SeqTrack and LightFC were not researched in depth.
- The MATA full text (tracker list, Orin fps) was not read.

## Q5. TensorRT optimisation on Orin: INT8, DLA, CUDA graphs, preprocessing, NMS, GPU contention with an LLM

### Takeaway
INT8 PTQ with a good calibrator is nearly lossless for YOLO. TensorRT's built-in entropy calibrator lost 5.5 AP on YOLOv7, while histogram/MSE PTQ or QAT lost about 0.1 AP. The speed gain is small for nano models (YOLO26n FP16 2.62 → INT8 2.30 ms on AGX Orin) but about 1.5× for larger models. The DLA is the only hardware path that is not shared with vLLM: a YOLOv5 at 672 runs at 410 FPS (≈2.4 ms) INT8 on one DLA core (JetPack 6.0). But any GPU-fallback layer brings contention back, and DLA is generally a throughput rather than latency play. NMS-free heads plus CUDA graphs and GPU preprocessing attack our 4.1 ms of CPU-side pre/post on a 1.5 GHz CPU.

### Cited Findings
**INT8 accuracy**
- **YOLOv7 at 640 on "Jetson Orin-X"** (trtexec with CUDA graph):

  | Engine | COCO mAP | Batch-1 FPS |
  |---|---|---|
  | TRT FP16 | 0.5124 | 140 |
  | TRT PTQ-INT8, built-in EntropyCalibratorV2 | **0.4573** | 207 |
  | TRT QAT-INT8 | 0.5113 | 207 |
  | PyTorch PTQ-INT8, histogram MSE | 0.5100 | — |

  Automatically inserted Q/DQ nodes "can not get the same performance as PTQ" because of unfused Q/DQ, which is fixed with rule-based placement. "If PTQ results are good enough, QAT can be skipped" — [NVIDIA yolo_deepstream yolov7_qat](https://github.com/NVIDIA-AI-IOT/yolo_deepstream/tree/main/yolov7_qat)
- Ultralytics INT8 on Jetson (YOLO26n): mAP drop of about 0.013 on AGX Orin and about 0.03 on Orin NX/Nano vs FP32. It recommends calibrating on the target device — [Ultralytics Jetson guide](https://docs.ultralytics.com/guides/nvidia-jetson/)
- A 2025 robustness study of YOLO nano–x in TensorRT found static INT8 engines lose about 3–7% mAP50-95 on clean data (PTQ only) — [arXiv 2508.19600](https://arxiv.org/html/2508.19600v2)

**DLA**
- **YOLOv5 on AGX Orin DLA** (cuDLA, JetPack 6.0, DLA 3.14.0, 672×672):
  - All-INT8: 35.9 mAP, 410 FPS on one DLA core at 1.33 GHz. With the last three convs in FP16: 37.1 mAP at 255 FPS (FP32 baseline 37.4).
  - The DLA 3.14 compiler cut INT8 latency from 13 ms to 2.4 ms.
  - Hybrid mode (CUDA-stream synchronised) and standalone mode are both demonstrated; no two-core results are given — [NVIDIA cuDLA YOLOv5 blog](https://developer.nvidia.com/blog/deploying-yolov5-on-nvidia-jetson-orin-with-cudla-quantization-aware-training-to-inference/)
- DLA contributes 38% of Orin's total INT8 compute at MAXN and 74% at 15 W — [NVIDIA DLA-SW](https://github.com/NVIDIA/Deep-Learning-Accelerator-SW)
- In a DeepStream test on AGX Orin (JetPack 5.1.2), DLA + GPU fallback gave 44 FPS / ~215 ms vs GPU-only 105 FPS / ~125 ms — [NVIDIA forum](https://forums.developer.nvidia.com/t/dla-performance/302939)
- NVIDIA staff say DLA usually increases throughput, not latency; check for fallback layers, since GPU↔DLA transfers hurt — [forum](https://forums.developer.nvidia.com/t/keys-to-optimization-a-network-on-agx-orin-dla-for-latency/268507)
- Fallback layers create GPU contention — [forum](https://forums.developer.nvidia.com/t/unexpected-performance-for-int8-resnet50-on-jetson-agx-orin-maxn/360229)
- Ultralytics supports DLA export (`device="dla:0", quantize=16`, FP16/INT8 only) and also warns that unsupported layers fall back to the GPU — [Ultralytics Jetson guide](https://docs.ultralytics.com/guides/nvidia-jetson/)

**GPU sharing and concurrency**
- CUDA priority streams cannot preempt thread blocks that are already running. MPS gives proportional resource shares but no priority, and inference suffers more under MPS. This was measured on an RTX 3090, not Jetson — [arXiv 2110.00459](https://arxiv.org/pdf/2110.00459)
- On Orin, contention grows with concurrent processes [arXiv 2508.08430](https://arxiv.org/pdf/2508.08430). Combining DLA and GPU hits diminishing returns from CUDA-core contention [arXiv 2503.09546](https://arxiv.org/html/2503.09546v1). Two TRT engines on separate streams showed heavy pthread_mutex_lock time on AGX Orin [forum](https://forums.developer.nvidia.com/t/model-inference-on-multiple-cuda-streams-with-tensorrt-api/266371)

**Pipelines and tooling**
- Isaac ROS RT-DETR graph: 13 ms latency at 720p on AGX Orin (release-5.0) — [Isaac ROS performance](https://nvidia-isaac-ros.github.io/performance/index.html)
- trtutils (MIT) provides CUDA preprocessing, CUDA graphs and pagelocked/unified memory out of the box — [trtutils](https://github.com/justincdavis/trtutils)
- FlyPose's jetson-utils padding/rescale preprocessing costs about 0.5 ms on AGX Orin — [FlyPose](https://arxiv.org/html/2601.05747v2)

### Inferences
Ordered by benefit vs effort for our 14.5 ms p50 / 21.7 ms p95:
1. **Cut CPU-side work** (1.4 ms pre + 2.7 ms decode = 4.1 ms, about 28% of p50, and likely a large share of the p95 tail because the CPU is capped at 1.5 GHz):
   - Use an NMS-free head (YOLO26/YOLOv10 `nms=False`, or DETRs that need no NMS), or EfficientNMS_TRT inside the engine.
   - Do letterbox, normalise and HWC→CHW on the GPU with one small CUDA kernel, VPI, NPP, or trtutils' CUDA preprocessor.
   - Use pinned (or on Orin, unified/zero-copy) input buffers.

   Expected gain is about 2–4 ms p50, more at p95. Effort is low to medium.
2. **CUDA graphs** (`trtexec --useCudaGraph`, or capture `enqueueV3` in a graph) remove per-layer launch overhead, which is significant on a 1.5 GHz CPU and when the GPU time-slices with vLLM. Effort is low.
3. **INT8 PTQ** with a percentile/MSE or entropy calibrator on ~500–1000 of our own frames (RefCOCO plus flight logs). Expect ≤1–1.5 AP loss if the calibrator is chosen well. Speed gain for an "n" model is about 10–15%, more for "s". It mainly matters if we move to an "s" model. Check the person recall delta per height bucket, since small objects are most sensitive to quantisation (our assumption, consistent with the 3–7% average drop).
4. **DLA offload of the detector** is the one isolation mechanism against vLLM, because vLLM does not use the DLA. It only pays off if the whole network runs on DLA without GPU fallback (NVIDIA's YOLOv5 case shows this is achievable). The quiet-machine latency may be higher than on the GPU, but p95 under vLLM load could improve.

   This is high effort: per-layer support checks, possible SiLU and Concat/Resize issues for YOLOv8/11/26, and the decode on GPU or CPU. It is worth a time-boxed experiment because the GPU is 60–98% busy.
5. **Coexisting with vLLM.**
   - Give the detector a high-priority CUDA stream. This helps only at block granularity, but is free.
   - Cap vLLM's batch/concurrency while flying.
   - Pin our process to separate CPU cores.
   - MPS on Tegra is not documented in the sources found, so do not count on it.
6. **DeepStream / Isaac ROS.** Rewriting the stack is not justified: our bottleneck is GPU sharing and CPU pre/post, which the steps above address directly. The Isaac ROS performance page (release-5.0) also centres on Thor/JetPack 7, and its compatibility with JetPack 6.2 was not verified.

### Gaps
- No published YOLOv8/YOLO11/YOLO26 DLA layer-fallback list or DLA latency on JetPack 6.2 was found.
- No official NVIDIA statement on MPS or time-slicing on Orin was found.
- No Jetson measurements of VPI or CV-CUDA preprocessing speedups were fetched.
- No Isaac ROS YOLOv8 performance row was found.
- No study of TensorRT inference latency co-located with an LLM server on Orin was found.

## Q6. Concrete experiments on this Jetson, ranked by benefit vs effort, plus pre-exported ONNX sources

### Takeaway
Run four experiments, in this order:
1. Pose-gated feet cue with rtmlib ONNX (no PyTorch, about one day).
2. CPU-free pre/post plus CUDA graph on the current YOLOv8n, then an NMS-free YOLO26n/s swap.
3. A detector bake-off on RefCOCO person-height buckets with an INT8 sweep.
4. A track-guided high-resolution ROI crop for small or partially visible targets.

A time-boxed DLA trial is the stretch item for decoupling from vLLM.

### Cited Findings
**Pre-exported ONNX (no PyTorch needed)**
- RTMPose, RTMO, RTMW, DWPose and YOLOX ONNX at download.openmmlab.com, mirrored on huggingface.co/Tau-J/RTMPose — [rtmlib](https://github.com/Tau-J/rtmlib)
- ViTPose++ ONNX at huggingface.co/JunkyByte/easy_ViTPose — [rtmlib](https://github.com/Tau-J/rtmlib)
- YOLOX-s ONNX in the Megvii YOLOX release `0.1.1rc0` — [rtmlib](https://github.com/Tau-J/rtmlib)
- RT-DETR (v1) r18vd/r50vd ONNX (Transformers.js packaging) — [onnx-community/rtdetr_r18vd](https://huggingface.co/onnx-community/rtdetr_r18vd), [rtdetr_r50vd](https://huggingface.co/onnx-community/rtdetr_r50vd)

**Export needed (PyTorch required)**
- D-FINE, DEIM and DEIMv2 need `tools/deployment/export_onnx.py` — [D-FINE](https://github.com/Peterande/D-FINE), [DEIM](https://github.com/ShihuaHuang95/DEIM), [DEIMv2](https://github.com/Intellindust-AI-Lab/DEIMv2)
- RF-DETR needs `rfdetr[onnx]` — [RF-DETR export](https://rfdetr.roboflow.com/1.6.4/learn/export/)
- Ultralytics models need `ultralytics` plus torch — [Ultralytics Jetson guide](https://docs.ultralytics.com/guides/nvidia-jetson/)
- trtutils' `download` CLI wraps exports for many architectures (it still needs the source frameworks) — [trtutils](https://github.com/justincdavis/trtutils)
- HiT ships `tracking/transfer_onnx` — [HiT](https://github.com/kangben258/HiT)

**Reference numbers to compare against**
- RTMPose-s at 256×192 is 1.85 ms TRT FP16 on AGX Orin — [MMPose benchmark](https://github.com/open-mmlab/mmpose/blob/main/projects/rtmpose/benchmark/README.md)
- YOLO26n is 2.62 ms FP16 / 2.30 ms INT8 on AGX Orin 64 GB — [Ultralytics Jetson guide](https://docs.ultralytics.com/guides/nvidia-jetson/)
- RT-DETRv2-S at 1280 is 13 ms FP32 on AGX Orin — [FlyPose](https://arxiv.org/html/2601.05747v2)

### Inferences
**Benefit vs effort ranking** (our synthesis)

| # | Change | Expected benefit | Effort | Licence |
|---|---|---|---|---|
| 1 | RTMPose-t/s on target crop → gate feet cue, fall back to head/hip/LiDAR | Removes most of the 24–52% range overestimation; also flags waist-up/head-shoulder views | Low (rtmlib ONNX, ~2–4 ms) | Apache-2.0 code; check weight dataset terms |
| 2 | GPU preprocessing + NMS-free/in-engine NMS + CUDA graph + pinned memory | −2 to −4 ms p50, larger p95 cut on the 1.5 GHz CPU | Low–Med | n/a |
| 3 | YOLOv8n → YOLO26n (drop-in) or YOLO26s / DEIM-D-FINE-S / RF-DETR-S | +3.6 AP (n→26n) to +11 AP (→ s class) on COCO; likely better small/partial recall | Med (export in scratch venv; validate on RefCOCO buckets) | AGPL (YOLO26) or Apache (DEIM, D-FINE, RF-DETR N–L) |
| 4 | Track-guided ROI crop at 2–4× zoom when target < 120 px or missed | Moves 35–120 px targets toward the 78–92% recall regime at ~¼–1 extra pass, only when needed | Med | n/a |
| 5 | INT8 PTQ (MSE/percentile calibrator, own frames) | ~10–15% faster for n, ~1.5× for s; ≤1–1.5 AP loss if calibrated well | Low–Med | n/a |
| 6 | Fine-tune on aerial person data mixed with COCO-person | ~2× person AP on aerial views (FlyPose 14.3 → 28.0 weighted AP) | High (needs training GPU) | dataset terms |
| 7 | Detector on DLA (INT8, zero GPU fallback) | Isolation from vLLM, so possibly much better p95 | High; uncertain for YOLOv8/11/26 ops | n/a |
| 8 | ViT-tiny UAV SOT (HiT/ORTrack/AVTrack) on target crop | Bridges short detector dropouts; no full-occlusion recovery | Med–High | HiT MIT; ORTrack unstated |
| 9 | SAM2-family tracker (SAMURAI/EdgeTAM) | Best occlusion/long-term behaviour | Very high; 1–4 FPS on Orin | Apache-2.0 |

**E1: Pose-gated ranging** (no PyTorch, about one day)
- **Setup.** `pip install rtmlib` into a scratch venv that uses our onnxruntime-gpu 1.20 with the TensorRT EP. Download RTMPose-t and RTMPose-s body7 256×192 ONNX.
- **Data.**
  - RefCOCO testA persons: crop the box (expanded 1.25×, and 1.5× downward when the box touches the image bottom).
  - Synthetic leg occlusion: paste bench/car/grey occluders over the bottom 30/50/70% of the person box.
- **Metrics.**
  - Ankle and knee confidence distributions, occluded vs unoccluded, with ROC/AUC for the occlusion flag.
  - Range error with gate vs without, using the box bottom vs a head-top + stature prior.
  - Latency p50/p95 under vLLM load.
- **Success criterion.** At least 90% of synthetic leg occlusions flagged at no more than 5% false flags on full-body persons, and the gated range error < 15% where the ungated error was 24–52%.
- **Variant.** Repeat with YOLO26n-pose (needs an export) to compare single-pass vs top-down on 35–120 px persons.

**E2: CPU-free pre/post + CUDA graph** (current YOLOv8n engine)
- **Steps.**
  - `trtexec --loadEngine=... --useCudaGraph --noDataTransfers` vs the current setting, to measure the pure-GPU floor under load.
  - Re-export with an EfficientNMS_TRT plugin, or move to YOLO26n with `nms=False`.
  - Replace the cv2 letterbox with a GPU kernel or trtutils' CUDA preprocessor.
- **Metrics.** End-to-end p50/p95/p99 with and without vLLM load (record `tegrastats` GPU%), and CPU time per frame.
- **Success criterion.** p95 ≤ 15 ms under load.

**E3: Detector bake-off + INT8 sweep** on RefCOCO testA plus the shrink test
- **Candidates.** YOLOv8n (baseline), YOLO26n, YOLO26s, YOLO11s, DEIM-D-FINE-N/S, RF-DETR-Nano/Small (also at 640 if supported), and optionally RT-DETRv2-S.
- **Export.** Use a scratch venv with a CPU-only torch wheel on aarch64 (export does not need CUDA), or export on a desktop and copy the ONNX. Build TRT FP16 and INT8 engines here (calibrate on 500 RefCOCO train-person images). For DINOv2/v3-backbone models, check FP16 vs FP32 output agreement first, given the TensorRT < 10.6 warning.
- **Metrics.**
  - Recall at the fixed operating point we use (conf chosen for about the same false positives per image), per height bucket (35, 60–120, 120–240, > 240 px) and per partial-view class (head-and-shoulders, chest up, and so on).
  - Latency p50/p95 under load.
- **Decision rule.** Adopt the cheapest model that lifts the 60–120 px bucket by ≥10 points and head-and-shoulders recall by ≥10 points, within p95 ≤ 25 ms.

**E4: Track-guided ROI crop**
- **Method.** When the selected target's predicted height is < 120 px, or the target was missed this frame, run a second detector pass on a crop centred on the Kalman-predicted box with side ≈ max(4 × box height, 160 px), resized to 320 or 640. Map detections back and fuse them with the full-frame detections (keep the higher score, or WBF).
- **Evaluation.** RefCOCO shrink test (persons scaled to 35/50/70 px pasted into frames) with simulated prediction noise of ±20% box size.
- **Metrics.** Recall gain vs added ms.
- **Optional.** Compare with full-frame 960 input, and 2×2 SAHI tiling at 640 (≈4× cost) as upper bounds.

**Stretch E5: DLA trial (time-boxed to 1–2 days)**
- **Steps.** `trtexec --onnx=yolo.onnx --useDLACore=0 --int8 --allowGPUFallback --verbose`. Count GPU-fallback layers. If the count is small (the decode head only), move the decode to CPU/GPU post-processing and rebuild without fallback.
- **Comparison.** Latency p50/p95 on DLA vs GPU, with vLLM idle and busy.
- **Success criterion.** DLA p95 under load < GPU p95 under load.

### Gaps
- Pre-exported ONNX was not confirmed on Hugging Face for D-FINE, DEIM, DEIMv2, RF-DETR, RT-DETRv2/v4, YOLO11 or YOLO26. These likely need a local export; a reference to `onnx-community/rtdetr_v2_r18vd-ONNX` was seen but not verified.
- Whether a CPU-only aarch64 torch wheel exports DETR models cleanly (custom ops, grid_sample opset) was not verified.
- Expected magnitudes in the ranking table are our extrapolations from the cited desktop and Jetson numbers, not measurements on this unit.

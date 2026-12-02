# Robust 3-D person ranging from a drone: monocular RGB (D435i colour) + Livox MID-360, with partial views and occlusion (state of the art 2024–2026)

Context for the reader: "Track Fly" runs on a Jetson AGX Orin 32 GB (JetPack 6.2, TensorRT 10.3, GPU shared with an LLM server). It uses D435i RGB at 640x480 and about 15 Hz, a MID-360 mounted upside down, a hexacopter at about 1.7 m with a level camera, and ROS 2 Humble. Ranging today (monocular.py) fuses feet/ground contact, apparent height (1.70 m prior), head height, box width (0.50 m prior) and LiDAR-in-box points.

Measured weaknesses:
- Feet-cue range is very sensitive to camera pitch (1° error → 11% p90).
- Legs hidden behind an object are read as feet contact (+24% to +52%) and mostly accepted.
- A 1.2 m child is placed 33% too close.
- Feet are out of frame closer than about 4.3 m.

Notes are labelled **[older]** when the work is from before 2024.

---

## Q1. Monocular metric-depth foundation models: accuracy at 2–20 m, scale reliability from a drone, Jetson latency, licences, use as a relative-depth occlusion cue

### Takeaway
Zero-shot metric depth from current foundation models has about 6–18% mean relative error on street-level outdoor benchmarks:
- KITTI: UniDepthV2 about 8.6% AbsRel without intrinsics; Metric3D v2 about 5.3% with GT intrinsics.
- Metric scale breaks down from true aerial altitudes (AbsRel 0.5–1.5 at 80–130 m).
- On people specifically, person-geometry methods are 2–3× more accurate (ALE 0.18 m vs 0.57 m for Depth Anything).

Small (ViT-S) variants run in about 12–25 ms on Orin-class hardware with TensorRT FP16. Licence-clean small options:
- Depth Anything V2-Small (Apache-2.0)
- DA3-Small/Base (Apache-2.0)
- MoGe-2 ViT-S (MIT code; weight licence not stated)

These models are most useful here as a *relative/ordinal* cue (is the box bottom nearer than the torso?), not as a replacement metric range.

### Cited Findings
**Depth Anything 3 (Nov 2025)**
- arXiv 2511.10647. DA3-Metric is compared against DepthPro, Metric3D v2 and UniDepth v1/v2 on five benchmarks. It is best on SUN-RGBD (AbsRel 0.105) and second on DIODE — [DA3 paper](https://arxiv.org/pdf/2511.10647)
- DA3 model zoo and licences — [DA3 README](https://cdn.jsdelivr.net/gh/bytedance-seed/depth-anything-3@main/README.md):

| Checkpoint | Params | What it does | Licence |
|---|---|---|---|
| DA3-SMALL | 0.08B | relative depth + pose | Apache-2.0 |
| DA3-BASE | 0.12B | relative depth + pose | Apache-2.0 |
| DA3METRIC-LARGE | 0.35B | metric depth + sky segmentation | Apache-2.0 |
| DA3MONO-LARGE | 0.35B | relative depth | Apache-2.0 |
| DA3-LARGE-1.1 | 0.35B | relative depth + pose | CC BY-NC 4.0 |
| DA3-GIANT | 1.15B | relative depth + pose | CC BY-NC 4.0 |
| DA3NESTED-GIANT-LARGE | 1.40B | metric (output already in metres) | CC BY-NC 4.0 |

  - DA3METRIC needs a focal-length conversion: `metric_depth = focal * net_output / 300` (focal in pixels, the mean of fx and fy).
  - "-1.1" checkpoints were retrained after a training-bug fix and are preferred.

**Depth Anything V2**
- Small is 24.8M params, Apache-2.0. Base (97.5M), Large (335.3M) and Giant (1.3B) are CC-BY-NC-4.0 — [Depth-Anything-V2 README](https://github.com/DepthAnything/Depth-Anything-V2)
- Community TensorRT ports exist: spacewalk01/depth-anything-tensorrt and zhujiajian98/Depth-Anythingv2-TensorRT-python — [Depth-Anything-V2 README](https://github.com/DepthAnything/Depth-Anything-V2)
- Metric checkpoints come in S/B/L, fine-tuned on synthetic Hypersim (indoor, max_depth 20 m) or Virtual KITTI 2 (outdoor, max_depth 80 m). The page gives no benchmark numbers and no separate licence for the metric checkpoints — [DA-V2 metric_depth](https://github.com/DepthAnything/Depth-Anything-V2/tree/main/metric_depth)

**MoGe-2 (Jul 2025)**
- Checkpoints: ViT-L 326M; ViT-L+normal 331M; ViT-B+normal 104M; **ViT-S+normal 35M**. All have metric scale. Code is MIT; the weight licence is not stated; ONNX export is documented — [MoGe repo](https://github.com/microsoft/MoGe)
- Single-frame latency on an NVIDIA A100 (FP16) — [MoGe-2 paper, Table B.3](https://arxiv.org/html/2507.02546):

| Model | A100 FP16 latency |
|---|---|
| Depth Anything V2 | 24 ms |
| MoGe-2 (1200 tokens) | 29 ms |
| UniDepth V2 | 33 ms |
| Metric3D V2 | 87 ms |
| Depth Pro | 139 ms |

- Zero-shot metric accuracy, mean of 7 datasets, depth Rel / δ1 — [MoGe-2 paper, Table 2](https://arxiv.org/html/2507.02546):

| Model | Rel / δ1 |
|---|---|
| MoGe-2 | 15.7 / 76.8 |
| UniDepth V2 | 21.3 / 75.3 |
| Depth Pro | 27.6 / 54.4 |
| Depth Anything V2 | 29.9 / 56.6 |

- KITTI per-dataset results — [MoGe-2 paper](https://arxiv.org/html/2507.02546):

| KITTI setting | Model | Rel / δ1 |
|---|---|---|
| Metric depth, no GT intrinsics | UniDepth V2 | 8.58 / 95.4 |
| | Depth Anything V2 | 10.6 / 88.6 |
| | MoGe-2 | 18.1 / 62.9 |
| | Depth Pro | 23.5 / 38.3 |
| Metric depth, with GT intrinsics | Metric3D V2 | 5.25 / 98.0 |
| | UniDepth V2 | 5.98 / 97.7 |
| | MoGe-2 | 8.64 / 93.7 |

- ETH3D point map (Relp / δ1p): MoGe-2 7.19 / 97.7; UniDepth V2 9.46 / 95.0; Depth Pro 21.2 / 64.9 — [MoGe-2 paper](https://arxiv.org/html/2507.02546)

**UniDepthV2, Metric3D v2, Depth Pro**
- UniDepthV2 has ViT-S/B/L checkpoints and ONNX support. It is **CC BY-NC 4.0 (non-commercial)** — [UniDepth repo](https://github.com/lpiccinelli-eth/UniDepth). It predicts metric 3-D points without camera parameters and was evaluated zero-shot on ten unseen datasets — [UniDepthV2 arXiv 2502.20110](https://arxiv.org/html/2502.20110v2)
- Metric3D v2 has S/L/giant2 sizes and pre-exported ONNX checkpoints. Code is BSD-2-Clause; the weight licence is unstated and commercial use requires contacting the authors. It works in a canonical camera space (focal length 1000), so wrong intrinsics distort the output — [Metric3D repo](https://github.com/YvanYin/Metric3D)
- Depth Pro claims "a 2.25-megapixel depth map in 0.3 seconds on a standard GPU" (GPU not named) and estimates focal length — [ml-depth-pro README](https://github.com/apple/ml-depth-pro). Its code is under a permissive Apple licence ("use, reproduce, modify and redistribute"). Commercial use is not addressed, and the licence covers the "Apple Software"; weights are not mentioned — [ml-depth-pro LICENSE](https://raw.githubusercontent.com/apple/ml-depth-pro/main/LICENSE)

**Video depth models**
- Video Depth Anything was released 2025-01-22 — [Depth-Anything-V2 README](https://github.com/DepthAnything/Depth-Anything-V2)
- A metric Video-Depth-Anything-Large checkpoint was released on 2025-04-25, according to a repo mirror's changelog (not verified on the main repo) — [VDA mirror](https://gitee.com/chen-chaos/Video-Depth-Anything_iw3)
- Online Video Depth Anything (oVDA, 3DV 2026) runs at 42 FPS on an A100 and 20 FPS on an NVIDIA Jetson. It is scale/shift-invariant, not metric — [oVDA](https://friedfeid.github.io/oVDA-website)

**Jetson latency (stated hardware only)**
- Jetson AGX Orin 64 GB, JetPack 6.2 (L4T 36.4.4, CUDA 12.6), ViT-S variants exported to **FP16 TensorRT** — [MDE-VIO arXiv 2602.11323](https://arxiv.org/html/2602.11323v2):
  - Depth Anything AC: **12 ms (~83 FPS)**
  - Video Depth Anything: **44 ms (~23 FPS)**
  - The authors found raw metric depth had "scale inconsistencies relative to the IMU". They used affine-invariant depth aligned per frame and variance-gated the priors (weight `exp(-γσ²)`).
- Depth-Anything-Small on "Jetson Orin (8GB)" (precision not stated; JetPack 5.1.3 / TRT 8.5.2 listed) — [IRCVLab Depth-Anything-for-Jetson-Orin](https://github.com/IRCVLab/Depth-Anything-for-Jetson-Orin):

| Input size | Latency |
|---|---|
| 308x308 | 23.5 ms |
| 364x364 | 39.2 ms |
| 406x406 | 47.7 ms |
| 518x518 | 98.0 ms |

  - Base/Large did not fit in memory on that 8 GB device.
- Depth Anything 3 ROS 2 wrapper on Orin NX 16 GB (JetPack 6.2, TRT 10.3): ~23 ms with TensorRT ("43+ FPS") vs 153 ms in PyTorch. Model size, resolution and precision are not stated — [GerdsenAI DA3 ROS2 release](https://discourse.openrobotics.org/t/release-gerdsenais-depth-anything-3-ros2-wrapper-with-real-time-tensorrt-for-jetson/52364)
- A Depth Anything ViT-S backbone reached 44 FPS on AGX Orin 64 GB on KITTI. Whether TensorRT was used is unclear — [UFRGS RITA evaluation](https://seer.ufrgs.br/index.php/rita/article/view/150996)
- DepthART (2026) reports its S/B/L models as 3.2×/6.7×/12.7× faster than the matching Depth Anything V2 variants on Orin NX 8 GB — [DepthART arXiv 2607.17099](https://arxiv.org/pdf/2607.17099)

**Scale from a drone viewpoint**
- UAVScenes (80–130 m cruising altitude) zero-shot results (AbsRel) — [UAVScenes Table 7](https://arxiv.org/html/2507.22412):

| Model | AbsRel |
|---|---|
| Metric3D V2 ViT-L | 0.540 |
| Metric3D V2 ViT-S | 0.830 |
| Depth Anything V2 ViT-L | 1.517 |
| ZoeDepth | 0.89–0.98 |

  - The authors conclude that the models "lack generalization ability and accuracy in the UAV perspective".
  - The table's δ1 column contains an invalid value (>1), so ignore δ1 there.
- AerialMetric (2026) benchmarks metric depth on ~52K real + 16K synthetic UAV image-depth pairs. It reports "significant domain gaps" at aerial viewpoints; numbers were not extracted — [AerialMetric](https://arxiv.org/abs/2606.29716)

**Person-specific comparisons**
- Quadruped person localization, "Turning Head" sequence (ALE) — [Monocular Person Localization under Camera Ego-Motion, arXiv 2503.02916](https://arxiv.org/html/2503.02916v2):

| Method | ALE | Runtime per frame |
|---|---|---|
| Geometric 4-joint method | 0.178 m | 0.025 s |
| Multi-HMR | 0.493 m | 1.24 s |
| Depth Anything | 0.571 m | 0.23 s |
| MonoLoco++ | 0.820 m | – |

- Robot person following **[older, 2023]**: a MiDaS-depth baseline gave ALE 0.22–0.57 m vs 0.08–0.11 m for joint-height ground-plane geometry — [RPF under partial occlusion, arXiv 2302.02121](https://ar5iv.labs.arxiv.org/html/2302.02121)

**Depth as an occlusion cue**
- "Occlusion for Free" (NeurIPS 2026) detects occlusion from the *disagreement* between apparent box height and monocular metric depth:
  - Occlusion leaves box height unchanged but pulls the depth toward the occluder.
  - Only the ordering matters, so no calibration is needed.
  - Training-free, with AUC 0.909 on KITTI heavy occlusion and 0.894–0.925 within fixed distance bands.
  - The depth model used and the latency were not stated on the page — [Occlusion for Free](https://neurips.cc/virtual/2026/162752)

### Inferences
- **Viewpoint:** at 1.7 m altitude with a level camera, our viewpoint resembles a street-level camera, not an aerial one. KITTI's cameras are roughly at car-roof height — [KITTI setup](https://www.cvlibs.net/datasets/kitti/setup.php). So the KITTI/ETH3D/DDAD zero-shot numbers (~6–18% relative error) are the relevant ones, and UAVScenes' collapse applies only if the drone flies much higher with a downward camera.
- **Scene-average error:** a whole-scene AbsRel of 6–18% is already worse than our feet-visible geometric cue (3–5% median). Per-person error is likely worse (thin objects, boundaries). Metric depth models should therefore not replace the geometry or LiDAR cues; they are at best a weak extra cue when feet are out of frame and LiDAR is absent. The quadruped results (0.57 m DA vs 0.18 m geometric) support this.
- **Best use is ordinal:** compare the median relative depth of (a) the bottom ~15% strip of the person box, (b) the torso, and (c) the ground just below the box. If (a) is markedly nearer than (b), the box bottom is an occluder. This needs no metric scale, so Apache-licensed relative models work.
- **Licence-clean picks for that job:**
  - DA-V2-Small (24.8M, Apache-2.0)
  - DA3-Small (80M, Apache-2.0)
  - MoGe-2 ViT-S (35M; MIT code, weight licence unconfirmed; also predicts normals and a point map, which could give a per-frame ground-plane/pitch estimate)
- **Avoid for any product use:** UniDepthV2 (CC BY-NC); DA-V2 Base/Large and the DA3 Large/Giant/Nested checkpoints (CC BY-NC).
- **Jetson budget:**
  - Running a ViT-S model at 308x308 every frame would cost about 12–25 ms of GPU time per frame based on the Orin numbers above. All of those were measured on *dedicated* GPUs; the AGX Orin 32 GB is a smaller SKU and our GPU is shared with an LLM, so expect higher and jittery latency.
  - A practical design is to run the model at 2–5 Hz on a crop around the person (plus margin), or only when the occlusion gate is ambiguous.

### Gaps
- No source found for DA-V2 metric (vkitti) or DA3METRIC accuracy *on people* at 2–20 m, or for TensorRT INT8 accuracy and latency of these models on AGX Orin 32 GB specifically.
- The depth model used by "Occlusion for Free" and its code are not public on the page.
- Licence of the MoGe-2 weights, the Metric3D v2 weights and the Depth Pro weights is not explicitly stated in the fetched pages.
- AerialMetric per-model numbers were not extracted.
- The model size behind the GerdsenAI DA3 Jetson latency is unknown.

---

## Q2. Human-specific metric ranging: keypoint/limb lengths, human mesh recovery with metric depth, pedestrian-distance methods, and adaptive height priors

### Takeaway
The best-documented accurate approaches for a robot camera close to the ground are *geometric person models* (0.08–0.18 m ALE at follow distances), not large mesh-recovery networks (~0.5 m ALE, 1.2 s/frame):
- Known ground plane plus per-person joint heights learned from a full-body frame.
- Or jointly solving camera roll/pitch and person position from 4 collinear joints (neck, hip, knee, ankle).

The unavoidable floor of any height-prior method is human height variance:
- About 3–5% of distance for adults (≈1.3–1.8 m error at 40 m).
- Much worse for children (a 1.2 m child under a 1.7 m prior is a ~30% scale error).
- An online per-person height estimate, learned while LiDAR or the feet cue is trustworthy, removes most of this.

### Cited Findings
**Height-prior error floor (MonoLoco [older, 2019])**
- Defines the "task error" `e = d_gt · |1 − h_mean/h_gt|`.
- Uses European adult statistics: mean 178 cm male, 165 cm female, std ~7 cm.
- Fig. 2 shows the expected error growing linearly with distance: ~1.8 m at 40 m for a "generic adult" (~4.5%) and ~1.25–1.35 m at 40 m for male- or female-only adults (~3.2%).
- Including people down to age 14 adds a further 7.9% (male) and 5.6% (female) height variation.
- Source: [MonoLoco, arXiv 1906.06059](https://arxiv.org/pdf/1906.06059)

**MonoLoco++ [older, 2021]**
- KITTI average localization error 0.69 / 0.71 / 1.37 m (easy/moderate/hard), 0.76 m overall, vs 0.97 m for MonoLoco — [MonoLoco++ / "Perceiving Humans", arXiv 2009.00984](https://arxiv.org/pdf/2009.00984)
- On KITTI, MonoLoco++ (trained on KITTI) still beat a 2025 geometric method (0.940 vs 1.220 m ALE) — [arXiv 2503.02916](https://arxiv.org/html/2503.02916v2)

**Geometric person models under camera ego-motion (2025)**
- An upright person is modelled as 4 collinear points (neck, hip, knee, ankle). Camera roll/pitch and the person's 3-D location are jointly optimized per frame (Cauchy loss, bounded solver). No IMU is used. Keypoints come from YOLOX + AlphaPose.
- ALE vs Koide's method: 0.178 m vs 0.396 m (Turning Head) and 0.101 m vs 0.289 m (Indoor Slope).
- Runs at 25 ms/frame total (5 ms for the estimation itself), 40 FPS on an i7-1165G7 + RTX 2060 mobile NUC.
- It still works with only 3 of the 4 points, and fails when the person is not upright (e.g., sitting). Code and data are released.
- Source: [arXiv 2503.02916](https://arxiv.org/html/2503.02916v2)

**Joint-height priors [older, 2023]**
- Neck/hip/knee heights above the ankle are fitted from a first full-body frame (Levenberg-Marquardt). Afterwards, each visible joint gives its own ground-plane location estimate, so the ankle is not required.
- ALE 0.08–0.11 m (mean 0.10 m, 98% recall) on a RealSense D435i robot vs 0.22–0.57 m for MiDaS depth.
- Source: [RPF under partial occlusion, arXiv 2302.02121](https://ar5iv.labs.arxiv.org/html/2302.02121)

**Koide monocular_people_tracking [older, 2020]**
- Projects the ankle onto the ground plane and estimates **the person's height as a UKF state** "to make the estimation robust" — [Koide person-following project](https://staff.aist.go.jp/k.koide/assets/projects/person_following/index.html)
- It assumes a fixed camera pose relative to the ground, which fails under ego-motion — [arXiv 2503.02916](https://arxiv.org/html/2503.02916v2)

**Keypoint-segment distance on a UAV (2026)**
- Uses the shoulder–hip (S-H) segment ("the most stable anthropometric dimension") through a piecewise-log fit from pixel length to distance, calibrated for a 1.80 m man.
- An EKF fuses this with D435i depth, with derivative-based outlier rejection.
- Indoor OptiTrack MAE (keypoint / depth / fused): 10.45 / 13.01 / 0.83 cm (discrete motion) and 9.68 / 8.55 / 6.02 cm (continuous). RMSE is about 17–21 cm fused.
- Runs at 15 FPS on a Jetson Xavier NX.
- The keypoint method "is not able to estimate the distance when the person is close to the camera".
- Source: [EKF depth-camera + YOLO-pose UAV following, arXiv 2602.20958](https://arxiv.org/html/2602.20958)

**Human mesh recovery with metric translation**
- **NLF (NeurIPS 2024):**
  - Outputs camera-space points with truncation-robust volumetric heatmaps and higher uncertainty on occluded parts.
  - Benchmarks are mostly pelvis-aligned, and the authors note "the absolute distance may be inaccurate due to depth/scale ambiguity".
  - NLF-S (EfficientNetV2-S, 256 px) runs at 79 fps unbatched and 410 fps batched; NLF-L at 41 / 109 fps (RTX 3090).
  - Models are released "for research only".
  - Source: [NLF, arXiv 2407.07532](https://arxiv.org/html/2407.07532v2)
- **PromptHMR (2025):**
  - Regresses focal-normalised 2-D translation plus *inverse depth*, because inverse depth "is linearly related to the size of the human in the image". Optional intrinsics are injected as ray encodings.
  - Backbone is ViT-L (DINOv2) at 896x896, trained on 8 H100s.
  - Tolerates truncated or face-only box prompts. Code is research-only.
  - Only pelvis-relative and PA errors are reported for single images. Camera-space MPJPE on EMDB: PromptHMR⋆ 71.7 mm, CameraHMR 70.2 mm, Multi-HMR⋆ 81.6 mm.
  - Source: [PromptHMR, arXiv 2504.06397](https://arxiv.org/html/2504.06397v2)
- **SAT-HMR (CVPR 2025):** real-time multi-person HMR that assumes a fixed field of view of π/3, which Multi-HMR 2 argues hurts absolute localization — [SAT-HMR](https://arxiv.org/pdf/2411.19824); [Multi-HMR 2, arXiv 2606.14841](https://arxiv.org/html/2606.14841v1)
- **Multi-HMR 2 (June 2026):** predicts a scene-consistent camera, enabling metric localization without GT intrinsics, and reports an absolute (non-pelvis-centred) Abs-PVE. Numbers were not extracted — [Multi-HMR 2](https://arxiv.org/html/2606.14841v1)
- **Humans as Checkerboards (2024):** HMR-predicted metric depth of contact joints has an error of about 0.1 m and is used as a scale reference for SLAM — [arXiv 2407.00574](https://arxiv.org/pdf/2407.00574)
- **MetricHMR (2025):** claims state-of-the-art metric global translation using known perspective projection — [MetricHMR, arXiv 2506.09919](https://arxiv.org/html/2506.09919v1)

### Inferences
- **Mesh recovery adds little for range.** HMR methods still infer scale from a learned body-shape prior, so they share the height-prior error floor (child problem). In the one head-to-head found they were less accurate than geometry (Multi-HMR 0.49 m vs 0.18 m) and far slower. PromptHMR at ViT-L/896 px is impractical on a shared Orin. NLF-S is the only HMR-class model fast enough to consider, and it is research-only. For ranging, the benefit/effort ratio is low.
- **Highest-value person-model upgrade: per-person scale states (height H, and optionally shoulder width and torso length) in the tracker, Koide-style.**
  - Update H whenever an independent range is trusted: LiDAR-in-box with enough points, or the feet cue with feet keypoints visible and the occlusion gate passed. `H ≈ d_trusted · h_px / f`, with the box top at the head.
  - When LiDAR drops out or the feet leave the frame, the apparent-height and head cues then use the learned H instead of 1.70 m. This directly fixes the "child placed 33% too close" case.
  - It also cuts the feet-out-of-frame error, which is dominated by height-prior variance (adults ~3–5% irreducible; more for teens/children).
- **Visible-joint chain for partial views.** When feet are out of frame (<4.3 m) or hidden, use a chain of person-specific joint heights (neck, hip, knee) learned from a full-body frame, as in arXiv 2302.02121. Each visible joint whose height above ground is known gives a ground-plane range through the same pitch/height geometry, so occluded or truncated ankles are not needed.
  - Caveat: with the camera at ~1.7 m, the neck and head lie near the horizon, so their angular leverage is poor. Hip and knee are the useful joints at our flight height.
- **Pitch from the person.** The 4-collinear-joint joint optimization of camera pitch and roll (arXiv 2503.02916) could serve as a cross-check, or a fallback pitch estimate when LiDAR ground is not visible. It runs in about 5 ms on a laptop CPU.
- **Keypoints are already available.** A YOLO-pose model (already in the ecosystem; used on a Jetson Xavier NX at 15 FPS in arXiv 2602.20958) gives per-keypoint confidences for hips, knees and ankles. This is the cheapest input for both the joint chain and the occlusion gate (Q3).

### Gaps
- No primary metric-translation numbers were extracted for CameraHMR, Multi-HMR 2 or SAT-HMR, and no Jetson latency for any HMR model.
- No 2024–2026 paper was found that formally evaluates an adaptive per-person height prior learned from intermittent LiDAR. Koide's UKF height state (2020) and arXiv 2302.02121's first-frame fit are the closest.
- Child-specific ranging accuracy is not evaluated in any source found.

---

## Q3. Occlusion/truncation detection: is the box bottom the feet on the ground, or an occluder or the image border?

### Takeaway
At our geometry (camera height ≈ the 1.70 m height prior), the feet/ground cue and the apparent-height cue are algebraically *degenerate* under lower-body occlusion: both overestimate by the same factor. Their agreement therefore *raises* fusion confidence, which explains why the +24–52% leg-hidden errors were accepted.

Occlusion must be detected with *independent* evidence:
1. Pose keypoint visibility (ankles/knees).
2. Image-border truncation.
3. LiDAR or D435 depth at the box bottom vs the torso.
4. Relative monocular depth ordering ("Occlusion for Free", AUC ≈ 0.91).
5. A learned person scale (H) that makes the box look "too short".

Amodal (full-body) box regression, trained on full-body boxes as in CrowdHuman, is a complementary fix on the detector side.

### Cited Findings
- **Depth vs apparent height:** occlusion leaves box height unchanged but pulls monocular depth toward the occluder. Their disagreement detects occlusion with AUC 0.909 on KITTI heavy occlusion and 0.894–0.925 within distance bands, training-free — [Occlusion for Free, NeurIPS 2026](https://neurips.cc/virtual/2026/162752)
- **Visible joints only:** the RPF system uses only visible joints (neck/hip/knee/ankle), each with a learned height above ground. It reached 97.5% tracking accuracy under partial occlusion vs 92.0% for its single-joint variant and 88.6% for ByteTrack — [arXiv 2302.02121](https://ar5iv.labs.arxiv.org/html/2302.02121)
- **3 of 4 joints suffice:** the 4-joint collinear model works with only 3 points observed. Joints are taken as left/right medians — [arXiv 2503.02916](https://arxiv.org/html/2503.02916v2)
- **NLF uncertainty:** NLF predicts higher uncertainty for occluded body parts and estimates truncated parts — [NLF](https://arxiv.org/html/2407.07532v2)
- **Truncated prompts:** PromptHMR is trained with whole-body, face and truncated box prompts and "uses full image context to reconstruct the human even when the boxes are truncated" — [PromptHMR](https://arxiv.org/html/2504.06397v2)
- **Amodal boxes [older, 2018]:** CrowdHuman annotates each person with a full-body (amodal) box, a visible-region box and a head box. This makes it a standard source for training detectors to output amodal boxes — [CrowdHuman, arXiv 1805.00123](https://arxiv.org/abs/1805.00123)
- **Ground-contact geometry in practice:** ground-plane methods assume flat ground and known camera height, and fail on slopes or under vehicle pitch — [Typography-based monocular ranging, arXiv 2603.22781](https://arxiv.org/pdf/2603.22781). LIMO notes the road is rarely flat, so intersecting the viewing ray with a single plane is inaccurate **[older, 2018]** — [LIMO](https://arxiv.org/pdf/1807.07524)
- **Aerial ground plane:** many monocular MAV person-localization methods assume the ground plane is visible, which is often false for drones **[older, 2016]** — [TU Delft MAV thesis](https://repository.tudelft.nl/file/File_143abbdf-e451-46f9-8253-695b1fb37151)

### Inferences
**Why the two cues are degenerate (derived here; flat ground, level camera)**
- Let the camera height be h, the true range d, and the visible box bottom at height z_b above ground (z_b = 0 means the feet are visible).
- Feet cue: `d_feet = d · h / (h − z_b)`.
- Apparent-height cue (head visible, true height H): `d_height = d · H / (H − z_b)`.
- When h ≈ H (1.7 m vs 1.70 m prior), the two are identical for *any* z_b. Example: legs hidden below 0.68 m gives +67% for both.
- The head-height cue is singular here too, because the head is near the horizon.
- So at 1.7 m flight height, the only independent cues are width (~30% p90) and LiDAR. This is why lower-body occlusion passes consistency checks.
- At h = 3 m the same occlusion gives d_feet ≈ +29% vs d_height ≈ +67%, so a disagreement test becomes informative. Flying higher, or keeping h ≠ H, breaks the degeneracy.

**Recommended occlusion gate (cheap first)**
1. **Border check:** if the box bottom is within a few pixels of the image bottom, the feet cue is invalid (truncation). This is likely already handled.
2. **Pose keypoints:** require at least one ankle with confidence ≥ τ, located near the box bottom, for the feet cue. If the knees are visible but the ankles are not and the box ends just below the knees, flag "occluded legs". Use the visible-joint height chain from Q2 instead.
3. **LiDAR bottom-row test:** project MID-360 points (deskewed, Q5) into the image.
   - Compare the median range of points in the bottom ~15% of the box with points on the torso.
   - Also check whether ground-classified points exist just below the box at the predicted feet range.
   - If the bottom-strip points are ≥ ~0.3 m nearer than the torso, or there are no ground returns at the predicted range, the bottom is an occluder.
   - This works even with a handful of points.
4. **D435 depth, same test:** at < ~6 m, the same bottom-vs-torso test with D435 depth gives dense support exactly where LiDAR points on the legs are few.
5. **Relative monocular depth:** at 2–5 Hz on the crop, as in Q1 ("Occlusion for Free" logic, using the bottom strip vs the torso rather than metric values).
6. **Learned-scale test:** once a per-person H is known, a box whose height implies `d_height ≠ d_feet` (with h ≠ H after adaptation) flags occlusion, because the cues are no longer degenerate.

**On gate failure:** drop the feet cue entirely (do not just down-weight it). Fall back to the joint chain, the learned H, LiDAR and D435 depth.

**Detector side:** an amodal-box detector (CrowdHuman full-body boxes) would extend the box behind the occluder. This keeps apparent height valid, but the amodal bottom is a guess. It is better as a consistency check than as a direct feet location.

### Gaps
- No 2024–2026 paper was found that evaluates feet-contact validity specifically for drone person following.
- No numbers were found on how often YOLO-pose ankle confidence false-positives under occluders such as bushes or car bonnets. This needs our own evaluation.
- The specific depth network and code for "Occlusion for Free" are unknown.

---

## Q4. Online camera pitch/height self-calibration (IMU gravity, horizon, LiDAR ground plane) and camera–LiDAR extrinsic calibration for MID-360 + pinhole

### Takeaway
The feet cue needs pitch accurate to ≈0.2–0.3° to stay within ~3–5% at 10–15 m (derived below). Today's placeholder extrinsics make the pitch error dominant.

The most robust online source is a per-frame **LiDAR ground-plane fit** (gives height and normal directly in the LiDAR frame), combined with a **well-calibrated camera–LiDAR rotation**:
- Koide's target-less toolbox: about 0.58° single-shot, **0.13° multi-shot** with a Livox and pinhole camera.
- FAST-Calib: target-based, sub-second, validated on the MID-360.

MAVROS/ArduPilot attitude gives fast pitch *changes*, but not the fixed camera mount offset or a ground slope. The person's own 4-joint geometry offers a fallback (arXiv 2503.02916).

### Cited Findings
**Koide direct_visual_lidar_calibration (ICRA 2023) [older]**
- Target-less and automatic. It needs one LiDAR–camera pair and supports "any combination of spinning and non-repetitive scan LiDARs" — [arXiv 2302.05094](https://arxiv.org/abs/2302.05094)
- Initial guess from SuperGlue + RANSAC; refinement by NID-based direct registration — [arXiv 2302.05094](https://arxiv.org/abs/2302.05094)
- Accuracy vs pseudo-ground truth — [arXiv 2302.05094 HTML](https://arxiv.org/html/2302.05094):

| Setup | Method | Translation | Rotation |
|---|---|---|---|
| Livox Avia + pinhole, single shot (15 runs) | This toolbox | 5.9 cm | 0.579° |
| Same, per-pair range | This toolbox | 2.6–16.2 cm | 0.27–1.43° |
| Same | Edge-based Yuan et al. | 32.3 cm | 3.50° |
| Livox + pinhole, multi-data | This toolbox | 1.0 cm | 0.132° |

  - Initial-guess success was 15/15 for the Livox.
  - The paper's text and table disagree on whether the Livox or the Ouster row is the 1.0 cm / 0.132° result; the table says Livox.

**FAST-Calib (hku-mars, 2025)**
- Target-based (QR/circle board), needs no initial extrinsic, and needs camera intrinsics.
- Point-to-point residuals < 6.5 mm and processing < 0.7 s.
- Validated on Ouster, Avia and **Mid-360**. Velo2Cam failed 5/5 on solid-state LiDARs. Supports multi-scene joint calibration (≥3 scenes).
- Source: [FAST-Calib arXiv 2507.17210](https://arxiv.org/html/2507.17210v1); [FAST-Calib repo](https://github.com/hku-mars/FAST-Calib)
- Practical warning: wrong distortion coefficients were the root cause in a livox_camera_calib issue — [livox_camera_calib issue #104](https://www.github.com/hku-mars/livox_camera_calib/issues/104)

**MID-360 for ground fitting**
- Range precision (1σ) ≤ 2 cm at 10 m; angular precision < 0.15°; built-in ICM40609 IMU; vertical FOV −7° to 52° — [Livox MID-360 specs](https://www.livoxtech.com/mid-360/specs)

**Ground-plane estimation methods**
- Patchwork++ (IROS 2022) adds adaptive ground likelihood estimation, temporal ground revert, region-wise vertical plane fitting and reflected-noise removal. Open source — [Patchwork++ arXiv 2207.11919](https://arxiv.org/abs/2207.11919)
- One embedded benchmark (RK3588, radar data) measured Patchwork++ at ~1.27 ms/frame — [arXiv 2605.01340](https://arxiv.org/pdf/2605.01340)
- GVDepth (Dec 2024) estimates camera height and pitch per frame with RANSAC plane fits and median filtering. It notes ground perturbations and vehicle dynamics cause pitch variation — [GVDepth arXiv 2412.06080](https://arxiv.org/pdf/2412.06080)

**Other self-calibration sources**
- NVIDIA DriveWorks self-calibration estimates roll, pitch, yaw and height online from motion and needs an initial orientation error under ~5° (vendor doc) — [DriveWorks](https://docs.nvidia.com/drive/driveworks-4.0/usecase__features_8md_source.html)
- Person-based pitch: joint roll/pitch + person-position optimization from 4 collinear joints, without IMU (IMU/odometry judged unreliable under quadruped impacts) — [arXiv 2503.02916](https://arxiv.org/html/2503.02916v2)
- **[older]** Pedestrian-based camera autocalibration on a visible ground plane — [core.ac.uk 148658802](https://core.ac.uk/download/148658802.pdf)

**Ego-motion compensation**
- FAST-LIO2 compensates per-point motion distortion within a scan by backward propagation using IMU data — [FAST-LIO2 arXiv 2107.06829](https://arxiv.org/abs/2107.06829)

### Inferences
**Pitch sensitivity (derived)**
- With `d = h / tan(θ + δ)`, h = 1.7 m and pitch error δ = +1°: about −5.5% at 5 m, −9.6% at 10 m, −13.5% at 15 m, −17% at 20 m.
- With δ = −1°: +11.8% at 10 m and +26% at 20 m. This matches the measured 11% p90.
- To keep the feet cue within ~3% at 10 m, δ must be ≲ 0.3°.
- The same 1° at h = 3 m costs only ~6% at 10 m, so higher flight reduces pitch sensitivity.
- Height error scales range linearly: 5 cm on 1.7 m is ~3%.

**Recommended pipeline**
- In the LiDAR frame (deskewed by FAST-LIVO2), fit the ground with Patchwork++ or a RANSAC plane over the 2–15 m annulus.
  - Thousands of points at ≤2 cm range noise should give a normal accurate to ≈0.1° on flat ground (rough estimate, untested).
- Camera pitch relative to the *local ground* = ground normal × the LiDAR→camera rotation.
- Camera height = plane offset transformed by the extrinsic.
- This handles slopes, which IMU gravity cannot, and does not depend on ArduPilot attitude accuracy.
- Use MAVROS attitude (or the MID-360 IMU) only to propagate pitch between LiDAR frames (10 Hz vs 15 Hz camera, with timestamp interpolation). A hexacopter pitches several degrees when accelerating, so per-frame synchronisation matters.

**Extrinsic accuracy budget**
- Koide single-shot (~0.58° rotation) is not enough on its own; multi-data calibration (~0.13°) or FAST-Calib with ≥3 scenes is.
- Because the MID-360 is mounted upside down, the extrinsic contains a ~180° roll. Write it explicitly and verify by projecting points onto the image.
- Calibration can be done on the existing test_1 recording with Koide's target-less tool, provided it contains a textured static scene and an image synchronised with ~several seconds of accumulated MID-360 points.

**Fallbacks and checks**
- Horizon or vanishing points are unreliable at 1.7 m in cluttered scenes. The person-based 4-joint pitch estimate and the D435 depth ground fit (<6 m) are better fallbacks when the LiDAR ground is occluded.
- Sanity check: compare the LiDAR-plane pitch with MAVROS pitch plus a constant mount offset. The residual should be a constant offset plus slope; a time-varying residual indicates sync or extrinsic errors.

### Gaps
- No published accuracy was found for online camera pitch/height estimation from a MID-360 ground fit on a UAV.
- FAST-Calib's rotation error in degrees on the Mid-360 was not extracted; only the < 6.5 mm residual.
- No 2024–2026 paper was found quantifying ArduPilot EKF3 attitude accuracy vs a camera mount.
- Patchwork++ runtime on Jetson with MID-360 clouds was not found.

---

## Q5. LiDAR person detection and ranging with sparse non-repetitive MID-360 scans (density, accumulation, detectors, motion compensation, fusion)

### Takeaway
Our rough geometric estimate (not measured) is about 90–100 points on a standing person per 100 ms frame at 5 m, ~25 at 10 m and ~6 at 20 m. That is enough for range (cm-level, matching our 6.5 cm Gazebo result) but thin for LiDAR-only classification beyond ~10–15 m.

Camera-box frustum + clustering (our current approach) is the right primary method. Add:
1. IMU deskew (FAST-LIVO2) and timestamp-correct projection.
2. Short multi-frame accumulation (≤200–300 ms) with ego-motion compensation.
3. Robust nearest-cluster selection with occluder rejection.

The upside-down mounting is actually favourable: it points the 59° vertical FOV downward, so it covers a whole standing person from ~1.4 m outward. Learned 3-D detectors (PointPillars at ~5 ms on Orin) would need retraining on MID-360 data. They are worth it only for LiDAR-only re-acquisition.

### Cited Findings
**MID-360 specs**
- 200,000 pts/s (first return), 10 Hz typical frame rate, 360° × (−7° to 52°) FOV.
- Detection range 40 m at 10% and 70 m at 80% reflectivity (100 klx).
- Range precision ≤ 2 cm at 10 m; blind zone 0.1 m.
- Source: [Livox MID-360 specs](https://www.livoxtech.com/mid-360/specs)
- Effective range shrinks toward the top of the vertical FOV and grows toward the bottom. The manual shows point patterns accumulated over different integration times (figure values not extracted) — [Livox MID-360 page](https://www.livoxtech.com/mid-360); [MID-360 user manual](https://www.manualslib.com/manual/2952267/Livox-Mid-360.html)

**Accumulation on non-repetitive scanners**
- **[older, 2021]** A non-repetitive Livox Horizon captures pedestrian cross-sections with higher completeness and density as integration time grows. It matched an Ouster OS1-64 at close range, but the OS1-64 was better at 40 m — [SPIE 11907 pedestrian LiDAR study](https://astronomicaltelescopes.spiedigitallibrary.org/conference-proceedings-of-spie/11907/119072R/Experimental-research-on-pedestrian-detection-using-LiDAR/10.1117/12.2603162.full)
- LidPose (Sensors 2024): real-time 3-D human pose from sparse non-repetitive Livox Avia clouds, with foreground/background segmentation. Sparsity forces a spatial vs temporal-resolution trade-off via integration time. The sensor is static — [LidPose](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11174988/)
- Point-by-point moving-object detection on a Livox Avia stream without frame accumulation, at ~2–4 μs per point — [Nature Communications 2023](https://www.nature.com/articles/s41467-023-44554-8)

**Learned person detectors**
- Person-MinkUNet (sparse conv) reached 76.4% AP on the JRDB 3-D detection benchmark (winner of the JRDB-ACT 2021 challenge) **[older]** — [Person-MinkUNet arXiv 2107.06780](https://arxiv.org/abs/2107.06780)
- 2-D vs 3-D LiDAR person detection on mobile robots (DR-SPAAM for 2-D, CenterPoint for 3-D) used two Velodyne VLP-16 Lite units with ~18k points per scan, much sparser than JRDB **[older, 2022]** — [arXiv 2106.11239](https://arxiv.org/pdf/2106.11239)
- JRDB provides 1.8 M 3-D person boxes from a mobile robot **[older]** — [JRDB](https://ar5iv.arxiv.org/html/1910.11792)
- A comparative study on JRDB found camera–LiDAR fusion beats single modalities for 3-D person detection (third-party summary) — [review summary](https://www.themoonlight.io/review/a-comparative-study-of-3d-person-detection-sensor-modalities-and-robustness-in-diverse-indoor-and-outdoor-environments)
- CUDA-PointPillars on Jetson Orin (FP16, TensorRT 8.6.11): voxelization 0.18 ms + backbone/head 4.87 ms ≈ 5 ms. Trained on KITTI — [NVIDIA CUDA-PointPillars](https://github.com/NVIDIA-AI-IOT/CUDA-PointPillars)
- Mixed-precision PointPillars on Orin reaches up to ~2.35× lower latency than FP baselines — [arXiv 2601.12638](https://arxiv.org/pdf/2601.12638)

**UAV systems**
- A 2025 survey of LiDAR-based aerial vehicles covers target and human tracking, including a 2023 swarm tracker using only MID-360s. It says LiDAR measures targets more accurately than cameras — [LiDAR-based AAV survey, arXiv 2509.10730](https://arxiv.org/pdf/2509.10730)
- Motion compensation: FAST-LIO2 IMU-based per-point deskew via backward propagation — [FAST-LIO2](https://arxiv.org/abs/2107.06829)

### Inferences
**Points on a person (rough estimate)**
- Assumption: uniform angular density, which the real Livox pattern is not.
- Calculation: 200,000 pts/s over 360° × 59° ≈ 21,240 deg² gives ≈ 9.4 pts/deg²/s, or ≈ 0.94 pts/deg² per 100 ms.
- For a 1.7 × 0.45 m person this gives approximately:

| Distance | Angular size | Points per 100 ms |
|---|---|---|
| 5 m | 19.3° × 5.2° | ~95 |
| 10 m | 9.7° × 2.6° | ~24 |
| 20 m | 4.9° × 1.3° | ~6 |

- Accumulating 3 frames (300 ms) roughly triples these numbers. Validate against test_1, e.g. points on a pole or car at known distances.

**Mounting geometry (derived)**
- Upside down at 1.7 m, the vertical FOV becomes about +7° to −52°. A person's head at ~1.7 m sits near 0° and the feet are below, so the whole body is in the FOV from ≈1.3–1.4 m outward. The ground is also visible from ~1.3 m, which helps ground fitting (Q4).
- Mounted upright, the lowest beam (−7°) would only meet the ground at ~14 m, and only the top ~0.6 m of a person at 5 m would be scanned.
- Keep the inverted mount, but check that propellers and landing gear do not occlude the lower FOV.

**Motion smear and deskew**
- At 2 m/s drone speed, an un-deskewed 100 ms frame smears static points by ~0.2 m. A walking person (1.4 m/s) smears ~0.14 m per 100 ms on their own.
- Deskew ego-motion with FAST-LIVO2 or per-point IMU propagation.
- Project the points to the camera *exposure* timestamp.
- Accumulate at most a few frames, then take a robust statistic: median, or a near-percentile of the largest depth cluster.
- For a moving person, keep accumulation ≤ ~200–300 ms, or motion-compensate the person cluster with the tracker velocity.

**Cluster selection in the box frustum**
- Use depth histogram or DBSCAN.
- Reject clusters whose 3-D extent is not person-like (height span < 0.8 m when the box spans the full body).
- Reject points belonging to the ground plane.
- Prefer the cluster consistent with the tracker prediction, not simply the nearest one. The nearest cluster is often the occluder, which is the same failure mode as the feet cue.

**Learned detectors**
- A LiDAR-only classifier (PointPillars or Person-MinkUNet) is useful for re-acquisition when the camera loses the person (behind the drone or out of the camera FOV, since the LiDAR sees 360°).
- KITTI-trained weights will not transfer to an inverted, sparse MID-360 on a drone without retraining. Effort is medium-high; consider simple cluster features + range-dependent thresholds first.

### Gaps
- No measured MID-360 point counts on a person vs distance were found. The density figure in the Livox manual was not extracted, and the actual pattern is non-uniform, denser in certain elevation bands.
- No 2024–2026 drone person-following paper using MID-360 + camera was found; the closest is the survey above.
- No Jetson latency was found for Person-MinkUNet or CenterPoint.

---

## Q6. RealSense D435i depth for people at 2–10 m outdoors: error vs distance, sunlight, value for close range (<4 m), CPU/USB cost

### Takeaway
D435i stereo depth error grows with distance squared:
- Intel spec ≤2% at 2 m.
- The formula below gives about 1.4% at 4 m and 3.6% at 10 m at 848x480, before outdoor degradation.
- Users report usable accuracy to ~3–4 m and growing error and noise beyond.

In sunlight, passive stereo still works (texture is plentiful; the projector matters less), but there are reports of wavy noise at 2–4 m and degradation beyond ~2 m outdoors.

It is a strong complement exactly where our monocular feet cue fails: < ~4.3 m, feet out of frame. There it gives dense torso depth for range and for the bottom-vs-torso occlusion test. An onboard UAV person-following system on a Jetson Xavier NX used it at 15 FPS.

### Cited Findings
**Datasheet and spec**
- D430/D435/D435i: Z-accuracy ≤ 2%, RMS error ≤ 2% and temporal noise ≤ 1%, up to 2 m at 80% ROI (HD resolution, after OEM calibration) — [Intel support article 000030916](https://intel.com/content/www/us/en/support/articles/000030916.html)
- D435i store spec: depth accuracy < 2% at 2 m; minimum depth ~28 cm; depth FOV 87° × 58° — [Intel RealSense D435i store page](https://store.intelrealsense.com/buy-intel-realsense-depth-camera-d435i.html)
- Intel's D4xx tuning best-practices guide gives the depth RMS formula: `RMS = distance² × subpixel_RMS / (focal_px × baseline)`. Error grows with the square of distance, and Intel advises getting as close as possible.
  - A forum example (HFOV 90°, 848 px wide, 50 mm baseline, subpixel 0.08) gives ~2.9 mm at ~1.07 m.
  - The D435 baseline is 50 mm.
  - Sources: [Intel BKM tuning guide (listed URL)](https://forums.intel.com/cipcp26785/attachments/cipcp26785/feeditem_no_topic/6364/1/BKMs_Tuning_RealSense_D4xx_Cam.pdf); [Intel community thread](https://community.intel.com/t5/Items-with-no-label/D435-Resolution-VS-Depth-Image-Quality/m-p/548105). The PDF returned 404 when fetched, so the formula is taken from search excerpts.

**Outdoor behaviour**
- The product brief lists the camera as indoor/outdoor, range "10m+, varies depending on performance accuracy, scene and light conditions" — [D400 product brief](https://simplecore.intel.com/realsensehub/wp-content/uploads/sites/63/Intel_RealSense_Depth_Camera_D400_Series_Product_Brief.pdf)
- Intel staff recommend ~1 ms exposure in bright light. Users report "wavy noise" at ~2–4 m outdoors and a "very large" error beyond ~4 m — [Intel community: D435 outdoor](https://community.intel.com/t5/Items-with-no-label/Performance-of-Depth-Camera-D435-in-Outdoor-Environment/td-p/732496)
- A third-party test reports D435i data "significantly affected after two meters outdoors", with point-cloud degradation in strong sunlight (non-peer-reviewed) — [HackerNoon stereo camera comparison](https://HackerNoon.com/thinking-of-buying-stereo-cameras-read-this-product-comparison)

**On a UAV**
- A D435i on a hexacopter UAV with a Jetson Xavier NX ran at 15 FPS outdoors. Depth is "accurate within 0.4–4 m", "overshoots" up to the tested 7 m, and is less reliable very close.
- Fusing depth with the keypoint estimate in an EKF gave 0.6–6 cm MAE indoors vs OptiTrack.
- Source: [arXiv 2602.20958](https://arxiv.org/html/2602.20958)

### Inferences
**Error vs distance (applying the formula)**
- Assumptions: D435 depth HFOV ≈ 87°, 848 px wide (focal ≈ 447 px), subpixel 0.08, baseline 50 mm. This gives `RMS ≈ 0.0036 · z²` m:

| Distance | RMS at 848x480 |
|---|---|
| 2 m | ~1.4 cm (0.7%) |
| 4 m | ~5.7 cm (1.4%) |
| 6 m | ~13 cm (2.1%) |
| 10 m | ~36 cm (3.6%) |

- At 1280x720 these are about two-thirds as large.
- Outdoors on people, the subpixel error is likely worse (motion, sunlight, exposure). A median over hundreds of torso pixels reduces *noise* but not systematic bias.
- So D435 depth is very good at < 4 m, useful to ~6 m, and inferior to LiDAR beyond.

**Where it adds most value**
- This is exactly where our system is weakest: < 4.3 m, where the feet are out of the RGB frame. Its 87° × 58° depth FOV is wider than the colour FOV.
- It also covers the near field below the MID-360's ground footprint, and provides the dense bottom-strip vs torso depth comparison for occlusion gating.

**Cost (estimate, not measured)**
- 848x480 Z16 at 15 fps is ≈ 12 MB/s over USB 3, which is negligible.
- The main CPU cost is librealsense's software alignment (rs2::align) and point-cloud generation. Avoid both: read raw depth, sample only pixels inside the projected person box using the factory depth→colour extrinsics, and take a median.
- Expect low single-digit % of one CPU core for the ROI approach, but confirm with tegrastats.
- Recommended settings: the "High Accuracy" or default preset, 848x480 (the commonly recommended depth resolution), auto-exposure with an ROI on the person, the emitter on (helps at < 4 m when not in full sun), spatial/temporal filters only on the ROI.

### Gaps
- No quantitative outdoor (sunlight) fill-rate or RMS-vs-distance measurements on people were found for the D435/D435i.
- The BKM PDF could not be fetched (404), so its sunlight/exposure section and exact recommended settings are unverified here.
- No measured Jetson CPU cost of librealsense depth streaming was found.
- It is unknown whether the test_1 recording includes the D435i depth stream.

---

## Q7. Ranked recommendations (benefit vs effort) and proposed experiments on this Jetson

### Takeaway
The largest, cheapest wins:
1. Stop trusting the feet cue under occlusion. Gate it with keypoints and LiDAR/D435 bottom-vs-torso depth, because at our height the feet and height cues are degenerate.
2. Replace placeholder extrinsics with a measured camera–LiDAR calibration plus a per-frame LiDAR ground-plane pitch/height.
3. Learn per-person height online from trusted ranges.
4. Enable D435 depth for < 5 m.

Monocular depth foundation models are a medium-effort *occlusion-ordering* cue, not a ranging replacement. Human-mesh recovery is low value for ranging on this hardware.

### Cited Findings
All evidence is cited in Q1–Q6. Key anchors:
- Geometric person models are 2–3× more accurate than depth models and HMR for person range — [arXiv 2503.02916](https://arxiv.org/html/2503.02916v2); [arXiv 2302.02121](https://ar5iv.labs.arxiv.org/html/2302.02121)
- Multi-shot Livox–pinhole calibration reaches ~0.13° — [arXiv 2302.05094](https://arxiv.org/html/2302.05094)
- Depth-vs-height disagreement detects occlusion (AUC 0.909) — [Occlusion for Free](https://neurips.cc/virtual/2026/162752)
- ViT-S depth runs at 12 ms FP16 TensorRT on AGX Orin (JetPack 6.2) — [MDE-VIO](https://arxiv.org/html/2602.11323v2)
- D435i depth is good to ~4 m and fused well on a UAV — [arXiv 2602.20958](https://arxiv.org/html/2602.20958)
- The person-height ambiguity floor is ~3–5% of distance for adults — [MonoLoco](https://arxiv.org/pdf/1906.06059)

### Inferences
**Ranked list (benefit ÷ effort, highest first)**

1. **Occlusion gate for the feet cue.** Benefit high (removes the +24–52% accepted errors); effort low.
   - Ankle/knee keypoint confidence, border truncation, LiDAR bottom-strip vs torso, and ground-return check.
   - Drop the feet cue on failure; fall back to the hip/knee joint chain.
2. **Pitch/height from the LiDAR ground plane plus a real camera–LiDAR extrinsic.** Benefit high (pitch error is the dominant feet-cue error: 1° → 11% p90); effort low-medium.
   - Koide multi-shot (target-less, can use recorded bags), or FAST-Calib with a board.
   - Per-frame MAVROS attitude interpolation between LiDAR frames.
3. **Per-person height (and width) state learned from trusted ranges.** Benefit high for children and short or tall adults, and for the feet-out-of-frame case; effort low. This is Koide's UKF height state; persist it per track ID.
4. **Geometry/operations change.** Benefit high; effort very low, if operationally acceptable.
   - Tilt the camera down ~10–15° and/or fly at 2.5–3 m. This breaks the h ≈ H degeneracy, reduces pitch sensitivity (~6% vs ~10% per degree at 10 m), and brings feet into view closer.
   - Derived with VFOV ≈ 42° (consistent with the reported 4.3 m): about 2.8 m at a 10° tilt and 2.3 m at 15° when at 1.7 m.
   - Trade-off: the far-range head-room shrinks.
5. **Enable D435i depth (848x480 at 15 Hz, ROI median) for < 5–6 m.** Benefit medium-high (covers the feet-out-of-frame band; dense occlusion check); effort low.
6. **Person-based pitch estimate (4 collinear joints, arXiv 2503.02916).** Benefit medium as a cross-check or fallback when ground is not visible; effort low-medium (code released).
7. **Relative-depth model on the person crop at 2–5 Hz (DA-V2-Small or DA3-Small, Apache-2.0).** Benefit medium (occlusion ordering when LiDAR and D435 are thin, i.e. beyond ~6 m); effort medium (TensorRT export, GPU contention with the LLM).
8. **LiDAR-only person detection for re-acquisition (cluster + classifier; later PointPillars retrained on MID-360).** Benefit medium; effort medium-high.
9. **Metric depth models as a range cue, and HMR models (NLF, PromptHMR, CameraHMR, Multi-HMR).** Benefit low for ranging; effort high; several are research-only licences.

**Experiment E1 — Occlusion-gate evaluation** (Monte Carlo + Gazebo, offline; no flight)
- Extend the existing Monte Carlo/Gazebo benchmark with occluders: boxes, hedges and cars hiding 20–60% of the legs, at 3–20 m.
- Implement four gates:
  - (a) ankle keypoint confidence (YOLO-pose on rendered frames)
  - (b) LiDAR bottom-strip vs torso range and ground-return check
  - (c) D435-sim depth bottom-strip check (Gazebo depth camera)
  - (d) relative-depth ordering with DA-V2-Small, run offline at low priority
- Metrics:
  - per-gate ROC AUC
  - fraction of leg-hidden frames still accepted (target < 5%)
  - median/p90 range error after gating, vs the current +24–52%
  - a check that the h ≈ H degeneracy disappears at h = 3 m
- Cost: CPU-only except (d). Run (d) once offline with `nice` when the LLM is idle.

**Experiment E2 — Ground-plane pitch/height and extrinsic calibration on the real test_1 recording** (offline)
1. Deskew the MID-360 frames with FAST-LIVO2 (or use its registered output).
2. Fit the ground per frame (RANSAC or Patchwork++) to get LiDAR height and normal. Compare with MAVROS attitude to estimate the constant mount offset and its residual std.
3. Run koide3/direct_visual_lidar_calibration on several test_1 image + accumulated-cloud pairs (multi-data mode), noting the upside-down ~180° roll in the initial guess.
4. Report:
   - per-frame pitch std (deg) and height std (cm)
   - the implied feet-cue range error at 5/10/15 m via `d = h/tan(θ+δ)`
   - projection overlays for visual check
- Success criterion: pitch std ≲ 0.3° and height std ≲ 3 cm.

**Experiment E3 — Monocular depth scale and latency at our viewpoint** (test_1 frames vs LiDAR)
- On ~200 test_1 RGB frames, project deskewed MID-360 points into the image (after E2) as sparse ground truth.
- Evaluate AbsRel and δ1 in 2–5, 5–10 and 10–20 m bins for DA-V2-Small (relative + metric-vkitti), DA3-Small, MoGe-2 ViT-S and Metric3D v2-S (ONNX).
- Also measure relative-ordering accuracy: the fraction of correctly ordered point pairs, which is what the occlusion gate needs.
- Measure TensorRT FP16 latency at 308x308 crop and 518x392 full frame, both with the LLM idle and loaded (short runs only, respecting the shared GPU).
- No person is needed: scale bias and ordering accuracy on scene structure are the quantities of interest.
- Decision rule: adopt a model only if ordering accuracy is > 95% at < 10 m and crop latency is < 25 ms under load.

**Experiment E4 — D435i depth vs MID-360 and the cost of enabling it** (short static capture or test_1 if depth was recorded)
- Record ~2 min, drone on the ground, a person or a static target (board, pole) at 2, 4, 6, 8 and 10 m outdoors, with D435i depth at 848x480 and 15 Hz plus the MID-360.
- Compute D435 ROI-median range vs LiDAR range (bias and RMS per distance), fill rate in the ROI, and the effect of 1 ms vs auto exposure.
- Log tegrastats and process CPU for the realsense node with depth on vs off.
- Expected, from the formula: ~1–6 cm RMS at 2–4 m, rising to tens of cm at 8–10 m.
- Optional extension of E1: a Gazebo run with a 1.2 m child model and LiDAR dropout after 3 s, to test the learned-height state (rank 3).

### Gaps
- Benefit estimates for items 1–7 are engineering inferences from the cited mechanisms and our own benchmark numbers. No paper evaluates this exact combination on a drone at 1.7 m.
- GPU contention with the LLM server on AGX Orin 32 GB is not characterized in any source. E3 must measure it.

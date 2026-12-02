# Experiments run on this Jetson (8 November 2026)

Measured by the coordinating session on the Track Fly Jetson (AGX Orin 32 GB, JetPack 6.2, 50 W,
shared with another project and a vLLM server running Molmo2-ER; load average 11–25 during these
runs, so all latencies are "under load"). Scripts are in `scripts/experiments/` of the repo; raw
results in `~/track_fly_ws/bench/2026-11-08-research/`. Nothing here commanded the drone; Gazebo
runs are simulation only.

## E1. Hidden legs: where the detector box ends, and a pose check that catches it

Script `scripts/experiments/leg_occlusion.py` (RefCOCO testA real photos, 750 whole, upright-ish
people at least 120 px tall) and `scripts/experiments/leg_occlusion_pedestrians.py` (1,500
Market-1501 walking pedestrians). An occluder block (1.6x the person's width, flat-shaded with
texture noise, colour from the scene) is pasted over the person from the hips (55 % of height)
or the knees (75 %) down. Detector = the stack's TensorRT FP16 YOLOv8n; pose = RTMPose-s/-m
(body7, Apache-2.0, ONNX from openmmlab via rtmlib's URLs) on the detected box.

Results (RefCOCO, n = 750):

| | clear | legs hidden from hips | legs hidden from knees |
|---|---|---|---|
| detected | 97.3 % | 96.1 % | 96.5 % |
| box bottom vs true feet (median, share of height) | +0.3 % | −45.4 % | −25.4 % |
| box reaches the feet (within 8 %) | 96 % | 0.1 % | 0.4 % |
| box aspect h/w (median) | 2.27 | 1.35 | 1.76 |

=> YOLOv8n never extrapolates the hidden legs: the box ends at the occluder in >99.5 % of cases, so the
feet cue reads the hips/knees as the feet (the Monte Carlo bias +24 % to +52 % applies in practice).

Pose check "no ankle keypoint with score >= 0.3 inside the box" (RTMPose-m):

| data | refuses feet cue when feet visible (false) | catches hips-hidden | catches knees-hidden |
|---|---|---|---|
| Market-1501 walking pedestrians (n = 1,500) | **1.5 %** | **99.1 %** | **94.9 %** |
| RefCOCO whole people (n = 730) | 29.6 % (upper bound: many are seated or have feet hidden in the original photo) | 97.5 % | 95.7 % |

Other rules on RefCOCO: aspect < 1.6 alone: 7.8 % false / 69.8 % / 37.4 %; "ankle and knee both
< 0.3": 15.1 % / 90.8 % / 40.3 %; body extent below the shoulders (in torso lengths) < 2.2:
34 % / 80 % / 86 % (pedestrians: extent p10/p50/p90 = 2.29/2.56/2.84 clear vs 0.92/1.06/1.23 hips,
1.49/1.74/1.99 knees).

Pose cost (onnxruntime CUDA FP32, one crop, under load): RTMPose-s 16.7 ms p50 / 25.2 p95; RTMPose-m
23.3 / 34.3. (TensorRT FP16 numbers: see E6.) Only the target's box needs it, and not every frame.

## E2. Event-driven tracker and follower (Gazebo evasion course, closed loop, simulation only)

Code (opt-in, defaults unchanged, all 964 related tests pass): `ros_tracker.py` parameter
`publish_on_measurement` (publish on every measurement batch; the 10 Hz timer only fills gaps);
`ros_shadow_follow.py` parameter `control_on_target` (a control cycle on every fresh estimate,
acceleration limit uses the real time step; the 20 Hz timer only fills gaps >= 30 ms in the
refined version); `scripts/run_gazebo_perception.py --event-driven` sets both. Passive probe as in
the 8 Nov benchmark (`scripts/benchmarks/probe_gazebo_run.sh`), alternating runs.

First pair (initial follower trigger, 20 ms minimum interval), load average 22–25:

| stage (ms, p50 / p90) | e1 event | e3 event | e2 timer | e4 timer |
|---|---|---|---|---|
| camera → detections | 66 / 88 | 66 / 88 | 69 / 96 | 63 / 83 |
| detections → range | 19 / 32 | 17 / 30 | 16 / 29 | 18 / 30 |
| range → tracker output | **5 / 14** | **5 / 13** | 80 / 123 | 76 / 112 |
| tracker → proposed command | 12 / 46 | 10 / 47 | 10 / 54 | 10 / 48 |
| **camera → command** | **111 / 153** | **107 / 155** | 182 / 241 | 172 / 222 |
| tracker output rate | 13.4 Hz | 13.4 Hz | 8.3 Hz | 8.9 Hz |

Following quality (same runs; n = 2 per arm, so indicative only): bearing median 1.0° in all;
bearing p90 5.9 / 5.6° (event) vs 7.3 / 4.9° (timer); stand-off within 1 m 93.5 / 83.0 % vs
86.2 / 79.2 %; tracking 99.5 / 95.2 % vs 89.9 / –; commanded acceleration p95 2.8–2.9 m/s² (event)
vs 2.1–2.2 (timer) — irregular command intervals make the proposals spikier, so a smoothing stage
belongs with this change.

Second pair, refined follower trigger (control on every fresh estimate, >= 5 ms apart; the timer only
fills gaps >= 30 ms), load average 18–28:

| stage (ms, p50 / p90) | e5 event | e7 event | e6 timer | e8 timer |
|---|---|---|---|---|
| range → tracker output | **4.8 / 12.6** | **4.8 / 12.5** | 75.6 / 111.7 | 69.4 / 104.7 |
| tracker → proposed command | **7.1 / 19.3** | **7.1 / 19.6** | 8.9 / 46.7 | 12.2 / 47.6 |
| **camera → command** | **96.5 / 127.0** (p99 175) | **96.3 / 126.7** (p99 175) | 170.2 / 218.0 (p99 268) | 160.4 / 215.7 (p99 273) |
| command rate | 23.2 Hz | 23.4 Hz | 17.9 Hz | 18.5 Hz |

=> Event-driven saves ~70 ms at the median and ~90 ms at p90 (and ~95 ms at p99) of camera→command latency,
in line with the timer-wait arithmetic. Note the sim timers run on sim time, which runs slower than wall
time under this load, so the timer waits here are longer than the 50/100 ms periods suggest; on the
real vehicle the saving would be ~40–80 ms.

Following quality across all eight runs (evasion course; indicative, the arms are not separable at n = 4):

| run | tracking % | losses (found again after) | within 1 m of stand-off % | bearing p90 ° | accel p95 m/s² | closest m |
|---|---|---|---|---|---|---|
| e1 event | 99.5 | 0 | 93.5 | 5.9 | 2.84 | 3.82 |
| e3 event | 95.2 | 1 (0.9 s) | 83.0 | 5.6 | 2.88 | 3.54 |
| e5 event v2 | 89.8 | 1 (6.5 s) | 89.4 | 7.1 | 2.55 | 4.00 |
| e7 event v2 | 89.9 | 1 (6.7 s) | 89.6 | 7.6 | 2.62 | 3.98 |
| e2 timer | 89.9 | 1 (6.6 s) | 86.2 | 7.3 | 2.20 | 3.33 |
| e4 timer | 94.7 | 0 | 79.2 | 4.9 | 2.09 | 3.23 |
| e6 timer | 96.7 | 0 | 91.9 | 5.4 | 2.15 | 3.65 |
| e8 timer | 76.6 | 2 (8.9 s) | 45.4 | 97.9 | 2.50 | 1.04 |

Means: event 93.6 % tracking / 88.9 % within 1 m; timer 89.5 % / 75.7 %. The recurrent 6.5–6.7 s loss is
the course's hairpin behind the pillar. Commanded acceleration p95 is ~0.4 m/s² higher with event-driven
(irregular intervals), still under ArduCopter's own 2.5 m/s² / 5 m/s³ shaping. Zero commands while the
status says FOLLOW: 47/49 per run (event, at 23 Hz) vs 30/32 (timer, at 18 Hz).

## E3. Track-guided zoomed second detector pass for far (small) people

Script `scripts/experiments/roi_zoom.py`. RefCOCO testA (1,975 real photos), each referent shrunk so
the person is h px tall on a 640x480 grey canvas (h = 60 / 35 / 24 px ≈ 17 / 29 / 43 m from the
D435i at 43° VFOV; same construction as the 8 Nov benchmark). "full" = today's single pass. "zoomZ" =
a second pass of the same YOLOv8n engine on a (640/Z)x(480/Z) crop centred on the predicted position
(true centre + Gaussian error of 0, 0.5 or 1 person-height per axis, 3 draws), upscaled to 640x480,
boxes mapped back. Recall = referent found with IoU >= 0.5 at confidence 0.40 (published) / 0.60
(acquire/confirm). Precision not measured (other people unannotated).

| person height (≈ range) | full @0.40 / @0.60 | 2x zoom, err 0.5 h | 3x zoom, err 0.5 h | 2x zoom, err 1 h | 3x zoom, err 1 h |
|---|---|---|---|---|---|
| 60 px (≈17 m) | 67.8 % / 43.5 % | 83.3 / 72.3 | 82.5 / 74.0 | 79.1 / 69.2 | 58.2 / 51.9 |
| 35 px (≈29 m) | 31.2 % / 9.8 % | 67.5 / 47.6 | 74.3 / 60.0 | 67.7 / 46.9 | 70.5 / 58.1 |
| 24 px (≈43 m) | 5.6 % / 0.7 % | 46.5 / 22.0 | 58.8 / 38.8 | 45.5 / 21.5 | 58.3 / 38.3 |

Cost: one extra pass, 15.2 ms p50 / 31.4 p95 under load (full pass 13.1 / 28.7 in the same run).
=> A zoomed pass around the tracker's prediction roughly doubles recall at 17 m and multiplies it 2–6x
at 29 m at the confirmation threshold, and is insensitive to prediction errors up to ~1 person height
(2x zoom). 3x zoom helps more for tiny people but fails when the error is large relative to the crop.
Only useful with a range source beyond 12 m (LiDAR) or for re-acquisition/keeping identity at range.

## E4. Learned re-ID embeddings vs the stack's colour histograms on real people (Market-1501)

Script `scripts/experiments/reid_vs_histogram.py`. Market-1501 test split (research use only): 3,362
queries vs 19,714 gallery crops (128x64 px ≈ a person 10–15 m from the D435i), 6 cameras. Histogram =
the stack's own `monocular.part_appearance` + `belief.appearance_distance` (Hellinger, upper/lower body).
Embeddings: ONNX, cosine distance, onnxruntime CUDA FP32.
- OSNet x0.25 trained on MSMT17 (MIT; HF anriha/osnet_x0_25_msmt17) — **cross-domain** (never saw Market).
- Youtu ReID baseline (Apache-2.0; OpenCV zoo) — training data not stated; its scores look in-domain.
- CLIP-ReID ViT-B/16 trained on Market-1501 train IDs (MIT; HF occurra/person_vit_clip_reid) — **in-domain**
  (test identities are disjoint, but same cameras/scenes), so an upper bound.

"Look-alike" pairs = two DIFFERENT people whose stack histogram distance <= 0.25 (the similar-clothes
regime where the stack fails); "same" pairs = the same person seen by ANOTHER camera (harder than a
drone's own consecutive views). 49,584 same pairs, 66,254 look-alike pairs.

| method | Rank-1 | mAP | look-alike AUC | look-alikes rejected at 90 % / 95 % same-person kept | triplets the histogram gets wrong, model right |
|---|---|---|---|---|---|
| stack histogram | 8.0 % | 2.9 % | 0.20 | 0 % / 0 % | – |
| OSNet x0.25 (MSMT17, cross-domain) | 60.4 % | 34.1 % | **0.884** | **67.4 % / 53.7 %** | 89.8 % |
| Youtu ReID (Apache-2.0) | 95.5 % | 88.2 % | 0.991 | 98.3 % / 96.6 % | 99.3 % |
| CLIP-ReID (Market-trained, in-domain) | 87.7 % | 73.6 % | 0.980 | 95.4 % / 91.8 % | 98.3 % |

Same-person histogram distance across cameras: median 0.30, p90 0.43, and only 30 % of same-person pairs are
<= 0.25 — i.e. the colour histogram puts strangers in similar clothes CLOSER than the same person under
other lighting (AUC 0.20 < 0.5), matching the 0.3 lighting drift seen in Gazebo. Even the tiniest
cross-domain model (0.2 M params) separates look-alikes far better. Cross-domain check on MSMT17: see E4b.
Throughput (onnxruntime CUDA FP32, batch 16–32, under load): OSNet x0.25 225 crops/s, Youtu 70 crops/s,
CLIP-ReID 37 crops/s (TensorRT FP16 latency: see E6).

## E4b. Cross-domain check on MSMT17, and NVIDIA ReIdentificationNet

Same script with `--msmt17-ids 600`: MSMT17 test split (research use only; 15 cameras, indoor/outdoor,
morning/noon/afternoon lighting), the queries and gallery of 600 random test identities: 2,239 queries vs
15,595 gallery crops; 59,315 same-person (other camera) pairs and 40,075 look-alike pairs (histogram <= 0.25).
A 600-identity gallery is easier than the full benchmark, so absolute numbers are not comparable to
published full-MSMT17 scores; the comparison between methods is what matters.

| method | trained on | relation to MSMT17 | Rank-1 | mAP | look-alike AUC | look-alikes rejected at 90 % / 95 % kept |
|---|---|---|---|---|---|---|
| stack histogram | – | – | 3.3 % | 1.2 % | 0.06 | 0 % / 0 % |
| NVIDIA ReIdentificationNet R50 | Market-1501 + AI City (NGC deployable_v1.2) | **cross-domain** | 11.5 % | 4.6 % | **0.45** | 5.9 % / 2.6 % |
| CLIP-ReID ViT-B/16 | Market-1501 | **cross-domain** | 40.4 % | 17.7 % | **0.735** | 35.9 % / 22.8 % |
| Youtu ReID | not stated | unknown (possibly in-domain) | 88.9 % | 72.7 % | 0.967 | 92.2 % / 84.3 % |
| OSNet x0.25 | MSMT17 "combineall" (incl. test IDs) | **in-domain, contaminated** | 94.1 % | 81.6 % | 0.986 | 96.7 % / 92.7 % |

NVIDIA ReIdentificationNet on Market-1501 itself (in-domain, same harness): Rank-1 91.5 %, mAP 80.0 %,
look-alike AUC 0.985, 96.8 % / 93.6 % rejected — so the preprocessing is right (RGB, ImageNet
normalisation, 256x128; DeepStream's net-scale-factor 1/57.6 is equivalent) and the MSMT17 collapse is real.

Same-person histogram distance across MSMT17 cameras: median 0.41, p90 0.61; only 10 % of same-person
pairs are <= 0.25.

=> Cross-domain, a supervised re-ID model can collapse to chance on look-alikes (NVIDIA: 80 % mAP in-domain,
4.6 % out of domain; AUC 0.45). The genuinely cross-domain results are OSNet x0.25 MSMT17->Market (AUC 0.88)
and CLIP-ReID Market->MSMT17 (AUC 0.74). MSMT17 (many cameras, strong lighting changes) is harsher than a
single drone camera within one flight, but the lesson stands: choose the model on cross-domain tests and on
Track Fly's own footage, prefer domain-generalising training (multi-source, IBN/AIN, CLIP-based), and
expect to adapt online (target-vs-others classifier) rather than trust leaderboard numbers.

## E5. The lab's VLM as an identity verifier (Molmo2-ER on the shared vLLM server)

Script `scripts/experiments/vlm_identity_check.py`. 60 same-person (cross-camera) and 60 look-alike pairs
(different people, histogram <= 0.25) from Market-1501, shown side by side (128x256 each), closed question
"Are they the same person (same individual, not just similar clothes)? Answer yes or no.", temperature 0,
strictly sequential at <= 1 request/s (the server is shared).

| | says "yes" | says "no" |
|---|---|---|
| same person | 78.3 % (correct) | 21.7 % |
| look-alike | 10.0 % (false accept) | 90.0 % (correct) |

Latency 0.83 s p50 / 1.87 s p90 per request. => Molmo2-ER is a usable but not decisive verifier: at
roughly one tenth false accepts it rejects similar to a small re-ID model at that operating point, but
~100x slower and with 22 % false rejects. Fits as a ~1 Hz advisory vote at re-acquisition time, never as
the only gate. (n = 60 per class: ±~8–10 percentage points.)

## E6. TensorRT FP16 latency on this Orin (trtexec, shared GPU, other jobs running)

| model | batch | median | p95 |
|---|---|---|---|
| RTMPose-s (256x192) | 1 | 1.43 ms | 5.15 ms |
| RTMPose-m (256x192) | 1 | 2.19 ms | 6.95 ms |
| NVIDIA ReIdentificationNet ResNet50 (256x128) | 1 | 1.41 ms | 5.27 ms |
| NVIDIA ReIdentificationNet ResNet50 | 8 | 7.73 ms | 13.40 ms |
| OSNet x0.25 (static batch 16) | 16 | 5.26 ms | 11.60 ms |
| Youtu ReID | 1 | 4.00 ms | 8.66 ms |
| Youtu ReID | 8 | 15.01 ms | 24.27 ms |
| CLIP-ReID ViT-B/16 | 1 | 10.43 ms | 19.65 ms |
| CLIP-ReID ViT-B/16 | 8 | 24.65 ms | 31.96 ms |
| YOLOv8n (the stack's engine, 640) | 1 | 3.45 ms | 10.59 ms |

trtexec times are GPU execution plus copies; the stack's own detector call (with Python pre/post and
synchronisation) measured 14.5 ms p50 under load on 8 Nov. Load average 8–15 during these runs.

## Coordinator notes for the report (facts checked in the repository)

- The Gazebo "shadow drive" runs (evasion/spiral, the 17–41 % HOLD on the spiral) use the shadow follower's
  OWN planner (`planner.py` `plan_follow`, 2-D occupancy from the LiDAR slab, "UNKNOWN still blocks current
  sight and every vehicle route"), not SUPER. SUPER is used by the separate Gazebo SUPER follower
  (`ros_gazebo_follow.py`), which already has a `free_ray_input` option (`run_gazebo_perception.py
  --free-rays`, raw-ray relay). The shadow follower has no free-ray input yet. So the research finding
  "SUPER keeps an exploratory trajectory through unknown space plus a known-free backup" is a design to
  ADOPT in the shadow planner, not something our SUPER patch removed.
- The gate (`shadow_gate.py`) already has a keep-out RETREAT state when the person is inside the keep-out
  while a target exists, and the Gazebo launcher has `--keepout-retreat`; the gap is NO_TARGET (lost) hover,
  where the proposal is zero.
- With a pose gate refusing the feet cue, the occluded box would be handled like a box whose bottom is cut by
  the image edge (feet and apparent-height cues dropped; head height + width + LiDAR remain). The 8 Nov Monte
  Carlo error for that case is 8–10 % median / 18–22 % p90, instead of the currently accepted +24 % to +52 %
  bias. (Inference from existing measurements; the gate itself is not implemented.)
- The event-driven options are implemented and opt-in (`publish_on_measurement`, `control_on_target`,
  `--event-driven`); defaults unchanged; 964 tracker/shadow/actuation/gazebo tests pass.
- The lab's vLLM server on this Jetson serves Molmo2-ER (FP8) on 127.0.0.1:8092 (another project's service).

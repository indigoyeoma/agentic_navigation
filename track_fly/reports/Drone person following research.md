# Jetson experiments reshape Track Fly's research roadmap

Track Fly's four biggest weaknesses each have a cheap fix that has now been measured on this Jetson AGX Orin. Those weaknesses are bystanders in similar clothes taking over the target, legs hidden behind an object being read as feet, timer waits that add latency, and far-away people the detector misses. Several popular alternatives should be avoided: end-to-end vision-language-action (VLA) controllers, SAM2-class trackers, and monocular metric depth used as a range sensor. On Market-1501, the stack's colour histogram finds the right person first only **8%** of the time, while a 0.2 M-parameter OSNet that never saw Market reaches **60%**. A learned embedding costs **1.4 ms** at batch 1 in TensorRT on this loaded GPU. But the model must be chosen on cross-domain evidence: NVIDIA's ReIdentificationNet scores **80% mAP** on Market-1501, which it was trained on, and collapses to **4.6% mAP**, no better than chance at separating look-alikes, on MSMT17. YOLOv8n never extends a box behind an occluder. A 2 ms RTMPose ankle check catches **95–99%** of hidden-leg cases and wrongly refuses only **1.5%** of walking pedestrians whose feet are visible. That should turn today's accepted +24% to +52% range error into the 8–10% median error the stack already has when the feet are out of frame. The event-driven tracker and follower are already written as an option. In Gazebo they cut camera-to-command latency from about **165 ms to 96 ms** at the median. A second, zoomed detector pass around the tracker's prediction raises recall at the confirmation threshold for a person 35 px tall (about 29 m away) from **10% to 48–60%**. The lab's resident vision-language model (VLM), Molmo2-ER, wrongly accepted **10%** of look-alikes at **0.83 s** per query. That makes it a useful slow vote at re-acquisition and nothing more, which matches the literature: every VLA that follows people well runs on an offboard GPU or only in simulation. The roadmap therefore starts with a real recording of volunteers, the pose gate, a learned re-ID likelihood inside a motion-based gate, smoothing on top of the event-driven loop, and sensor calibration. All of it runs in shadow mode, and licence constraints are listed with each step. Any live commanding stays future work that needs explicit approval.

## Six on-device experiments replaced four guesses with measurements

On 8 November the coordinating session ran six experiments on the Track Fly Jetson. It is an AGX Orin with 32 GB, JetPack 6.2 and the 50 W mode, shared with another project and a vLLM server running Molmo2-ER. The load average was 11–25, so **every latency below was measured under load**. No experiment commanded the drone; the closed-loop runs were Gazebo simulation only ([on-device experiments](../research_notes/Drone%20person%20following%20research/experiments_on_device.md)). These results are the primary evidence in this report. Where they disagree with the literature or the earlier research notes, they take precedence.

| | What was tested | Headline result | Consequence |
|---|---|---|---|
| E1 hidden legs | YOLOv8n box and an RTMPose ankle check under pasted occluders (750 RefCOCO people, 1,500 Market-1501 pedestrians) | Box reaches the feet in **0.1–0.4%** of hidden-leg cases. The ankle rule catches **99.1% / 94.9%** (legs hidden from hips / knees) with **1.5%** false refusals | Gate the feet cue on keypoints |
| E2 event-driven loop | Tracker publishes on every measurement; follower runs on every fresh estimate (Gazebo, 8 alternating runs) | Camera→command **96 vs 160–170 ms** at p50 and **127 vs 216–218 ms** at p90 | Make it the default and add smoothing |
| E3 zoomed pass | Second YOLOv8n pass on a 2× or 3× crop around a noisy prediction (1,975 RefCOCO people shrunk to 60/35/24 px) | Recall at the confirmation threshold at 35 px goes from **9.8% to 47.6–60.0%**, for about 15 ms per extra pass | Use beyond 12 m and during re-acquisition |
| E4 re-ID | Stack histogram vs four ONNX embeddings on the Market-1501 test split | Rank-1 over the full gallery: **8.0%** (histogram) vs **60.4%** (cross-domain OSNet x0.25) | Stop using colour as the identity decider |
| E4b cross-domain | The same harness on 600 MSMT17 identities, plus NVIDIA ReIdentificationNet on both datasets | NVIDIA: **80.0%** mAP in-domain (Market) vs **4.6%** on MSMT17, look-alike AUC **0.45**; CLIP-ReID (Market-trained) keeps AUC **0.74** | Choose re-ID on cross-domain and own-footage tests |
| E5 VLM verifier | Molmo2-ER yes/no on 60 same-person and 60 look-alike pairs | Accepts **78%** of true matches and **10%** of look-alikes; **0.83 s** p50 | Advisory vote at re-acquisition only |
| E6 TensorRT | trtexec FP16 on the shared GPU | Medians: RTMPose-s **1.43 ms**, ReIdentificationNet **1.41 ms** (batch 1), OSNet x0.25 **5.26 ms** (batch 16), CLIP-ReID **10.4 ms** (batch 1) | Pose and CNN re-ID fit the 66 ms frame budget easily |

**Hidden legs (E1).** This experiment settled a question the benchmark could only model. When an occluder covers a person from the hips or knees down, YOLOv8n still detects them (**96–97%**, the same as unoccluded). But the box ends at the occluder: its median bottom sits **45%** of body height above the true feet for hip-level occluders and **25%** above for knee-level ones. The box reaches the feet in only **0.1–0.4%** of cases. So the +24% to +52% range bias from the 8 November Monte Carlo is not a pessimistic corner case. It is what the feet cue does every time legs are hidden ([benchmark rundown](../docs/benchmarks/rundown-2026-11-08.md)).

The fix is cheap and accurate. The rule is: "no ankle keypoint with score ≥ 0.3 inside the box" means do not trust the box bottom. With RTMPose-m on 1,500 walking pedestrians, it refuses the feet cue in only **1.5%** of clear views. It catches **99.1%** of legs hidden from the hips and **94.9%** of legs hidden from the knees. This beats the bar the detection research set before the run: at least 90% of occlusions flagged with no more than 5% false flags. On RefCOCO the false-refusal figure is 29.6%, but that is an upper bound, because many of those "whole" people are seated or already have hidden feet in the original photo. The simpler shape rules fail. An aspect-ratio test catches only 70% of hip-level and 37% of knee-level occlusions. One timing finding matters for deployment: onnxruntime FP32 needs **16.7 ms** for RTMPose-s, while a TensorRT FP16 engine needs **1.43 ms**. Pose must therefore run through TensorRT, just as the detector does.

**Event-driven loop (E2).** The latency fix the benchmark predicted now has a measurement. With the tracker publishing on every measurement and the follower running on every fresh estimate, the range→tracker stage fell from **69–76 ms** to **4.8 ms** at the median. Command rate rose from 18 to 23 Hz. Camera→command latency fell by about **70 ms at p50, 90 ms at p90 and 95 ms at p99**. The simulator's timers run on sim time, which runs slower than wall time under this load, so these savings are inflated. The coordinator estimates **40–80 ms** on the real vehicle.

Following quality leaned towards the event-driven arm: mean tracking **93.6% vs 89.5%**, and within 1 m of the stand-off distance **88.9% vs 75.7%**. However, there were only four runs per arm, and one timer run (e8) lost the person twice and held the stand-off only 45% of the time. The arms cannot be separated statistically. Two side effects need attention. Commanded acceleration at p95 rose by about **0.4 m/s²**, because command intervals became irregular. Zero commands while the status says FOLLOW rose from 30–32 to 47–49 per run, which scales with command rate. So the event-driven change must ship together with a smoothing stage. The option is already implemented and opt-in (`publish_on_measurement`, `control_on_target`, `--event-driven`); defaults are unchanged and the 964 related tests pass.

**Zoomed second pass (E3).** A second pass of the same engine on a crop centred on the predicted position recovers far people. At 60 px (about 17 m), recall at the 0.60 confirmation threshold goes from **43.5%** to **72–74%**. At 35 px (about 29 m) it goes from **9.8%** to **47.6%** with 2× zoom and **60.0%** with 3× zoom. At 24 px (about 43 m) it goes from **0.7%** to **38.8%** with 3× zoom. The 2× zoom tolerates a prediction error of a whole person-height. The 3× zoom collapses at 60 px when the error is that large (51.9%), because the crop becomes small relative to the error. Each extra pass costs **15.2 ms p50 / 31.4 ms p95** under load. Precision was not measured, because other people in RefCOCO are unannotated. The pass is worth running only where its output can be used: beyond the 12 m limit of image-only ranging (that is, with a LiDAR range), or to keep and recover identity at distance.

**Re-ID against histograms (E4).** The test used 3,362 queries against 19,714 gallery crops of 128×64 px, roughly a person 10–15 m from the D435i. The stack's own part-histogram feature reaches **8.0% rank-1 and 2.9% mAP**. The same person seen by another camera has a median histogram distance of **0.30**, and only **30%** of such pairs fall at or below 0.25, which is the distance at which strangers in similar clothes take over. The reported look-alike AUC of 0.20 is low partly by construction, since look-alikes were *selected* by histogram distance. The decisive facts are the full-gallery rank-1 and that drift overlap. Colour histograms put a re-lit target farther away than a similarly dressed stranger. That matches the 0.33 same-person drift already seen over one Gazebo route.

The learned embeddings were not used to select the pairs, and they separate them well. OSNet x0.25, trained only on MSMT17, scores **60.4% rank-1 / 34.1% mAP / look-alike AUC 0.884**. When 90% of true matches are kept, it rejects **67.4%** of look-alikes; the histogram rejects none. Two cross-checks make the harness credible.

- **OSNet matches its published score.** The OSNet x0.25 result is almost exactly the torchreid model zoo's published cross-domain score for that model, **59.9% / 31.0%** ([torchreid MODEL_ZOO](https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO.html)).
- **Youtu ReID looks in-domain.** The Apache-2.0 Youtu ReID baseline's **95.5% / 88.2%** coincides with FastReID's *in-domain* SBS-R50 Market figures of **95.4% / 88.2%** ([fast-reid MODEL_ZOO](https://github.com/JDAI-CV/fast-reid/blob/master/MODEL_ZOO.md)). That supports the suspicion that Youtu, whose training data is not stated, was trained on Market. Its score should not be read as evidence of generalisation, and neither should that of the Market-trained CLIP-ReID (87.7% / 73.6%).

**VLM verifier (E5).** Molmo2-ER compared pairs shown side by side, answering at temperature 0 and at no more than one request per second on the shared server. It said "yes" to **78.3%** of same-person pairs and **10.0%** of look-alikes, with a latency of **0.83 s p50 / 1.87 s p90**. With 60 pairs per class, these rates are uncertain by about ±8–10 points. Its operating point is in the range of the tiny cross-domain OSNet. It is clearly worse than the in-domain embeddings, which accept only 2–5% of look-alikes while keeping 90% of true matches, though E4b shows those in-domain figures overstate what a model achieves on new data. It is also roughly a hundred times slower, and it rejects one true match in five.

**TensorRT on the shared GPU (E6).** Models that look tiny on paper still fit the budget under contention. RTMPose-s runs at 1.43 ms and RTMPose-m at 2.19 ms. NVIDIA's ReIdentificationNet ResNet50 runs at 1.41 ms at batch 1 and 7.73 ms at batch 8. OSNet x0.25 runs at 5.26 ms for a static batch of 16. Youtu ReID takes 4.0 ms (batch 1) and 15.0 ms (batch 8); the ViT-B CLIP-ReID takes 10.4 ms and 24.7 ms. The stack's own YOLOv8n engine runs at 3.45 ms in trtexec, against the 14.5 ms the detector node measures with Python pre/post-processing and synchronisation. The p95 values are **2–4× the medians**, and 3–4× for the single-crop engines (for example 5.15 ms for RTMPose-s). That is the signature of time-slicing the GPU with vLLM, and it is why tail latency, not the median, is the systems risk.

**Cross-domain check (E4b).** The same harness ran on 600 randomly chosen MSMT17 test identities: 2,239 queries against 15,595 gallery crops, 15 cameras, indoor and outdoor, morning to afternoon light. A 600-identity gallery is easier than the full benchmark, so only the comparison between methods matters. Each model's relation to MSMT17 decides how its score can be read:

| Method | Trained on | Relation to MSMT17 | Rank-1 / mAP | Look-alike AUC | Look-alikes rejected at 90% of true matches kept |
|---|---|---|---|---|---|
| Stack histogram | – | – | 3.3% / 1.2% | 0.06 | 0% |
| NVIDIA ReIdentificationNet | Market-1501 + AI City | cross-domain | 11.5% / 4.6% | **0.45** | 5.9% |
| CLIP-ReID ViT-B/16 | Market-1501 | cross-domain | 40.4% / 17.7% | **0.74** | 35.9% |
| Youtu ReID | not stated | unknown | 88.9% / 72.7% | 0.97 | 92.2% |
| OSNet x0.25 | MSMT17 incl. test identities | in-domain (contaminated) | 94.1% / 81.6% | 0.99 | 96.7% |

On Market-1501, which it was trained on, the same NVIDIA model scores **91.5% rank-1 / 80.0% mAP** and rejects 96.8% of look-alikes in this harness. That rules out a preprocessing error and shows a real collapse out of domain, the pattern the January 2026 generalisation study reported for supervised CNNs. The only clean cross-domain numbers are OSNet x0.25 from MSMT17 to Market (AUC 0.88) and CLIP-ReID from Market to MSMT17 (AUC 0.74). On MSMT17 the colour histogram is worse still: the same person's median distance across cameras is 0.41, and only 10% of such pairs fall at or below 0.25. MSMT17 is harsher than one drone camera within one flight, but the lesson is direct. A re-ID model must be chosen on cross-domain tests and on Track Fly's own footage, should come from domain-generalising training (multi-source data, IBN/AIN layers, or CLIP-based), and should be adapted online to the target rather than trusted from a leaderboard ([on-device experiments](../research_notes/Drone%20person%20following%20research/experiments_on_device.md)).

## Colour histograms cannot hold identity; embeddings plus motion gates can

Colour fails here for a structural reason, not because of tuning. Lighting drift of the same person (about 0.3) exceeds the distance between strangers in similar clothes (≤0.25), so no threshold can work. The benchmark shows the result: **24–39%** takeovers when a similarly dressed bystander crosses the hidden target, and **55–90%** adoption of a look-alike who enters the lost-person search area. Differently dressed bystanders never took over in 646 trials ([benchmark rundown](../docs/benchmarks/rundown-2026-11-08.md)).

A learned embedding is necessary, but the literature warns it is not sufficient on its own. In multi-object tracking (MOT) benchmarks, re-ID adds little: **+0.54 IDF1** in BoT-SORT ([BoT-SORT](https://arxiv.org/html/2206.14651v2)) and **+2.9** in Deep OC-SORT. On DanceTrack, where dancers wear near-identical outfits, plain appearance added **under 1 IDF1**. Confidence-gated, discriminativeness-weighted appearance added **about 6.6** ([Deep OC-SORT](https://arxiv.org/html/2302.11813)). Robot person-following does no better on its hardest public benchmark. On TPT-Bench, the best system reaches only **66–68% F-score**, and in one case a distractor scored **0.57** while the true target was absent ([TPT-Bench](https://arxiv.org/html/2505.07446v2)). That is the published twin of Track Fly's lost-search adoption problem. What does work is an online target-vs-others classifier. OCLReID raised success on a corridor sequence with visually similar distractors from **20.2% to 94.9%** ([OCLReID](https://arxiv.org/html/2309.11727v2)).

Three things follow for the design.

**Motion and position gate appearance, never the reverse.** Appearance should only confirm a candidate that is already plausible given the predicted position and range. BoT-SORT's rule is a useful template: appearance counts only when the cosine distance is below 0.25 *and* the box overlap (IoU) distance is below 0.5, and the two costs are fused by taking the minimum ([BoT-SORT](https://arxiv.org/html/2206.14651v2)). The appearance model should be updated only from confident, unoccluded crops, with a confidence-scaled moving average (Deep OC-SORT uses a base weight of 0.95). It should be frozen whenever a distractor is close, the way TrackVLA++'s identity memory freezes when the target is not confidently visible ([TrackVLA++](https://arxiv.org/html/2510.07134v1)). A small gallery of exemplars binned by view angle and range handles the pitch and scale changes within a flight. Work on aerial re-ID finds that altitude and view-angle metadata matter more than camera identity ([GeoReID](https://arxiv.org/pdf/2601.21405v1)).

**Re-acquisition needs its own, stricter rule.** This is the single largest lever on the 55–90% figure, and it is mostly logic. A candidate should be accepted after a loss only if it satisfies all of the following:

- it entered from a place and at a time consistent with the map-aware prediction;
- its metric height (from LiDAR range and box geometry) matches the target's;
- its embedding distance is below a threshold set for a low false-accept rate;
- it beats an explicit "target not present" hypothesis.

Height is an old, cheap cue. Koide and Miura's colour + height + gait identifier stayed robust under severe illumination change ([Koide & Miura](https://rd.springer.com/chapter/10.1007%252F978-3-030-01370-7_15)). A ridge-regression classifier on frozen embeddings, seeded in the first seconds after selection with the target as positives and the other people in view as negatives, needs only numpy. Full online fine-tuning of the backbone, as in OCLReID, needs PyTorch on the device and would compete with vLLM for the GPU, so it is out for now.

**Pick the model on cross-domain evidence, and keep licences in view.**

- **NVIDIA ReIdentificationNet ResNet50** looked like the lowest-friction candidate. It ships as plain ONNX, is marked "ready for commercial use", reports **91–94% Market mAP**, and runs at 1.41 ms here ([NGC model card](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tao/models/reidentificationnet)). E4b disqualifies it as-is: 80% mAP on Market but 4.6% on MSMT17, with look-alike separation at chance. It could only return after fine-tuning on data like Track Fly's, which TAO supports on a discrete GPU, not on the Jetson.
- **OSNet** has already shown cross-domain separation here. The AIN variant generalises best among the tiny models (**70.1% / 43.3%** MSMT17→Market) ([torchreid MODEL_ZOO](https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO.html)). However, the torchreid weights carry no stated licence, and they were trained on MSMT17, which is distributed by request for research.
- **A January 2026 generalisation study** reports supervised CNN embeddings collapsing far out of domain: OSNet 83.6% mAP on Market but 3.4% on MSMT17 in one setting. The paper is internally inconsistent in places ([Person Re-ID in 2025](https://arxiv.org/html/2601.20598v1)). E4b reproduced that collapse on this harness with the NVIDIA model.
- **The same study** finds zero-shot generic embeddings (CLIP, DINOv2, SigLIP) nearly useless at **0.1–15% mAP**, so they are not a shortcut.
- **Licence traps to avoid.** KPR, the best occlusion-robust re-ID, is under the non-OSI Hippocratic HL3 licence ([KPR](https://github.com/VlSomers/keypoint_promptable_reidentification)). BoxMOT is AGPL-3.0, so use it at most as an offline export tool ([boxmot](https://github.com/mikel-brostrom/boxmot)). Market-1501 is research-only ([Market-1501 mirror](https://huggingface.co/datasets/Lekim89/market1501)).
- **Not worth pursuing.** Faces, gait and clothes-changing re-ID add little from a rear, elevated, single-session view.
- **Gazebo cannot measure the gain.** If the simulated look-alikes share the target's mesh and texture, no appearance model can separate them. The benefit of deep re-ID must be measured on real crops.

## A zoomed second pass and a 2 ms pose check beat a bigger detector

Today's detector finds **87%** of people in real photos. Recall falls to **68%** at about 17 m and **31%** at about 29 m, and a head-and-shoulders view is found only **55%** of the time ([benchmark rundown](../docs/benchmarks/rundown-2026-11-08.md)). E3 shows that the far-person deficit is mostly a resolution and receptive-field problem. A crop guided by the tracker fixes it at the cost of one extra pass, and only when that pass is needed. The literature's alternatives cost more:

- **Full-frame tiling (SAHI)** scales with the number of tiles; altitude-aware tiling exists precisely because static tiling is expensive ([altitude-aware tiling](https://arxiv.org/abs/2511.19728)).
- **A 1280 px input** roughly quadruples the pixels. Even a DETR-S at 1280 px takes 13 ms in FP32 on an *idle* AGX Orin ([FlyPose](https://arxiv.org/html/2601.05747v2)).

The D435i's 640×480 colour stream also limits what any method can recover. Zooming mainly helps the network see a small person at the scale it was trained on; it does not add information.

A detector upgrade is still worth a bake-off, but the licence split shapes the choice:

- **YOLO26** (January 2026) has an NMS-free head and small-target-aware label assignment. It reaches **40.9 / 48.6 COCO AP** for n / s, and YOLO26n runs at **2.62 ms FP16 on an AGX Orin 64 GB** ([Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/); [Ultralytics Jetson guide](https://docs.ultralytics.com/guides/nvidia-jetson/)). Like the YOLOv8n Track Fly already runs, it is **AGPL-3.0**.
- **Apache-2.0 alternatives** exist at similar cost: D-FINE N/S at 42.8/48.5 AP ([D-FINE](https://github.com/Peterande/D-FINE)), DEIM-D-FINE N/S at 43.0/49.0 ([DEIM](https://github.com/ShihuaHuang95/DEIM)), and RF-DETR Nano/Small at 48.4/53.0 at their native 384/512 inputs ([RF-DETR](https://github.com/roboflow/rf-detr)). Switching to one of them would remove an AGPL obligation from the stack.
- **Caveats on the alternatives.** D-FINE's Objects365 checkpoints are explicitly not to be assumed commercially cleared. RF-DETR's smallest and largest sizes use a different licence (PML 1.0).
- **Avoid DEIMv2 on this TensorRT version.** It warns that TensorRT older than 10.6 can produce incorrect FP16 outputs ([DEIMv2](https://github.com/Intellindust-AI-Lab/DEIMv2)), and this Jetson runs TensorRT 10.3. Any detector with a DINOv2/v3 ViT backbone needs an FP16-vs-FP32 output check before it is trusted.
- **No published Jetson latencies exist for these DETRs**, so the bake-off must measure them on height buckets and partial views.

The current detector can also be made cheaper:

- **CPU pre/post-processing.** Of its 14.5 ms under load, **4.1 ms** is CPU preprocessing and decoding on a CPU capped at 1.5 GHz. An NMS-free or in-engine NMS head, letterboxing on the GPU, CUDA graphs and pinned buffers attack that directly.
- **INT8 quantisation** is nearly free in accuracy if calibrated well. On YOLOv7, TensorRT's built-in entropy calibrator lost **5.5 mAP** where quantisation-aware training lost 0.1 ([NVIDIA yolov7_qat](https://github.com/NVIDIA-AI-IOT/yolo_deepstream/tree/main/yolov7_qat)). But it gains little for a nano model: YOLO26n goes from 2.62 to 2.30 ms.
- **The DLA** is the one hardware path vLLM does not share. A YOLOv5 ran at **410 FPS INT8 on one DLA core** ([NVIDIA cuDLA blog](https://developer.nvidia.com/blog/deploying-yolov5-on-nvidia-jetson-orin-with-cudla-quantization-aware-training-to-inference/)). However, layers that fall back to the GPU destroy the benefit: one forum test measured 44 FPS with fallback vs 105 FPS GPU-only ([NVIDIA forum](https://forums.developer.nvidia.com/t/dla-performance/302939)). It deserves a time-boxed trial, not a commitment.

**Fine-tuning on aerial data** helps less than it seems. FlyPose roughly doubled aerial person AP with drone datasets, but COCO-person accuracy collapsed from **60.75 to 21.28** until COCO people were mixed back in, which restored 61.39 ([FlyPose](https://arxiv.org/html/2601.05747v2)). Track Fly follows people at 3–15 m from an oblique, low viewpoint that looks more like COCO than like VisDrone. Fine-tuning without that mix would hurt the main use case.

**Single-object trackers** add little to a stack whose belief tracker already holds people to **3–10 cm median** error in Gazebo. Small ViT trackers built for UAVs are the only ones that fit on the Jetson:

- **HiT** (MIT licence, ONNX export) runs at 75–145 FPS on an unspecified "Jetson AGX" ([HiT](https://github.com/kangben258/HiT)).
- **ORTrack** runs at 38 FPS on an AGX Xavier ([ORTrack](https://arxiv.org/html/2504.09228v1)).

Both search a local window and drift onto the occluder during full occlusion, so they can only bridge short detector dropouts. SAM2-family trackers handle occlusion best: SAMURAI reaches **74.2 LaSOT AUC** ([SAMURAI](https://arxiv.org/html/2411.11922)). But SAM 2 runs at about **2 FPS** on an AGX Orin ([NVIDIA forum](https://forums.developer.nvidia.com/t/sam2-segmentation-on-jetson-agx-orin/325069)), which rules it out.

## Hidden legs fool two range cues at once, and calibration is the next limit

E1 explains *why* the hidden-legs error passed every consistency check, once combined with a derivation from the ranging research. Take a level camera at height h, a person of true height H, and a visible box bottom z_b above the ground. The feet cue then gives d·h/(h−z_b), and the apparent-height cue gives d·H/(H−z_b). Track Fly's default flight height is 1.7 m, and its height prior is 1.70 m, so h ≈ H. In that case the two cues are **algebraically identical for any occlusion height**. Their agreement *raises* the fusion's confidence in an answer that is 24–52% too far, and the head-height cue is singular because the head sits near the horizon.

The pose gate breaks this trap from the image side. With the feet and apparent-height cues dropped, an occluded box is handled like a box cut by the image edge: head height, width and LiDAR remain. The coordinator's inference from existing measurements puts that case at **8–10% median and 18–22% p90** error instead of the current bias. The gate itself is not yet implemented ([on-device experiments](../research_notes/Drone%20person%20following%20research/experiments_on_device.md)). Flying at 2.5–3 m, or tilting the camera down 10–15°, breaks the trap from the geometry side, as the benchmark already recommends. At h = 3 m the same occlusion gives about +29% from the feet cue and +67% from the height cue (derived), so a disagreement test becomes informative. The feet also come into view closer than the 4.3 m they need today. The width cue needs its own guard: a pillar that hides half a person narrows the box without touching the image edge, and this produced errors of **125%** in Gazebo.

Several independent occlusion checks exist beyond pose:

- **LiDAR returns:** compare those in the bottom strip of the box with those on the torso.
- **D435i depth:** the same comparison inside about 6 m.
- **Monocular depth ordering:** this works without metric scale. Disagreement between box height and monocular depth detects occlusion with **AUC 0.909** on KITTI heavy occlusion ([Occlusion for Free](https://neurips.cc/virtual/2026/162752)).

Once the feet cue is honest, **calibration becomes the limit**. At 8 m, range error grows from **1.8% median with perfect tilt to 4.2% at 1° and 8.3% at 2°** ([benchmark rundown](../docs/benchmarks/rundown-2026-11-08.md)). The camera mount is still a placeholder. In the console recording `test_1` the MID-360 was **upside down (roll −179.5°)**, which `vehicle_mounts.yaml` does not declare. If the airframe matches, the map places the ground above the sensor ([console integration notes](../docs/console-integration.md)). Two calibration tools fit:

- **Koide's target-less camera–LiDAR toolbox** reached **0.58°** rotation error from a single shot and **0.13°** from multiple shots with a Livox and a pinhole camera ([Koide et al.](https://arxiv.org/html/2302.05094)). It can run on recorded bags.
- **FAST-Calib** is target-based, validated on the MID-360, and finishes in under 0.7 s with residuals under 6.5 mm ([FAST-Calib](https://arxiv.org/html/2507.17210v1)).

Once the extrinsics are known, a per-frame plane fit to the LiDAR ground gives camera pitch and height relative to the *local* ground, including slopes, which IMU gravity cannot provide. The MID-360's range noise is ≤2 cm at 10 m ([Livox specs](https://www.livoxtech.com/mid-360/specs)).

The next accuracy step is **person-specific scale**, not bigger models. While LiDAR or a verified feet cue is trustworthy, the tracker can learn each person's height. Koide's monocular tracker kept height as a filter state ([Koide person following](https://staff.aist.go.jp/k.koide/assets/projects/person_following/index.html)). Learned per-person joint heights gave **0.08–0.11 m** localisation error on a D435i robot, against 0.22–0.57 m for MiDaS depth ([RPF under partial occlusion](https://ar5iv.labs.arxiv.org/html/2302.02121)). A geometric four-joint model scored **0.178 m**, against **0.571 m for Depth Anything** and 0.493 m for Multi-HMR at 1.24 s per frame ([Monocular person localisation](https://arxiv.org/html/2503.02916v2)). A learned height fixes the 1.2 m child placed 33% too close. It also shrinks the adult height-prior floor, which MonoLoco puts at about 3–5% of distance ([MonoLoco](https://arxiv.org/pdf/1906.06059)).

LiDAR remains the best range source. Camera plus LiDAR reaches **6.5 cm median** in Gazebo. A rough uniform-density estimate gives only about two dozen MID-360 points on a person at 10 m, enough for range but thin for LiDAR-only classification. Two refinements matter more than a learned 3-D detector:

- **Prefer the cluster consistent with the prediction, not the nearest one.** The nearest cluster is often the occluder, which is the feet cue's failure mode in another form.
- **Deskew and timestamp-align the points before projecting them.**

The D435i's own depth is rated ≤2% at 2 m ([Intel support](https://intel.com/content/www/us/en/support/articles/000030916.html)). On a UAV it was accurate from 0.4 to 4 m ([EKF UAV following](https://arxiv.org/html/2602.20958)), exactly the band where the feet leave the colour frame. That stream belongs to the lab console, so enabling it needs the console owner's agreement.

Monocular metric depth and human-mesh recovery should stay out of the range path:

- **Scene accuracy is too low.** Zero-shot models reach 5–18% relative error on street-level benchmarks, and metric scale breaks down from aerial altitudes. On UAVScenes, Depth Anything V2-L has an AbsRel of 1.5 ([UAVScenes](https://arxiv.org/html/2507.22412)).
- **Many have restrictive licences.** UniDepthV2 is CC BY-NC ([UniDepth](https://github.com/lpiccinelli-eth/UniDepth)), as are Depth Anything V2 Base/Large ([Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2)). NLF is research-only ([NLF](https://arxiv.org/html/2407.07532v2)).
- **The one acceptable role is ordering.** A small Apache-2.0 model (Depth Anything V2-Small or DA3-Small) at 2–5 Hz on the person crop can serve as an occlusion-ordering cue. A ViT-S model runs at about 12 ms in TensorRT FP16 on an AGX Orin with JetPack 6.2 ([MDE-VIO](https://arxiv.org/html/2602.11323v2)).

## Open-space stalls come from the shadow planner's own unknown-space rule

On the evasion course, Track Fly already performs in the range academic planners report in clutter: **98%** tracked, person within 5° of the camera axis 90% of the time, and the 5 m stand-off held within 1 m 89% of the time. For comparison, Eva-Tracker (ICRA 2026) reports a **4.36% occlusion rate and 6.75% failure rate** in a cluttered simulation ([Eva-Tracker](https://arxiv.org/html/2602.12549)). HKU MARS's Swarm-Tracker keeps **99.7%** full visibility in a forest simulation ([Swarm-Tracker](https://arxiv.org/html/2512.01280v2)). The setups differ, so this is a sanity check, not a ranking. The weaknesses lie elsewhere: open space, smoothness, and behaviour after a loss. On the 51 m spiral, only **62%** of the time was tracked, two of four runs lost the person for good, and the follower held position **17–41%** of the time ([benchmark rundown](../docs/benchmarks/rundown-2026-11-08.md)).

The repository shows where those holds come from. The Gazebo "shadow drive" runs use the shadow follower's **own planner**, `planner.py`'s `plan_follow`, on a 2-D occupancy grid built from a slab of the LiDAR cloud. In it, **UNKNOWN cells block current sight and every vehicle route**. The existing flags that relax sight checks apply "only to predicted targets and never to the vehicle route" ([planner.py](../src/track_fly/track_fly/planner.py)). SUPER is not involved in these runs; it drives a separate Gazebo follower. That follower already accepts verified free-ray input, where intensity −1 marks a confirmed clear ray endpoint ([ROG free-ray contract](../docs/super-rog-free-rays.md)). The shadow follower has no free-ray input yet.

The literature's answer is a design to **adopt in the shadow planner**. It is not a SUPER behaviour the project patched away. On each cycle, SUPER plans an exploratory trajectory through known-free *and* unknown space, plus a backup trajectory that stays inside known-free space. That pairing is the basis of its reported **35.9× lower failure rate** ([HKUST portal](https://researchportal.hkust.edu.hk/en/publications/safety-assured-high-speed-navigation-for-mavs/)). FASTER (BSD-3) used the same split earlier ([FASTER](https://github.com/mit-acl/faster)). In an open field, a returns-only map has little observed-free space at flight altitude, because the beams that would observe it return nothing. Three changes follow:

- **Allow proposed routes into unknown space** only when a known-free stopping backup exists.
- **Add elevation-gated, short-range free rays** (8–15 m, well inside the MID-360's 40 m range at 10% reflectivity).
- **Probe the failure modes deliberately.** Test on a thin-pole and dark-obstacle course, because free-ray assumptions fail on low-reflectivity objects, glass and wires.

With two permanent losses in four runs, the spiral cannot separate design arms. Each arm needs at least ten seeds and confidence intervals. Clearance should be measured from the airframe hull, since one run passed **0.14 m** from a pillar.

**Prediction should drive the viewpoint.** In one 110 s run, the proposal dropped to zero 25 times. Ten of those were deliberate braking on arrival, and the rest were single-cycle holds. Fielded aerial trackers use a constant-velocity model checked against obstacles, with collision-free motion primitives as the fallback (Elastic-Tracker, Swarm-Tracker), or a smooth curve fitted over about 1 s (Eva-Tracker). Errors concentrate at sudden turns, which motivates intention-aware models ([Intention-aware planner](https://arxiv.org/abs/2309.08854)). Aiming at the person's predicted position 1–2 s ahead, with a constant-velocity / constant-turn / stop mixture, removes "arrive then stop". The same prediction seeds the search after a loss.

Published planners handle only short losses. Eva-Tracker keeps generating viewpoints from predicted positions but states that recovery fails during prolonged occlusion. Commercial followers add an external cue, such as Skydio 2's phone GPS and beacon ([Digital Camera World](https://www.digitalcameraworld.com/news/skydio-2-drone-sets-off-to-rewrite-the-rules-for-aerial-photography)). A staged search is the sensible default:

1. Coast along the predicted track.
2. Search probabilistically from a reachable-set cloud.
3. Climb and yaw-scan.
4. Hold.

No published standard for re-acquisition success exists, so Gazebo must supply the numbers.

**Command smoothing matters even in shadow mode.** The displayed proposal should match what the flight controller would actually fly. ArduCopter 4.5 shapes Guided-mode velocity with a horizontal jerk limit (`PSC_JERK_XY`) of 5 m/s³ and an acceleration limit (`WPNAV_ACCEL`) of 2.5 m/s² ([ArduCopter 4.5 source](https://github.com/ArduPilot/ardupilot/blob/Copter-4.5/libraries/AC_AttitudeControl/AC_PosControl.cpp)). An "instant" stop from 1.2 m/s therefore really takes about **1 s and 0.6 m** (derived). Two changes close the gap without touching the vehicle:

- **Hold or decay the last command** for 3–5 cycles instead of emitting single-cycle zeros.
- **Pass proposals through a jerk-limited generator** whose limits sit inside ArduCopter's. Ruckig (MIT) is one such generator ([Ruckig](https://github.com/pantor/ruckig)).

E2's higher acceleration peaks make this a companion to the event-driven change.

**One safety gap is concrete.** The gate already has a RETREAT state for a person inside the keep-out zone while a target exists. But in the NO_TARGET hover after a loss, the proposal is zero. Twice, a scripted person walked to within **0.3–0.5 m** of the hovering rig. The MID-360 sees 360°, so a human-sized cluster closing inside the keep-out zone plus a margin can trigger a retreat proposal in that state too. Proxemics studies support about 2 m as a design distance ([Wojciechowska et al.](https://apps4cloud.bgu.ac.il/cauchard/papers/wojciechowska_HRI19.pdf)).

**Live commanding is future work and needs explicit approval.** That covers streaming setpoints through MAVROS, even in ArduPilot SITL, as well as bench tests with the real flight controller and field trials. When such work is approved, the research points to the following settings:

- **Shorter guided timeout.** Set `GUID_TIMEOUT` to 0.5–1 s instead of the 3 s default, during which a frozen companion would leave the X6 drifting about 3.6 m at 1.2 m/s ([ArduPilot Guided commands](https://ardupilot.org/dev/docs/copter-commands-in-guided-mode.html)).
- **Fence and watchdog.** Keep a geofence and run a watchdog on the companion computer.
- **Velocity setpoints.** Send velocity-plus-acceleration setpoints, because only the velocity path passes through ArduCopter's AC_Avoid limiter in 4.5 ([mode_guided.cpp](https://github.com/ArduPilot/ardupilot/blob/Copter-4.5/ArduCopter/mode_guided.cpp)).
- **A validation ladder.** Move from shadow mode, to SITL with the full MAVROS chain, to a props-off bench test, to tethered or low-speed field trials with a safety pilot.

At **6.725 kg** ([UAV Systems International](https://uavsystemsinternational.com/products/aurelia-x6-standard)), the Aurelia X6 is not eligible for any Part 107 category that allows flight over people ([Federal Register](https://www.federalregister.gov/documents/2021/01/15/2020-28947/operation-of-small-unmanned-aircraft-systems-over-people)). Under EASA rules it would need Specific-category authorisation for close following ([EASA FAQ](https://www.easa.europa.eu/en/faq/116452)).

**Licences in the planning stack:**

- Elastic-Tracker, Swarm-Tracker and ROG-Map are GPL-3.0, and Eva-Tracker is AGPL-3.0 ([Eva-Tracker repo](https://github.com/Yue-0/Eva-Tracker)). Re-implementing their ideas avoids copyleft obligations; copying their code would not.
- SUPER declares no licence ([SUPER](https://github.com/hku-mars/SUPER)), so all rights are reserved. Ask HKU MARS before redistributing the patched version.

## Vision-language models earn a slow advisory vote, never the controls

The literature draws a sharp line. The one drone result with real-world person following and a VLM in the loop treats the model as a **pointer, not a controller**. See, Point, Fly reached **92.7%** real-world success and **10/10** on following tasks by having Gemini 2.0 Flash mark 2-D waypoints at 0.3–1 Hz, with 1.5–3 s latency. When the same VLM output actions as text, success fell to **7%** ([SPF](https://arxiv.org/html/2509.22653v1)). Embodied tracking VLAs built on 7B language models do better than earlier methods but still lose 20–30 points to distractors in simulation:

- **TrackVLA** falls from **85.1% to 57.6%** success between single-target and distracted tracking ([TrackVLA](https://arxiv.org/html/2505.23189v1)).
- **TrackVLA++** reaches only **66.5%** in the distracted setting with a single view ([TrackVLA++](https://arxiv.org/html/2510.07134v1)).

Both run on an **offboard RTX 4090** at 5–10 Hz. The only VLA found running fully onboard a drone, GRaD-Nav++, is a frozen CLIP model feeding a small policy on an Orin Nano, and it dropped from **83% in simulation to 67% in the real world** ([GRaD-Nav++](https://arxiv.org/html/2506.14009v1)). UAV-Track VLA is simulation-only ([UAV-Track VLA](https://arxiv.org/html/2604.02241)). WareFly-VLA finds that only the forward channel is reliably learnable from a single frame, and its licence is CC BY-NC-ND ([WareFly-VLA](https://arxiv.org/abs/2610.08526)). **An end-to-end VLA for person following on an Orin is not established, and Track Fly should not try to build one.**

What the resident model *can* do is measured. Molmo2-ER on the lab's vLLM server (FP8, 5.7 GiB) achieves:

- **94%** RefCOCO pointing accuracy, and 90% on people;
- **0 of 32** false points when asked about absent objects;
- a yes/no answer in about **1.0 s**, and a point in 0.73 s with one crop and a forced answer prefix ([local Molmo report](file:///home/cpsl/drone_vla/Molmo_testing/results/REPORT.md); [local server README](file:///home/cpsl/drone_vla/Molmo_testing/server/README.md)).

E5 adds the missing number: **10%** of look-alikes accepted at 0.83 s. This supports two uses:

- **Re-acquisition vote.** After a loss the drone is already holding or searching, so a 1–2 s check costs nothing, and the 55–90% adoption failure is exactly where an extra independent vote helps.
- **Language-based target selection with click confirmation.** "The person in the red jacket" is pointed at and matched to a YOLO box. With about 90% accuracy on people, roughly one selection in ten would pick the wrong person, so the operator must confirm.

Mid-track takeovers happen within a few frames at 15 Hz. A 1 Hz verifier can only catch them after the fact, so a crossing audit ranks lower.

The safe architecture has a long pedigree. PTAV pairs a fast tracker with an asynchronous verifier that corrects it only when needed ([PTAV](https://arxiv.org/pdf/1801.10496)). Figure's Helix runs a 7–9 Hz VLM above a 200 Hz policy ([Helix](https://www.figure.ai/news/helix)). CloudTrack confirms detector crops with a VLM, then hands the box to an onboard tracker; its VLM cost grows linearly with the number of candidates, at **1.5–2.2 s per object** ([CloudTrack](https://ar5iv.labs.arxiv.org/html/2409.16111)). For Track Fly the rules follow from these precedents:

- **Identity votes only.** The VLM node publishes identity votes stamped with the frame time. The follower never subscribes to them.
- **Discard stale answers.** Votes are applied to the track history at that stamp and dropped if older than 2–3 s.
- **Small, closed questions.** The VLM sees only the top one to three candidates that are already plausible from position and motion, and only closed-form questions about crops the detector proposed.
- **Two keys to adopt.** Adoption needs two consistent "yes" votes *and* agreement from geometry and re-ID.
- **"No" can only stop.** A "no" can block or demote a candidate, never redirect the drone to someone else. An abstention counts as "unknown".

**Attacks are a real risk.** An embodied-AI benchmark reports attack success above 50% across safety categories ([Annie](https://arxiv.org/html/2509.03383v1)). Adversarial patches disrupt robot actions physically ([arXiv 2411.13587](https://arxiv.org/abs/2411.13587v1)). Text on a shirt is a plausible prompt injection for any model that reads the scene. Closed questions and no action vocabulary keep that surface small.

A faster verifier is plausible but unproven on this board. NVIDIA's TensorRT Edge-LLM lists Qwen3-VL-2B at **46 ms time-to-first-token, 99 tokens/s and 4.55 GB** on an AGX Orin 64 GB ([TensorRT Edge-LLM benchmarks](https://nvidia.github.io/TensorRT-Edge-LLM/latest/user_guide/performance/performance-benchmarks.html)). Those figures used a different JetPack and memory size, so 2–5 Hz verification here is a hypothesis to test. It would also take memory from a server the lab shares. No source measures YOLO slowdown next to a co-resident VLM on Orin. E6's 2–4× tail inflation shows why a contention test must come first.

**Licences:**

- **Molmo2** is Apache 2.0 but "intended for research and educational use" ([Molmo2-4B model card](https://huggingface.co/allenai/Molmo2-4B)).
- **Moondream 3** uses the Business Source License 1.1 ([Moondream](https://moondream.ai/models)).
- **Qwen2.5-VL-3B** uses a research licence ([HF discussion](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/discussions/12)).
- **Qwen3-VL** is reportedly Apache 2.0, which needs verifying.
- **Fast open-vocabulary detectors such as YOLOE** are AGPL-3.0 ([YOLOE](https://arxiv.org/html/2503.07465v2)). They can tell clothing colours apart but not two people in the same outfit.

## Timer waits cost more than all the computation

From capture to proposal, the current stack takes about **190 ms at the median and 280 ms at p90**. About **100 ms** of that passes before Track Fly receives the frame, inside the lab console's camera driver, which ran at 94% of a core. The detector costs 14.5 ms under load. Every Python stage costs under 7 ms. Before E2, the tracker and follower timers accounted for about half of Track Fly's own share ([benchmark rundown](../docs/benchmarks/rundown-2026-11-08.md)). E2 removed most of that wait. On the real vehicle, the expected median after the change is roughly **110–150 ms** (190 ms minus the 40–80 ms saving). That meets the systems research target of **≤150 ms median / ≤200 ms p90**. A stretch goal of about 100 ms needs changes on the camera side.

**Prediction buys more than shaving milliseconds.** At a 5 m stand-off, a walker at 1.3 m/s moves 0.25 m (2.8°) during 190 ms. With constant-velocity prediction to command time, the residual error is about ½·a·τ², roughly 4 cm for 2 m/s² of acceleration (first-principles arithmetic). The ego-motion term is larger: yawing at 30°/s during 190 ms shifts the bearing 5.7° unless detections are transformed with the drone's pose *at the image timestamp*. Unmodelled vision delay is a documented cause of degraded and even unstable UAV tracking ([Humais et al.](https://arxiv.org/abs/2209.01933)). Latency-aware prediction improved UAV tracking by up to 60% in PVT++ ([PVT++](https://arxiv.org/abs/2211.11629)). The cheap rule is to stamp everything with the camera time, look up the pose at that stamp, and predict the person forward to the expected command time.

**The 100 ms camera path is typical, not anomalous.** A D435 on a Xavier NX through ROS at 15 fps measured about 121 ms on the subscriber side, according to a forum report that could not be fetched directly ([RealSense forum](https://support.realsenseai.com/hc/en-us/community/posts/51497365301011/comments/51498536570259)). The RealSense chip has no full-frame buffer, so most latency comes from host-side queueing, and the SDK's default queue holds 16 frames ([librealsense wiki](https://github.com/IntelRealSense/librealsense/wiki/Frame-Buffering-Management-in-RealSense-SDK-2.0)). Track Fly must not modify the console. It can do two things:

- **Measure the path itself.** An LED glass-to-glass test plus a minimal subscriber splits the 100 ms without trusting camera timestamps.
- **Ask the console's owner** for 30 fps colour, a 1–2 frame queue and best-effort (SENSOR_DATA) QoS.

On Track Fly's own side, the transport rules are mostly about what not to do:

- **No help from Fast DDS zero-copy for images.** A 640×480 RGB image is 921,600 bytes, more than Fast DDS's default 0.5 MB shared-memory segment. `sensor_msgs/Image` is an unbounded type, so Fast DDS data-sharing never applies ([Fast DDS docs](https://fast-dds.docs.eprosima.com/en/latest/fastdds/transport/datasharing.html)).
- **Do not add relays or switch DDS vendor.** Open Robotics says plainly not to mix nodes between ROS distributions ([ROS Discourse](https://discourse.openrobotics.org/t/incompatability-between-distributions/43747)). The Jazzy-console-to-Humble hop already does, so adding relays or changing DDS vendor would compound an unsupported setup.
- **Subscribe best-effort, depth 1.** Best-effort, depth-1 image subscriptions prevent stale frames from queueing when the GPU is contended.
- **Expect little from the usual upgrades.** A C++ port saves single-digit milliseconds. rclpy's EventsExecutor does not exist on Humble. Isaac ROS cannot accelerate a camera hop that crosses a container and distribution boundary, and PyNITROS needs a system-wide ptrace relaxation.

**GPU sharing is the structural risk.** On Jetson, GPU contexts from different processes are time-sliced, and user space has **no way to set their priority** ([GCAPS](https://arxiv.org/html/2406.05221v1)). That explains the detector slowing from 7.9 to 14.5 ms and E6's 2–4× tails. The MAXN power mode would raise CPU clocks by 47% and GPU clocks by 59% over the current 50 W mode ([Jetson Linux r36.4 power modes](https://docs.nvidia.com/jetson/archives/r36.4/DeveloperGuide/SD/PlatformPowerAndPerformance/JetsonOrinNanoSeriesJetsonOrinNxSeriesAndJetsonAgxOrinSeries.html)). But it is a system-wide change on a shared machine and must be coordinated. A real-time kernel (PREEMPT_RT) targets microsecond jitter, not these 10–100 ms bottlenecks, and one AGX Orin on JetPack 6.2 froze at boot after installing it ([NVIDIA forum](https://forums.developer.nvidia.com/t/boot-freezing-when-installing-preemptrt-on-nvme-setup-with-agx-orin-dev-kit-jetpack-6-2/323869/1)).

## Fifteen next steps, ordered by evidence, cost and safety

The order follows four rules:

1. Collect the real-world evidence everything else depends on.
2. Ship cheap fixes that already have on-device measurements.
3. Make design changes that need simulation validation.
4. Treat research bets as time-boxed.

Everything except the final row stays in shadow mode: proposals are computed and displayed, never sent.

| # | Next step | Evidence | Effort | Done when | Licence / safety |
|---|---|---|---|---|---|
| 1 | Record a real console bag with consenting volunteers: two similarly dressed people crossing and swapping; crouching; half-hidden behind a car or bench; feet out of frame; 3–30 m; LiDAR on | No real person has been through the new ranging, LiDAR-shape or identity code; Gazebo look-alikes share one mesh | 1 day | Labelled crossing, occlusion and re-entry events ready for replay | Recording only; consent and data handling for identifiable people |
| 2 | **Pose gate for the feet cue.** RTMPose-s/m TensorRT FP16 on the target crop. Refuse the feet and apparent-height cues unless an ankle ≥0.3 lies inside the box; fall back to head + width + LiDAR. Add a narrow-box guard on the width cue | E1: 99% / 95% caught, 1.5% false refusals, 1.4–2.2 ms | 1–2 days | Hidden-leg Monte Carlo rows drop from +24–52% bias to ≤10% median; confirmed on the real bag | rtmlib/RTMPose code Apache-2.0; body7 weights carry their datasets' terms |
| 3 | **Learned re-ID likelihood inside the motion gate**, with the histogram demoted to a weak cue. Choose a domain-generalising model (OSNet-AIN or IBN, multi-source weights, or a CLIP-ReID-class model if its 10 ms fits) on cross-domain and real-crop results, not on Market scores; ReIdentificationNet failed E4b. Confidence-gated EMA, view-binned gallery, updates frozen near distractors | E4: 67% of look-alikes rejected cross-domain vs 0% by the histogram; E4b: in-domain scores do not transfer; E6: 1.4–10 ms at batch 1 | 3–5 days | On real crops, look-alike takeovers and search adoptions under 5% | ReIdentificationNet stated commercial-ready; Market/MSMT17-trained weights research-only |
| 4 | **Re-acquisition rule:** prediction-consistent entry, explicit "target absent" hypothesis, re-ID at a low false-accept threshold, metric-height consistency. Optional Molmo2-ER second key (two consistent votes; can only block) | 55–90% look-alike adoption; TPT-Bench distractor at 0.57; E5 10% VLM false accepts | 2–3 days | Look-alike adoption under 10% in identity Monte Carlo and replay, with no loss in regaining the true target | VLM never in the control path |
| 5 | **Event-driven by default, plus smoothing and timestamp compensation.** Hold-last for 3–5 cycles; jerk-limited filter inside ArduCopter limits; pose at image stamp; predict to command time | E2: ~70 ms saved in sim (40–80 ms real); acceleration p95 +0.4 m/s²; ~48 zero cycles per run | 2–3 days | Real capture→proposal ≤150 ms p50 / ≤200 ms p90; no single-cycle zeros; acceleration p95 no higher than the timer arm | Ruckig MIT; proposals displayed only |
| 6 | **Calibrate.** Declare the inverted MID-360 in `vehicle_mounts.yaml`; solve camera–LiDAR extrinsics (Koide multi-shot on `test_1`, or FAST-Calib); estimate per-frame pitch and height from the LiDAR ground plane | 1° tilt → 4.2% median / 10.9% p90 at 8 m; MID-360 roll −179.5° undeclared | 2–4 days | Pitch std ≲0.3°, height std ≲3 cm; projection overlays line up | Offline on recordings |
| 7 | **Open-space policy in `planner.py`.** Allow proposed routes into UNKNOWN only with a known-free stopping backup; add free-ray input to the shadow follower | Spiral: 17–41% holds, 2 of 4 runs lost for good; SUPER/FASTER design | 1–2 weeks | ≥10 seeds per arm: spiral holds <10%, no permanent losses, hull clearance no worse on evasion and a thin-pole/dark-obstacle course | Re-implement ideas; SUPER unlicensed, ROG-Map GPL-3.0 |
| 8 | **NO_TARGET retreat proposal** when a human-sized LiDAR cluster closes inside keep-out + margin | Person reached 0.3–0.5 m of the hovering rig; RETREAT exists only with a target | 2–3 days | Gazebo approach scripts at 0.5–1.5 m/s from three directions keep ≥2 m | Proposal only |
| 9 | **Track-guided 2× zoom pass** when the predicted target is under 60 px or was missed, and LiDAR range is above 12 m or the system is re-acquiring | E3: 35 px recall at the confirmation threshold 10% → 48%; 15 ms only when triggered | 2–3 days | Real-bag recall gain at 15–30 m with no new false confirmations | — |
| 10 | **Predicted moving viewpoints and staged search.** Constant-velocity / constant-turn / stop mixture over 1–2 s, obstacle-checked; coast → probabilistic search → climb and yaw-scan → hold | 25 drops to zero per 110 s; published trackers' predictors | 1–2 weeks | Fewer zero cycles, lower RMS jerk, faster re-acquisition in scripted turns and occlusions | Simulation only |
| 11 | **Online target-vs-others ridge classifier** on frozen embeddings; **per-person height state** learned from trusted ranges | OCLReID 20% → 95% with similar distractors; 1.2 m child placed 33% too close | 1–2 weeks | Gains over row 3 in replay; child-case error <10% | numpy only |
| 12 | **Detector efficiency, then bake-off.** GPU pre/post, in-engine NMS, CUDA graphs; then YOLO26n/s vs DEIM-D-FINE-N/S vs RF-DETR-N/S on RefCOCO height buckets and partial views; INT8 with MSE/percentile calibration | 4.1 ms CPU pre/post; 31% recall at 29 m | 1–2 weeks | Detector p95 ≤15 ms under load; +10 points at 60–120 px and on head-and-shoulders views | Apache-2.0 picks remove AGPL; no DEIMv2 on TensorRT 10.3 |
| 13 | **Camera path.** LED glass-to-glass test and minimal subscriber; ask the console owner for 30 fps, a small queue, SENSOR_DATA QoS and the depth stream below 5 m | 100 ms elapses before Track Fly sees a frame | 2 days + coordination | The 100 ms is split by cause; console settings agreed | The console belongs to another project |
| 14 | **VLM add-ons.** Contention test (YOLO p99 while Molmo answers at 1 Hz); language target selection with click confirmation; optional Qwen3-VL-2B Edge-LLM verifier if memory is agreed | No published contention data; Molmo points correctly at 90% of people | ~1 week | YOLO p99 stays under 66 ms during VLM load; selection accuracy measured on images with ≥2 people | Molmo2 research-use note; verify Qwen licence; shared lab server |
| 15 | **Future work requiring explicit approval:** any setpoint stream (SITL with MAVROS, props-off bench with the CubeOrange+, field ladder), with a 0.5–1 s `GUID_TIMEOUT`, fence, companion watchdog, velocity + acceleration setpoints and a safety pilot | 3 s default timeout ≈ 3.6 m drift; X6 not eligible for operations over people | — | Written approval, abort criteria and a regulatory check in place | Standing rule: nothing commands the drone |

Three research bets can be tried in time-boxed slots once rows 1–9 are done:

- **A DLA detector trial.** Success means p95 under load beats the GPU's.
- **A small UAV tracker to bridge detector dropouts.** HiT, MIT licence.
- **Relative-depth occlusion ordering.** Depth Anything V2-Small, Apache-2.0, at 2–5 Hz on the crop.

The things to avoid are as concrete as the things to do.

| Avoid | Why | Instead |
|---|---|---|
| Colour histograms as the identity decider | E4: 8% rank-1; same-person drift exceeds look-alike distance | Learned embedding inside the motion gate |
| Generic CLIP / DINOv2 / SigLIP embeddings as re-ID | 0.1–15% mAP ([Person Re-ID in 2025](https://arxiv.org/html/2601.20598v1)) | Trained re-ID models |
| Choosing a re-ID model on in-domain scores, including NVIDIA ReIdentificationNet as shipped | E4b: NVIDIA 80.0% mAP in-domain vs 4.6% on MSMT17, look-alike AUC 0.45; Youtu reproduces FastReID's in-domain numbers | Cross-domain tests, then Track Fly's own footage |
| A VLM or VLA in the control path | Distracted tracking 57–74% in simulation on offboard GPUs; onboard sim-to-real 83% → 67% | Advisory vote; pointer, not controller |
| SAM2-family trackers on this Orin | ~2 FPS | Detector + belief tracker + re-ID |
| Monocular metric depth or mesh recovery as a range source | 0.57 m vs 0.18 m geometric; several are research-only | LiDAR, learned person scale, D435i depth below 4 m |
| ViT-backbone detectors in FP16 on TensorRT 10.3 without checks | DEIMv2 warns of incorrect FP16 below 10.6 | YOLO26, D-FINE, DEIM after FP16/FP32 checks |
| Aerial-only fine-tuning | COCO-person 60.75 → 21.28 | Mix COCO people back in |
| Full-frame SAHI tiling | Cost scales with the number of tiles | Track-guided zoom |
| HL3 (KPR), AGPL (BoxMOT) or copied GPL/AGPL planner code in the stack; redistributing patched SUPER | Licence obligations, or no licence at all | Re-implement; ask HKU MARS |
| Cyclone DDS or relays, a PREEMPT_RT kernel, an Isaac ROS rewrite, MAXN without agreement | Unsupported, risky or shared | QoS, event-driven callbacks, coordination |
| Face, gait or clothes-changing re-ID | Low value from rear and elevated views | Height and motion cues |
| Gazebo look-alikes to estimate deep re-ID gains | Same mesh and texture | Real crops |

## Conclusion

The common thread in Track Fly's failures is cues that agree for the wrong reason. The feet and height cues are identical at a 1.7 m flight height, so they confirm each other's mistake. Colour histograms put a re-lit target farther away than a similarly dressed stranger. The planner treats "unobserved" as "blocked", so in open space nothing looks safe. In every case the fix is a new, *independent* piece of evidence: an ankle keypoint, a learned embedding, a motion- and height-consistent re-entry, a verified free ray. A bigger model is not the answer. The on-device measurements show these components are small enough to be affordable even on a GPU shared with an LLM server. Pose costs about 1.4–2.2 ms, re-ID 1.4–7.7 ms, and a zoomed pass 15 ms only when needed. Compute is therefore not what limits progress. The limits are real-world evidence and statistically adequate validation. No real person has yet been through the new code, and two to four simulation runs per arm cannot separate designs.

Foundation models land in a narrower, more useful place than the hype suggests. The literature's best drone result uses a VLM only to point, and the resident Molmo2-ER rejects nine look-alikes in ten at about one answer per second. That fits re-acquisition, where the drone is already waiting, and fails everywhere the 15 Hz loop needs answers. With licences tracked from the start, two kinds of choice keep commercial options open. One is permissively licensed components: Apache-licensed detectors, pose and depth models, and re-ID weights that pass a cross-domain test (the commercially cleared NVIDIA model did not). The other is the AGPL and research-only components the stack already carries, or would add. The project should treat that distinction as an engineering requirement, not paperwork.

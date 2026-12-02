# Person re-identification and identity maintenance for a single-target person-following drone (Track Fly)

Context used for relevance (from the assignment, not a source): Jetson AGX Orin 32 GB, JetPack 6.2, TensorRT 10.3, onnxruntime-gpu 1.20, no PyTorch on the device, GPU shared with a vLLM server; D435i RGB at about 15 Hz 640x480; YOLOv8n TRT detector; the identity cue today is a per-body-part RGB histogram compared by Hellinger distance plus a selection-time anchor. Benchmark: the same person's distance drifts about 0.07 frame-to-frame and up to about 0.3 with lighting. Lookalikes (distance ≤0.25) take over 24–39% of the time on crossings and are adopted 55–90% of the time during the lost search. Differently dressed people (≥0.4) never took over in 646 trials.

Research date: 2026-11-08. Tool budget limits meant some primary PDFs were read through abstracts, repo READMEs or leaderboard mirrors. Each finding says which.

## Q1. Which lightweight person re-ID models are best for edge deployment now, with accuracy, size and Jetson latency?

### Takeaway
Two options are practical on this Jetson today with no PyTorch on the device:
- **NVIDIA TAO ReIdentificationNet (ResNet50).** NVIDIA ships it as ONNX, marks it "ready for commercial use", and reports 0.96 ms at batch 1 FP16 on AGX Orin. It gets 91–94% mAP on Market-1501.
- **OSNet (x0.25 / x1.0 / AIN).** It has 0.2–2.7 M params, MIT-licensed code, and a pre-exported ONNX on Hugging Face from Qualcomm. It is about 75–83% mAP on Market-1501 and 30–44% on MSMT17.

LightMBN (MIT, OSNet backbone, 91.5% Market mAP) is the strongest light CNN, but you must export it yourself. Transformer models (CLIP-ReID, SOLIDER, TransReID, KPR) are 5–15+ mAP better on the hard MSMT17 benchmark and under occlusion, but they are about 30–90× larger. Only KPR has robot-tracking evidence, at about 11 FPS end-to-end in the TPT-Bench pipeline.

### Cited Findings
**OSNet family (torchreid model zoo; 2019 baselines that are still the edge standard)**
- osnet_x1_0: 2.2 M params, 0.98 GFLOPs, 256×128 input. Market-1501 R1 94.2 / mAP 82.6; DukeMTMC 87.0/70.2; MSMT17 74.9/43.8 — [torchreid MODEL_ZOO](https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO.html)
- osnet_x0_75: 1.3 M params / 0.57 GFLOPs, Market 93.7/81.2, MSMT17 72.8/41.4 — [torchreid MODEL_ZOO](https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO.html)
- osnet_x0_5: 0.6 M / 0.27 GFLOPs, Market 92.5/79.8, MSMT17 69.7/37.5 — [torchreid MODEL_ZOO](https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO.html)
- osnet_x0_25: 0.2 M / 0.08 GFLOPs, Market 91.2/75.0, MSMT17 61.4/29.5 — [torchreid MODEL_ZOO](https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO.html)
- Cross-domain, trained on MSMT17 (combineall) and tested on Market-1501 (R1 (mAP)):
  - osnet_x1_0: 66.6 (37.5)
  - osnet_x0_25: 59.9 (31.0)
  - osnet_ain_x1_0: 70.1 (43.3), the best
  - ResNet50: 46.3 (22.8)
  - Source: [torchreid MODEL_ZOO](https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO.html)
- Multi-source domain generalisation, MS+D+C→Market: osnet_ain_x1_0 73.3 (45.8) vs osnet_x1_0 72.5 (44.2) — [torchreid MODEL_ZOO](https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO.html)
- The MODEL_ZOO page states no licence for the weights (only "© 2019 Kaiyang Zhou") — [torchreid MODEL_ZOO](https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO.html)

**LightMBN (MIT licence)**
- LMBN_n (OSNet backbone): Market 96.3/91.5 (R1/mAP), Duke 92.1/83.7, CUHK03-D 85.4/82.6 without re-ranking.
- LMBN_r (ResNet50 backbone): Market 96.1/90.5.
- No MSMT17 result and no parameter count are given. Pretrained weights are on OneDrive.
- Source: [LightMBN GitHub](https://github.com/jixunbo/LightMBN)

**FastReID strong ResNet baselines (V100, PyTorch)**
- BoT R50: Market 94.4/86.1, MSMT17 74.1/50.2
- SBS R50: Market 95.4/88.2, MSMT17 81.8/58.4
- SBS R101-ibn: Market 96.3/90.3, MSMT17 84.8/62.8
- The model zoo lists no MobileNet or OSNet entries. BoT-SORT and Deep OC-SORT both use FastReID SBS-50 as their re-ID model.
- Source: [fast-reid MODEL_ZOO](https://github.com/JDAI-CV/fast-reid/blob/master/MODEL_ZOO.md)

**NVIDIA TAO ReIdentificationNet (ResNet50, the TensorRT-supported NVIDIA model)**
- Input 3×256×128. Trained on Market-1501 (751 IDs) plus a sampled 2023 AI City MTMC set (156 IDs, 148 of them synthetic): 907 train IDs, 44,070 images — [NGC model card](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tao/models/reidentificationnet)
- Market-1501 mAP / R1 by embedding dimension:

  | Feature dim | mAP | R1 |
  |---|---|---|
  | 64 | 91.0 | 93.4 |
  | 128 | 92.1 | 94.5 |
  | 256 | 93.0 | 94.7 |
  | 512 | 93.4 | 95.1 |
  | 2048 | 93.9 | 95.3 |

  Sources: [NGC model card](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tao/models/reidentificationnet); [NVIDIA MDX docs](https://docs.nvidia.com/mms/text/MDX_ReIdentificationNet.html)
- Jetson AGX Orin FP16 (trtexec, model only):

  | Batch | Latency | Throughput |
  |---|---|---|
  | 1 | 0.96 ms | 1,043.6 img/s |
  | 16 | 6.42 ms | 2,492 img/s |
  | 64 | 23.09 ms | 2,772 img/s |

  The card warns that end-to-end performance "might slightly vary". Source: [NGC model card](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tao/models/reidentificationnet)
- Licensing and formats:
  - The card says "This model is ready for commercial use" but names no specific licence; it links NGC Terms of Service.
  - deployable_v1.2 is plain ONNX for TensorRT / DeepStream.
  - deployable_v1.1 is encrypted and needs a load key.
  - Supported targets include Jetson / L4T.
  - Source: [NGC model card](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tao/models/reidentificationnet)
- The TAO toolkit itself (fine-tuning) runs only on discrete GPUs, not on Jetson — [NVIDIA MDX docs](https://docs.nvidia.com/mms/text/MDX_ReIdentificationNet.html)
- ReIdentificationNet Transformer, Swin-Tiny, 256-d: 93.3 mAP / 95.3 R1 on the NGC card versus 93.8 / 95.6 in the MDX docs (conflicting). Swin-Base: 94.3 / 96.0. Training data also includes an NVIDIA proprietary set (2,969 IDs).
  - Sources: [NGC transformer card](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tao/models/reidentificationnet_transformer); [MDX Transformer docs](https://docs.nvidia.com/mms/text/MDX_ReIdentificationNet_Transformer.html)

**Transformer / foundation re-ID (2022–2024, heavier)**
- SOLIDER-REID (MIT), mAP/R1 without re-ranking:
  - Swin-Tiny: MSMT17 67.4/85.9, Market 91.6/96.1
  - Swin-Small: MSMT17 76.9/90.8, Market 93.3/96.6
  - Swin-Base: MSMT17 77.1/90.7, Market 93.9/96.9
  - Source: [SOLIDER-REID GitHub](https://github.com/tinyvision/SOLIDER-REID)
- CLIP-ReID (MIT):
  - The repo states 86.7 mAP / 91.1 R1 on MSMT17 for ViT-CLIP-ReID-SIE-OLP with re-ranking — [CLIP-ReID GitHub](https://github.com/Syliz517/CLIP-ReID)
  - A leaderboard mirror lists 75.8 mAP / 89.7 R1 on MSMT17 without re-ranking — [hyper.ai MSMT17 leaderboard](https://hyper.ai/en/sota/tasks/person-re-identification/benchmark/person-re-identification-on-msmt17) (mirror; not checked against the paper)
- KPR (Keypoint Promptable Re-ID; ECCV 2024; Swin/SOLIDER backbone):
  - Occluded-Duke: 67.13 mAP / 79.83 R1, or 75.11 / 84.31 with SOLIDER (leaderboard listing marked "unverified"). The paper claims +12.6 mAP / +9.2 R1 over the prior SOTA on Occluded-Duke.
    - Sources: [sotaverified KPR](https://sotaverified.org/papers/keypoint-promptable-re-identification); [arXiv 2407.18112](https://arxiv.org/html/2407.18112v1)
  - It is "prompt-optional": keypoints are not required at inference.
  - Licence: Hippocratic License HL3 (HL3-LAW-MEDIA-MIL-SOC-SV). This is not OSI-approved and restricts uses including military/law-enforcement.
  - Weights are on Google Drive, and the README does not mention ONNX export.
  - Source: [KPR GitHub](https://github.com/VlSomers/keypoint_promptable_reidentification)
- Newer prompt/CLIP methods (2024–2026) report higher Occluded-Duke numbers, for example COPE (CVPR 2026) at 82.4 R1 / 76.4 mAP. None reports edge latency.
  - Sources: [COPE CVPR 2026](https://cvpr.thecvf.com/virtual/2026/poster/36924); [SCING arXiv 2507.00506](https://arxiv.org/pdf/2507.00506)
- A CLIP-SCGI (2024) claim of 92.9 mAP on MSMT17 without re-ranking is far above the other MSMT17 figures and could not be verified — [arXiv 2410.09382](https://arxiv.org/pdf/2410.09382)

**Generalisation study (arXiv Jan 2026, "Person Re-ID in 2025") — mAP, 11 models × 9 datasets**
- OSNet-x1.0 (2.5 M): 83.57 on Market but 3.37 on MSMT17 and 19.63 on Duke.
- CLIP-ReID (87.5 M): 66.22 MSMT17, 50.59 Market, 58.28 Duke. It is the most robust and wins 7 of 9 datasets.
- Zero-shot generic embeddings are nearly useless for re-ID:
  - CLIP B/16: 0.1–1.3
  - DINOv2-L: 0.4–4.7
  - SigLIP2: 1.3–15.3
- The paper is internally inconsistent in places, and OSNet's training set is ambiguous in it.
- Source: [arXiv 2601.20598](https://arxiv.org/html/2601.20598v1)

**Jetson latency**
- No published TensorRT latency for OSNet on Jetson Orin was found.
- Qualcomm's OSNet page (2.68 M params, 256×128, 8.69 MB float) reports 0.46–1.4 ms float ONNX on Snapdragon / Dragonwing NPUs. That is not Jetson hardware.
- Source: [Qualcomm OSNet on Hugging Face](https://huggingface.co/qualcomm/OSNet)

### Inferences
- **What to expect from OSNet on this Orin.** ResNet50 ReIdentificationNet takes 0.96 ms at batch 1 FP16, so OSNet x1.0 (0.98 GFLOPs, but depthwise-heavy, which maps less efficiently to GPU) should take roughly 1–3 ms per batch of up to 8 crops in TensorRT FP16 on an idle GPU. Sharing the GPU with vLLM could add several ms of queueing jitter. At 15 Hz with fewer than about 10 people per frame, any of these CNNs fits the budget. KPR / Swin-B probably does not fit comfortably next to vLLM.
- **Which model to use.** ReIdentificationNet ResNet50 is the lowest-friction first choice: ONNX straight from NGC, no PyTorch, highest light-model Market mAP, commercial use stated, and Orin numbers published. OSNet-AIN x1.0 (MSMT17 or multi-source weights) is the best-generalising tiny model and is a good second candidate to compare against.
- **Domain caveat.** Market-1501 accuracy is in-domain for both models, since both trained on Market train. The 2026 generalisation study shows supervised CNN embeddings can collapse cross-domain. Separability must be measured on our own drone footage, not taken from leaderboards.
- **Do not use generic embeddings.** Zero-shot foundation-model embeddings (CLIP, DINOv2, SigLIP) as a quick re-ID substitute are contraindicated: 0.1–15% mAP.

### Gaps
- No measured OSNet / LightMBN / CLIP-ReID TensorRT latency on Jetson Orin was found. It must be measured locally with trtexec.
- KPR parameter count and standalone inference time were not found.
- The exact licence text for ReIdentificationNet (which NVIDIA licence applies) was not visible. Confirm before redistribution.
- 2025–2026 papers proposing efficient re-ID with edge latency were not found in this pass. A search for lightweight re-ID returned mostly 2019–2024 work; ADLN (IEEE Access 2024) reported no numbers in its snippet — [DOAJ ADLN](https://doaj.org/article/2b828e526d9146ab9e3cee7ca6836b79)
- TransReID numbers were not retrieved in this session.

## Q2. How do modern MOT trackers combine motion and appearance, and what do ablations say about re-ID's contribution and gating rules?

### Takeaway
On pedestrian benchmarks, adding a strong re-ID embedding to a good motion tracker buys a modest +0.5 to +3 IDF1. The gains come mainly through **gated** fusion: appearance counts only when motion/IoU already says the match is plausible. Fusion uses the min or a weighted sum of costs. Embeddings are updated by EMA with momentum of about 0.9–0.95, and only from confident, unoccluded detections. Re-ID matters most for long occlusions and re-entry, which is exactly our failure mode. Even so, the MOT literature does not show that re-ID alone resolves same-clothing crossings.

### Cited Findings
**BoT-SORT (MOT17 val)**
- IDF1 by component: baseline ByteTrack 79.77 → +CMC 81.51 → +ReID 82.07. Re-ID adds +0.54 IDF1 and +0.06 HOTA; camera-motion compensation adds +1.62 IDF1 — [BoT-SORT arXiv 2206.14651](https://arxiv.org/html/2206.14651v2)
- Fusion rule:
  - The cosine appearance distance is halved, but only if it is below θ_emb = 0.25 and the IoU distance is below θ_iou = 0.5. Otherwise the appearance cost is set to 1.
  - The final cost is the element-wise min(IoU distance, gated appearance distance).
  - Tracklet embedding EMA uses α = 0.9 and is updated only from high-confidence detections.
  - Re-ID drops throughput from 6.6 to 4.5 FPS (MOT17 test, SBS-50).
  - Source: [BoT-SORT arXiv 2206.14651](https://arxiv.org/html/2206.14651v2)

**StrongSORT (MOT17 val, Table I)**
- IDF1 by step:
  - DeepSORT baseline: 77.3
  - Stronger BoT re-ID: 79.5 (+2.2), with FPS falling from 13.8 to 8.3
  - +ECC: 79.7
  - +NSA Kalman: 79.7
  - +EMA features: 80.1
  - +motion cost in matching (MC): 80.9
  - Dropping the matching cascade: 82.3
- Parameters: EMA momentum 0.9, appearance weight λ = 0.98 (2% motion), matching threshold 0.45.
- AFLink (appearance-free offline linking) adds +0.5 IDF1 to StrongSORTv1.
- The matching cascade helps weak trackers but hurts strong ones (+1.4 IDF1 from removing it on v5).
- Source: [StrongSORT arXiv 2202.13514](https://arxiv.org/pdf/2202.13514)

**Deep OC-SORT (Table 3; HOTA / AssA / IDF1)**
- Adding appearance to OC-SORT on MOT17-val: IDF1 79.52 → 82.44 (+2.9), AssA 70.06 → 72.72.
- On DanceTrack-val (uniform-clothing dancers), plain appearance helps only slightly: IDF1 52.43 → 53.30. Dynamic appearance plus adaptive weighting push it to 59.06.
- Dynamic EMA, which ignores the new embedding entirely when detection confidence is at the threshold:
  - α_t = α_f + (1−α_f)·(1 − (s_det − σ)/(1 − σ)), with α_f = 0.95.
- Adaptive weighting boosts the appearance weight when the embedding is discriminative, meaning a large gap between best and second-best match:
  - C = IoU + [a_w + w_b]·A_c, with a_w = 0.75 and ε = 0.5 (MOT17).
- Source: [Deep OC-SORT arXiv 2302.11813](https://arxiv.org/html/2302.11813)

**BoxMOT benchmark (MOT17 ablation split, same detector; IDF1)**

| Tracker | IDF1 | Appearance? |
|---|---|---|
| OccluBoost | 85.28 | — |
| BoostTrack | 83.20 | — |
| BoT-SORT | 82.33 | yes |
| StrongSORT | 80.76 | yes |
| Deep OC-SORT | 80.54 | yes |
| ByteTrack | 79.16 | no |
| Hybrid-SORT | 78.87 | — |
| OC-SORT | 77.90 | no |

- BoxMOT reports no FPS for these runs. Source: [boxmot GitHub](https://github.com/mikel-brostrom/boxmot)

**BoostTrack++ and MOTIP**
- BoostTrack++ (2024) reports that its changes reduce new IDs and ID switches. Its cost combines IoU/Mahalanobis with appearance similarity. I found no occlusion-specific appearance ablation.
  - Sources: [arXiv 2408.13003](https://arxiv.org/html/2408.13003v2); summary via [Moonlight review](https://www.themoonlight.io/review/boosttrack-using-tracklet-information-to-detect-more-objects-in-multiple-object-tracking)
- MOTIP (CVPR 2025) treats association as end-to-end ID prediction on a Deformable-DETR model. DanceTrack HOTA 67.5–73.7 and IDF1 72.2–78.4 (self-reported). It is a heavy DETR model.
  - Sources: [arXiv 2403.16848](https://arxiv.org/pdf/2403.16848); [MOTIP GitHub](https://github.com/MCG-NJU/MOTIP)

### Inferences
- **Fusion rules worth adopting in our Bayesian tracker:**
  1. Gate first. Appearance can only confirm a candidate that is kinematically plausible given the predicted position. It must never override a large motion/range residual. This is the BoT-SORT and StrongSORT-MC pattern.
  2. Keep both an EMA prototype (α about 0.9–0.95) and a small gallery of confident exemplars. Update only from high-confidence, unoccluded, adequately sized crops; use Deep OC-SORT's confidence-scaled α.
  3. Weight appearance by its discriminativeness. If the best and second-best candidates are close in embedding space, as with lookalikes, down-weight appearance and lean on kinematics, height and location. This is the Deep OC-SORT adaptive-weighting idea.
- **Ablations do not cover our case.** MOT ablations measure crowd-level IDF1, not "target vs lookalike" in single-target following. The +0.5 to +3 IDF1 gains understate re-ID's value for re-acquisition after a 1.7 s+ disappearance, where motion has decayed. On DanceTrack (uniform clothing), plain appearance barely helped, which suggests deep embeddings may also struggle with truly same-clothes lookalikes.
- **Licence caveat.** BoxMOT is AGPL-3.0. Use it only offline as an export or benchmark tool, or re-implement the fusion rules, to avoid AGPL obligations in the flight stack.

### Gaps
- No ablation was found that reports re-ID's effect on crossing events specifically (identity swap rate at crossings) for these trackers.
- The SMILEtrack and Hybrid-SORT papers were not read in this session.

## Q3. How do person-following robots (2023–2026) handle target identity, and what failure rates do they report with similarly dressed distractors?

### Takeaway
The state of the art for robot person following is detector + MOT + a **target-specific online classifier** on re-ID features. Examples are RPF-ReID's ridge regression, OCLReID's online continual learning with long- and short-term memory, CARPE-ID, and the older Koide/Miura online boosting on colour + height + gait. Part-based or keypoint-aware features (KPR) help a lot. Even so, the best published system recovers the target far from perfectly on the realistic TPT-Bench: 66% F-score, and a distractor scored 0.57 while the target was absent. Lookalike takeover is an open problem, not a solved one.

### Cited Findings
**OCLReID / RPF-ReID+OCL (Ye et al., RA-L 2024)**
- Method:
  - ResNet18 pre-trained on MOT16 re-ID, fine-tuned online (layers after conv3).
  - Ten part features ({front, back} × {head, torso, legs, feet, whole}) with visibility flags.
  - Part-level ridge-regression classifiers.
  - Long-term memory of 512 samples (reservoir sampling) and short-term memory of 64.
  - Source: [arXiv 2309.11727](https://arxiv.org/html/2309.11727v2)
- Success rates on custom sequences with occlusion and "visually similar" distractors:

  | Sequence | ByteTrack + RPF-ReID (frozen features) | + OCL |
  |---|---|---|
  | corridor1 | 69.1% | 93.5% |
  | corridor2 | 20.2% | 94.9% |
  | lab-corridor | 54.2% | 96.0% |
  | room | 82.4% | 96.8% |

  STARK (a single-object tracker) scored 44–84%. Source: [arXiv 2309.11727](https://arxiv.org/html/2309.11727v2)
- Runtime:
  - Main thread 28.5 ms and OCL thread 45.1 ms on i9 + RTX 3090.
  - On a NUC with an RTX 2060 laptop GPU: 53.2 ms main (18.8 Hz) and 152 ms OCL (6.6 Hz).
  - Source: [arXiv 2309.11727](https://arxiv.org/html/2309.11727v2)

**TPT-Bench (Ye et al., arXiv 2505.07446, 2025)**
- Dataset: 48 sequences, 5.3 h, 571,982 annotated frames, 2,177 target disappearances (about 45 per sequence), 65.3 s average absence per sequence, an average of 9.6 distractors during absences (sometimes more than 20). Indoor and outdoor, released as ROS bags.
  - The paper says "35 sequences" in one section and 48 elsewhere.
  - Sources: [arXiv 2505.07446v2](https://arxiv.org/html/2505.07446v2); project page medlartea.github.io/tpt-bench
- Results:

  | Method | F-score | AMR | FPS |
  |---|---|---|---|
  | Best SOT tracker, Siam-RCNN | 40.05 | — | 3.7 |
  | Detection + ResNet18 re-ID | 35.78 | — | — |
  | Detection + KPR | 54.56 | — | — |
  | CARPE-ID + KPR | 55.28 | — | — |
  | RPF-ReID + ResNet18 | 46.87 | — | 20.3 |
  | RPF-ReID + KPR | 66.06 | 16.26 | 11.5 |
  | RPF-ReID + OCL + ResNet18 | 58.58 | — | 18.5 |
  | RPF-ReID + OCL + Parts-ResNet18 (appendix) | 68.54 | — | 7.09 |

  Source: [arXiv 2505.07446v2](https://arxiv.org/html/2505.07446v2)
- Failure modes reported:
  - Front/back pose change
  - Slight clothing change
  - Lighting change, with a sharp confidence drop on reappearance
  - A distractor scoring 0.57 while the target was absent, close to the true target's score
  - Classifier confidence falling from 0.95 to 0.41 with little visual change (stability–plasticity)
  - Occlusion biasing depth
  - Source: [arXiv 2505.07446v2](https://arxiv.org/html/2505.07446v2)

**CARPE-ID (Rollo et al., ICRA 2024)**
- Continual visual adaptation for re-ID in person following. It tracked each selected target throughout lab and HRI experiments except two "limit cases"; the MOT baseline averaged 4 tracking errors per video. Detailed metrics were not read.
- Source: [arXiv 2310.19413](https://arxiv.org/pdf/2310.19413)

**Older baselines**
- Koide & Miura (RAS 2016) identify a specific person with colour, height and gait features and online boosting, using image and range data. The method was robust to severe illumination. Later work (2018–2020) used convolutional channel features with online boosting, including a monocular version.
  - Sources: [Koide & Miura, Springer chapter](https://rd.springer.com/chapter/10.1007%252F978-3-030-01370-7_15); [ccf_person_identification GitHub](https://www.github.com/koide3/ccf_person_identification)
- Algabri & Choi (Sensors 2022), "Online Boosting-Based Target Identification among Similar Appearance": colour, height, localisation and IoU features, with online boosting updated every frame. Full numbers were not retrieved (MDPI returned 403).
  - Source: [MDPI Sensors 22(21):8422](https://mdpi.com/1424-8220/22/21/8422)
- FollowMe (2023): re-ID plus gestures. The authors report it avoids switching to similarly dressed people; calibration sensitivity is a limitation — [arXiv 2311.12992](https://arxiv.org/pdf/2311.12992)
- DTRD (2022): an RGB-D transformer tracker "to discriminate the target person from similar distractors" in uniform crowds. The abstract gives no numbers — [arXiv 2205.10553](https://arxiv.org/abs/2205.10553)

**Drone-specific work**
- No 2025 onboard, real-world UAV person-following system with re-ID was found. The 2025 hits were a UAV re-ID survey (CVIU, February 2025) and a simulation-only master's thesis using YOLOv8 + BoT-SORT/ByteTrack.
- Source: [athene-center survey listing](https://www.athene-center.de/forschung/publikationen/uav-based-person-re-identification-a-survey-of-uav-4495)

### Inferences
- **What our numbers mean against this literature.** Our 24–39% crossing takeover and 55–90% lost-search adoption for lookalikes are consistent with what the literature implies when the only identity cue is colour. Robot-following papers converge on three changes:
  1. A deep, part-aware embedding.
  2. A target-vs-others classifier trained online from the first seconds after selection, with negatives from the other people seen.
  3. Memory consolidation, so the classifier does not drift toward a distractor.
- **What fits our stack.** RPF-ReID-style ridge regression on frozen embeddings needs only numpy and is cheap. Full OCL (online backprop of the backbone) is not feasible without PyTorch on the device and would compete with vLLM for the GPU.
- **An open-set rule is needed.** TPT-Bench's "distractor scored 0.57 while the target was absent" is the published analogue of our lost-search adoption problem. Re-acquisition needs an explicit "target not present" hypothesis with a calibrated threshold, plus kinematic and height consistency, not just a best-match rule.

### Gaps
- No paper reports a lookalike-takeover percentage directly comparable to ours: same clothes, a crossing while the target is hidden.
- The Algabri & Choi numbers and the Koide 2016 per-cue ablation (how much height contributes) could not be retrieved.
- The TPT-Bench dataset licence is not stated in the paper.

## Q4. Aerial-view re-ID (AG-ReID, UAV-Human, CARGO, etc.): how much does an elevated viewpoint hurt, and which models or datasets should we use?

### Takeaway
Matching across platforms (drone ↔ ground camera) is very hard: rank-1 can more than halve. Our problem is different. We match drone ↔ same drone within one session, against a gallery built from the drone's own view at selection time, so the cross-platform gap mostly does not apply. Existing aerial datasets were shot from 15–120 m, much higher than a following hexacopter. Use them, if at all, only for fine-tuning or a sanity check.

### Cited Findings
- AG-ReID (ICME 2023): 21,983 images, 388 identities, UAV at 15–45 m plus a ground CCTV camera, 15 soft attributes per identity. The arXiv paper is CC BY 4.0; the dataset licence is not stated — [arXiv 2303.08597](https://arxiv.org/abs/2303.08597)
- AG-ReID.v2 (IEEE TIFS, 2024): 100,502 images, 1,615 identities, 15 attributes. A three-stream network adapts to altitude-driven appearance changes. Code and data at github.com/huynguyen792/AG-ReID.v2 — [arXiv 2401.02634](https://arxiv.org/abs/2401.02634v2)
- AG-VPReID (CVPR 2025), video-based: 6,632 identities, 32,321 tracklets, 9.6 M frames from drones at 15–120 m altitude, CCTV and wearable cameras — [CVPR 2025 listing](https://mlanthology.org/cvpr/2025/nguyen2025cvpr-agvpreid)
- AG-VPReID.VIR (2025): "all methods experience dramatic performance drops" in the cross-platform setting. One baseline fell from 69.22% to 13.07% rank-1 — [arXiv 2507.17995](https://arxiv.org/pdf/2507.17995)
- GeoReID (arXiv January 2026):
  - It argues that standard re-ID assumes a shared similarity space, an assumption that fails across aerial and ground views, so accuracy "degrades sharply as geometric disparity increases".
  - It reports 91.26% rank-1 on AG-ReIDv2.
  - A summary says altitude and view-angle metadata matter more than camera ID.
  - Source: [arXiv 2601.21405](https://arxiv.org/pdf/2601.21405v1)
- A UAV re-ID survey (CVIU, February 2025) identifies lightweight algorithms and adapting ground-trained re-ID to aerial views as open directions — [athene-center listing](https://www.athene-center.de/forschung/publikationen/uav-based-person-re-identification-a-survey-of-uav-4495)

### Inferences
- **The gap that does apply to us** is pitch and scale change within a session: takeoff and climb versus cruise, close versus far, and a steep view when the drone is near the person. Mitigations:
  - Store gallery exemplars binned by relative elevation angle and range, which we can compute from the LiDAR range and gimbal/body attitude.
  - Compare a candidate against exemplars from similar view bins.
  - This mirrors the finding that altitude and view-angle metadata matter.
- **Ground-trained weights should suffice at low altitude.** At typical following geometry (a few metres up, oblique view), ground-trained re-ID weights should transfer reasonably. This needs verification on our own footage.

### Gaps
- No per-altitude accuracy breakdown for AG-ReID / AG-ReID.v2 was retrieved.
- UAV-Human and CARGO numbers and licences were not retrieved in this session.
- No dataset was found that matches our geometry: a low-altitude (2–10 m) oblique follower with same-session re-ID.

## Q5. What helps specifically with similar clothing: face/head, metric body height, gait, kinematic consistency, clothes-changing re-ID, multi-cue fusion, an online target model?

### Takeaway
The evidence-backed levers, roughly in order of value for us:
1. Kinematic / map consistency gating (cheap; already partly present).
2. Metric height as a soft-biometric gate (cheap with our range sensing; robot-following work has used it since 2016).
3. A target-specific online classifier on deep part-aware embeddings, trained with in-scene negatives.

Clothes-changing re-ID models are the wrong tool: our target does not change clothes mid-flight. Faces are rarely usable from a following drone's rear or elevated view. No cue alone is distinctive enough; fusion is required.

### Cited Findings
- Online boosting with colour + **height** + gait identified the target robustly even under severe illumination change (Koide & Miura 2016; image + range data) — [Springer chapter](https://rd.springer.com/chapter/10.1007%252F978-3-030-01370-7_15); [ccf_person_identification GitHub](https://www.github.com/koide3/ccf_person_identification)
- Online boosting with colour + **height** + **localisation** + **IoU**, targeting "similar appearance" distractors (Algabri & Choi 2022) — [MDPI Sensors 22(21):8422](https://mdpi.com/1424-8220/22/21/8422)
- RGB-D re-ID with part colour histograms plus height reported 68% re-ID with no wrong re-identifications (2013, older) — [typeset one-shot RGB-D](https://typeset.io/pdf/one-shot-person-re-identification-with-a-consumer-depth-wpwj39538o.pdf)
- Single soft biometrics "are not able to individually authenticate the person, mainly due to lack of distinctiveness and permanence" — [typeset one-shot RGB-D](https://typeset.io/pdf/one-shot-person-re-identification-with-a-consumer-depth-wpwj39538o.pdf)
- Anthropometric estimates (for example, limb lengths) are strongly affected by joint extraction and pose — [Acta IMEKO 2023](https://acta.imeko.org/index.php/acta-imeko/article/view/1423/2819)
- Part-based, keypoint-aware features (KPR) beat ResNet18 for every target-tracking method on TPT-Bench. For example, RPF-ReID F-score rises from 46.87 to 66.06 — [arXiv 2505.07446v2](https://arxiv.org/html/2505.07446v2)
- An online continual-learning target classifier lifted success from 20.2% to 94.9% on a sequence with visually similar distractors — [arXiv 2309.11727](https://arxiv.org/html/2309.11727v2)
- Clothes-changing re-ID:
  - A face + body-shape model reported PRCC R1 83.4 and LTCC R1 61.8 (2023). The search snippet listed mAPs of 91.7 and 65.8; a PRCC mAP above R1 is unusual, so treat these as unverified — [CGU face+body-shape paper](https://pure.lib.cgu.edu.tw/en/publications/face-and-body-shape-integration-model-for-cloth-changing-person-r/)
  - ICASSP 2025 causal decoupling claims SOTA on LTCC/PRCC — [Wright State listing](https://corescholar.libraries.wright.edu/ee/143)
- On DanceTrack (people in near-identical outfits), plain appearance embeddings added under +1 IDF1. Confidence-gated, discriminativeness-weighted appearance added about +6.6 IDF1 — [Deep OC-SORT arXiv 2302.11813](https://arxiv.org/html/2302.11813)

### Inferences
- **Metric height gate.** Estimate stature from bbox top/bottom rays plus LiDAR range, using a robust median over frames. Use it as a likelihood term with a variance learned at selection time. It cannot separate two people of similar height, but it cheaply removes a fraction of lookalikes, plus children and very tall or short people.
  - Caveats: crops truncated by the image border or by occlusion, and posture changes (bending, sitting), corrupt height. Gate on full-body visibility from the YOLO box margins.
- **Kinematic consistency during the lost search.** A lookalike entering from a direction or at a time that is inconsistent with the predicted escape region should get low prior mass. The map-aware prediction already exists; making re-acquisition require prediction-consistent entry is probably the single largest lever on the 55–90% adoption rate.
- **Online target model.** At selection, spend 1–3 s collecting embeddings of the target as positives and of every other person as negatives. Fit a ridge regressor or a linear SVM on frozen embeddings and update it conservatively, only when the track is unambiguous. This is cheap and needs no PyTorch.
- **Face cues.** These are low value from behind and above. Possibly useful at close range with frontal views, but they add a model, privacy concerns and licence questions. Not recommended as a first step.
- **Gait.** Promising in principle (Koide 2016 used it), but it needs a stable side view and long sequences. Probably low value at 15 Hz on a moving drone.
- **Clothes-changing re-ID.** Not needed for a single-session follower.
- **Simulation caveat.** If the Gazebo lookalikes are the same mesh and texture as the target, no appearance model can separate them. Only height, kinematics and location can. Benefit estimates for deep re-ID must come from real imagery, not from the Gazebo benchmark.

### Gaps
- No published centimetre-level accuracy for monocular + LiDAR stature estimation from a drone was found. We need to measure it ourselves.
- No source quantifies how often similarly dressed people also have similar heights.
- No study compares face cues in aerial person following.

## Q6. Practical deployment without PyTorch on the device: ONNX/TensorRT routes, pre-exported weights, licences, threshold calibration, memory/latency

### Takeaway
There are three no-PyTorch-on-device routes:
- **(a)** Download NVIDIA ReIdentificationNet deployable_v1.2 ONNX from NGC and build a TensorRT engine on the Orin.
- **(b)** Use Qualcomm's pre-exported MIT OSNet ONNX from Hugging Face.
- **(c)** Export torchreid OSNet / OSNet-AIN or LightMBN to ONNX on any x86 PC with PyTorch, using torchreid or the BoxMOT export CLI. Then run it on the Jetson via onnxruntime-gpu or a trtexec-built engine.

Licence traps:
- BoxMOT code is AGPL-3.0.
- KPR is HL3.
- Market-1501 is research-only and non-commercial.
- MOT17 is CC BY-NC-SA 3.0.
- Weights trained on these datasets inherit ambiguity for commercial use.

### Cited Findings
**NVIDIA route**
- deployable_v1.2 is an ONNX model for DeepStream / TensorRT; deployable_v1.1 is encrypted. Supported on Jetson / L4T. Trtexec FP16 on AGX Orin: 0.96 ms at batch 1, 6.42 ms at batch 16 — [NGC model card](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tao/models/reidentificationnet)

**Pre-exported or convertible community weights**
- Qualcomm OSNet: MIT licence on the model page; ONNX float / w8a16 / w8a8, TFLite and QNN builds; 2.68 M params; 256×128. The checkpoint name includes "market", but the training set is not confirmed — [Qualcomm OSNet on Hugging Face](https://huggingface.co/qualcomm/OSNet)
- LibreReID-osnet: OSNet-AIN weights converted unchanged from the torchreid multi-source checkpoints, MIT. These are likely PyTorch-format only — [LibreReID-osnet on Hugging Face](https://huggingface.co/LibreYOLO/LibreReID-osnet)

**BoxMOT export**
- Command: `boxmot export --weights osnet_x0_25_msmt17.pt --include onnx|engine [--half] [--dynamic] [--batch-size N] --imgsz 256,128 --opset 17 [--simplify]`.
- TensorRT export goes through ONNX and needs CUDA. The default workspace is 4 GB.
- BoxMOT is AGPL-3.0.
- Sources: [boxmot export docs](https://mikel-brostrom.github.io/boxmot/modes/export/); [boxmot GitHub](https://github.com/mikel-brostrom/boxmot)

**Other repo licences**
- LightMBN: MIT — [LightMBN GitHub](https://github.com/jixunbo/LightMBN)
- CLIP-ReID: MIT — [CLIP-ReID GitHub](https://github.com/Syliz517/CLIP-ReID)
- SOLIDER-REID: MIT — [SOLIDER-REID GitHub](https://github.com/tinyvision/SOLIDER-REID)
- KPR: HL3-LAW-MEDIA-MIL-SOC-SV — [KPR GitHub](https://github.com/VlSomers/keypoint_promptable_reidentification)
- FastReID has a TensorRT/ONNX deploy directory (tools/deploy) — [fast-reid tools/deploy](https://github.com/JDAI-CV/fast-reid/blob/master/tools/deploy)

**Dataset licences**
- Market-1501 README: "research only. Please DO NOT distribute or use it for commercial purpose" (Hugging Face mirror; verify on the official page) — [Hugging Face Market-1501 mirror](https://huggingface.co/datasets/Lekim89/market1501)
- MSMT17: by request from PKU — [paperswithcode2 MSMT17](https://paperswithcode2.com/dataset/36)
- MOT17: CC BY-NC-SA 3.0; 42 sequences (21 train / 21 test), 33,705 frames, 3,993 tracks; MOT17.zip is 5.5 GB and labels are 9.7 MB — [MOTChallenge MOT17](https://motchallenge.net/data/MOT17/)

**Thresholds used in practice (model-specific, not transferable)**
- BoT-SORT: cosine distance θ_emb = 0.25 with SBS-50 — [BoT-SORT](https://arxiv.org/html/2206.14651v2)
- StrongSORT: matching threshold 0.45 with λ = 0.98 — [StrongSORT](https://arxiv.org/pdf/2202.13514)

### Inferences
- **Memory and latency on the Orin.** Expected footprint is about 10–30 MB for an OSNet engine and about 100–200 MB for a ResNet50 engine plus workspace. That is negligible next to vLLM on 32 GB. The main risk is GPU time-slicing with vLLM, which can inflate tail latency. Run re-ID only on candidate crops (target hypothesis plus nearby people), batched once per frame, at most every frame at 15 Hz.
- **Threshold calibration.** Do not copy published thresholds.
  1. Compute genuine (same-ID) and impostor (different-ID) cosine-distance distributions on labelled data that resembles our domain. Use MOT17 crops and our own drone recordings, labelled from the selection anchor plus manual verification.
  2. Pick the operating point by target false-accept rate, for example 1% for lost-search re-acquisition and a looser value for frame-to-frame association.
  3. Calibrate per session too: at selection, measure the target-to-others distance margin. If the nearest other person is closer than the margin, flag "low-separability scene" and lean on kinematics and height.
  4. Convert distances to likelihoods, for example by fitting two Gaussians or Beta distributions to the genuine and impostor sets. They then slot into the existing Bayesian belief tracker the same way the Hellinger term does today.
- **Commercial use.** Prefer NVIDIA ReIdentificationNet ("ready for commercial use") or retrain on permissively licensed data. Most academic re-ID weights are trained on research-only datasets.

### Gaps
- The exact NGC download command and whether NGC requires a login for this model were not verified.
- No confirmation that onnxruntime-gpu 1.20 on JetPack 6.2 ships with the TensorRT execution provider. If it does not, use trtexec-built engines through the TensorRT Python API.
- torchreid's repository licence was not re-verified in this session. It is commonly reported as MIT; the model-zoo page shows only a copyright line.
- The status of DukeMTMC-reID (widely reported as withdrawn by its creators in 2019) was not re-verified; avoid it.

## Q7. Concrete experiments for this Jetson, downloadable datasets and licences, plus an overall ranking by benefit vs effort

### Takeaway
Run three cheap experiments before changing the tracker:
1. **Separability.** Measure histogram-Hellinger versus deep-embedding separability on real labelled crops, with a focus on "hard pairs" whose histogram distance is ≤0.25.
2. **Latency under contention.** Measure trtexec latency and memory for 2–3 candidate re-ID engines while vLLM is running.
3. **Offline replay.** Replay real flight or rosbag footage through the belief tracker with the new identity likelihood plus height and kinematic gating.

The probable winning design is NVIDIA ReIdentificationNet or OSNet-AIN embeddings, an online ridge classifier seeded at selection, a metric-height gate and prediction-consistent re-acquisition.

### Cited Findings
- MOT17: CC BY-NC-SA 3.0, 5.5 GB, 3,993 tracks across 42 sequences. A ready source of identity-labelled pedestrian crops from moving and static cameras — [MOTChallenge MOT17](https://motchallenge.net/data/MOT17/)
- Market-1501: research-only, no commercial use, no redistribution. 751 training identities are cited by NVIDIA — [Hugging Face Market-1501 mirror](https://huggingface.co/datasets/Lekim89/market1501); [NGC model card](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tao/models/reidentificationnet)
- MSMT17: by request — [paperswithcode2 MSMT17](https://paperswithcode2.com/dataset/36)
- TPT-Bench: 48 robot-egocentric sequences with RGB-D, LiDAR and odometry, average 9.6 distractors during target absences, released as ROS bags; licence not stated — [arXiv 2505.07446v2](https://arxiv.org/html/2505.07446v2)
- AG-ReID.v2: 100,502 images, 1,615 IDs, code and data on GitHub — [arXiv 2401.02634](https://arxiv.org/abs/2401.02634v2)
- The generalisation-study benchmark code is public (github.com/moiiai-tech/object-reid-benchmark) — [arXiv 2601.20598](https://arxiv.org/html/2601.20598v1)
- trtexec FP16 is the measurement method NVIDIA uses for its Orin numbers — [NGC model card](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tao/models/reidentificationnet)

### Inferences
**Experiment 1: separability on real crops (CPU or light GPU, offline, about 1 day)**
- Data: MOT17 train ground truth (CC BY-NC-SA; extract person crops with visibility ≥0.6 and height ≥80 px) and/or the Market-1501 test set. If obtainable, add 2–3 TPT-Bench sequences, which are the closest to our setting.
- Compute three features on every crop:
  - our exact part-histogram feature with Hellinger distance
  - ReIdentificationNet ResNet50 cosine distance (ONNX from NGC)
  - OSNet x0.25 / OSNet-AIN x1.0 cosine distance (ONNX exported off-device, or Qualcomm's ONNX)
- Report:
  - (a) ROC AUC and TPR at FPR 1% / 0.1%
  - (b) the key metric: on the subset of different-identity pairs whose histogram distance is ≤0.25 (our "lookalike" regime), the fraction the embedding still separates at a threshold set for 95% same-ID acceptance
  - (c) same-ID embedding drift versus temporal gap (0.07 s to more than 20 s) and lighting, mirroring our histogram drift numbers
- Run with `nice` and a single small batch to respect the shared Jetson, or run on another machine entirely.

**Experiment 2: latency and memory under contention (about 2 hours)**
- Build FP16 engines with trtexec for ReIdentificationNet ResNet50 (deployable_v1.2), OSNet x0.25 and OSNet x1.0/AIN, at batch 1/4/8 with dynamic shapes.
- Measure p50/p99 latency and GPU memory with vLLM idle and loaded.
- Accept a model if p99 is under about 10 ms for batch 8 while vLLM is active.
- Coordinate timing with whoever owns the vLLM workload.

**Experiment 3: offline replay of identity logic (1–3 days)**
- Inputs: real D435i + LiDAR rosbags with lookalike and crossing events, if any were recorded; otherwise record a few with two similarly dressed volunteers.
- Replay through the belief tracker in shadow mode with:
  - (i) the current histogram likelihood
  - (ii) an embedding likelihood calibrated per Experiment 1
  - (iii) (ii) plus a metric-height gate
  - (iv) (iii) plus an online ridge classifier seeded at selection plus prediction-consistent re-acquisition
- Measure lookalike takeover on crossings, adoption during the lost search, and time to correct re-acquisition. Use a paired design over the same events.
- Do not use the Gazebo benchmark to estimate deep re-ID benefit if the lookalikes share textures. Use it only for the height and kinematic components.

**Overall ranking by expected benefit vs effort**

| Rank | Change | Benefit | Effort | What it addresses / notes |
|---|---|---|---|---|
| 1 | Require prediction-consistent entry plus a calibrated "target absent" hypothesis for lost-search re-acquisition | High | Low | The 55–90% adoption. Pure logic; uses the existing map-aware prediction. |
| 2 | Metric-height likelihood/gate from LiDAR range + bbox, with full-body visibility checks | Medium | Low | Removes a share of lookalikes on both crossings and the lost search. |
| 3 | Add a deep embedding (ReIdentificationNet ResNet50 via NGC ONNX → TensorRT; fallback OSNet-AIN x1.0) as an extra identity likelihood alongside the histogram | Medium–high on real imagery; must be measured | Low–medium | Gallery of confident exemplars binned by view angle and range, confidence-gated EMA, discriminativeness-weighted fusion, all appearance gated by kinematic plausibility. |
| 4 | Online target-vs-others ridge classifier (RPF-ReID style) on frozen embeddings, seeded at selection with in-scene negatives, conservative updates plus a reservoir long-term memory | High per the OCLReID/TPT-Bench evidence | Medium | numpy only. |
| 5 | Part/keypoint-aware features (KPR-like) using YOLO-pose or our part split | Highest accuracy on TPT-Bench | High | Heavy Swin backbone, HL3 licence, about 11 FPS in published pipelines. Defer. |
| 6 | Face, gait or clothes-changing re-ID | Low | — | Not recommended for this platform now. |

### Gaps
- Exact Market-1501 download size and official hosting status were not verified; mirrors exist.
- TPT-Bench licence and download size are unknown.
- No source reports the separability of deep embeddings specifically on same-colour-clothing pairs. Experiment 1 is designed to fill this gap.

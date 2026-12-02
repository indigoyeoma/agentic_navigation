# Vision-language(-action) and foundation models for drones and person following: capabilities, Jetson Orin performance, and safe fast-tracker + slow-VLM architectures (2024–2026)

Notes for the report writer. Researched 2026-11-08. Two kinds of source appear below:
- Web sources (papers, model cards, NVIDIA docs), linked by URL.
- **Local measurements on this exact Jetson** (AGX Orin 32 GB, JetPack 6.2, MODE_50W). They come from the lab's `Molmo_testing` project and are linked as `file://` paths. These are the only Orin-32GB-at-50W VLM numbers available. The lab's vLLM server currently holds **Molmo2-ER (FP8) on 127.0.0.1:8092**, so these numbers describe the model already resident on the board. Verified with `GET /v1/models` on 2026-11-08.

Hardware labels used throughout: **[sim]** = simulation result, **[real]** = real-world result, **[offboard GPU]** = inference on a desktop or server GPU over a network, **[onboard]** = runs on the vehicle.

---

## 1. Aerial VLN/VLA and embodied UAV agents (2024–2026): what they achieve, where they run, how fast

### Takeaway
Language-driven drone agents work well only for short-horizon, grounded tasks: point to a thing on the image, then fly a bounded step. The best real-flight result is See, Point, Fly (SPF): 92.7% overall real-world success and 10/10 on person/object follow. It used a cloud-class VLM (Gemini 2.0 Flash) at 0.3–1 Hz with 1.5–3 s latency. Long-horizon aerial VLN remains poor: OpenFly-Agent reaches 26% SR in the real world, AerialVLN baselines about 1–2%, and UAV-ON baselines about 7%. The only VLA found running onboard a drone (GRaD-Nav++ on an Orin Nano) uses a frozen CLIP plus a small MLP head, not an LLM. Real-world success dropped from about 81–83% in simulation to 67%.

### Cited Findings
**See, Point, Fly (SPF), CoRL 2025: training-free VLM waypointing**
- SPF treats action selection as 2D image grounding. The VLM marks 2D waypoints on the image, and these are converted into 3D displacement commands. Closed-loop operation lets it follow moving targets. — [arXiv 2509.22653](https://arxiv.org/html/2509.22653v1); [PMLR v305](https://proceedings.mlr.press/v305/hu25e.html)
- The default VLM is Gemini 2.0 Flash. Ablations tested Gemini 2.0 Flash-Lite, Gemini 2.5 Pro, GPT-4.1, Claude 3.7 Sonnet and Llama 4 Maverick, which are API or cloud-class models. The platform is a DJI Tello EDU driven by RC velocity commands. VLM inference runs at about 0.3–1 Hz, low-level commands at about 10 Hz, and end-to-end latency is about 1.5–3 s, mostly VLM. — [arXiv 2509.22653](https://arxiv.org/html/2509.22653v1)
- [sim, DRL simulator] Overall SR is 93.9% for SPF, 28.7% for PIVOT and 0.9% for TypeFly. [real, Tello] Overall SR is 92.7% for SPF, 5.5% for PIVOT and 23.6% for TypeFly. Real-world **Follow** (person/object) was 10/10 for SPF, 0/10 for PIVOT and 2/10 for TypeFly. — [arXiv 2509.22653](https://arxiv.org/html/2509.22653v1)
- Backbone ablation on navigation tasks: Gemini 2.0 Flash, Gemini 2.5 Pro and GPT-4.1 each reached 100%. Claude 3.7 Sonnet and Llama 4 Maverick reached 93.3%, and Flash-Lite 87%. With the same VLM, "plain VLM predicts action text" reached only 7% and PIVOT 40%. — [arXiv 2509.22653](https://arxiv.org/html/2509.22653v1)
- Failure modes the authors list: VLM hallucination and misinterpretation, poor grounding of small or distant targets, prompt sensitivity, and limited reactivity because of the 1–3 s latency. — [arXiv 2509.22653](https://arxiv.org/html/2509.22653v1)

**TypeFly (TMC 2025): LLM writes a small DSL program**
- GPT-4 (cloud) writes plans in "MiniSpec", a compact drone language, with stream interpreting so the drone starts acting while the LLM is still generating. The authors report up to 62% shorter response time. — [arXiv 2312.14950](https://arxiv.org/abs/2312.14950); [TMC version listing](https://www.bohrium.com/paper-details/typefly-low-latency-drone-planning-with-large-language-models/1165478979289743364-2468)

**UAV-Flow Colosseo (NeurIPS 2025 Datasets & Benchmarks): real-world, language-conditioned fine-grained flight**
- The "Flying-on-a-Word" task trains imitation policies from expert pilot trajectories paired with atomic commands. Example instructions include "Circle around the person". The authors describe it as the first real-world benchmark for language-conditioned fine-grained UAV control. VLA models beat VLN baselines, and spatial grounding is critical. — [NeurIPS proceedings](https://papers.neurips.cc/paper_files/paper/2025/hash/92cfa104db7fdd053492df3589ddfd49-Abstract-Datasets_and_Benchmarks_Track.html); [arXiv 2505.15725](https://arxiv.org/abs/2505.15725v2)

**OpenFly (ICLR 2026): large aerial VLN benchmark**
- 100k trajectories across 18 scenes. [real] OpenFly-Agent reached 26.09% SR and 34.78% oracle SR, above NaVid and NaVILA. Keyframe selection and visual-token merging are credited for the gain. — [ICLR 2026 listing](https://iclr.cc/virtual/2026/poster/10009791); [review summary](https://www.themoonlight.io/review/openfly-a-versatile-toolchain-and-large-scale-benchmark-for-aerial-vision-language-navigation) (secondary; exact seen/unseen tables not retrieved)

**AerialVLN, CityNav and UAV-ON: long-horizon aerial navigation is far from solved**
- [sim] AerialVLN: best baselines reach about 1–1.6% SR on unseen test, against 80.8% for human pilots. — [alphaxiv overview of 2308.06735](https://alphaxiv.org/overview/2308.06735v1) (secondary)
- [sim] CityNav: about 32k language descriptions in real-city 3D. One source reports an absolute gap of about 81% between the best agent and humans, even with map-based planning. — [emergentmind CityNav topic](https://www.emergentmind.com/topics/citynav-dataset) (secondary); [CityNavAgent arXiv 2505.05622](https://arxiv.org/pdf/2505.05622)
- [sim] UAV-ON (open-world aerial object-goal navigation): the best baseline reaches **7.30%** overall SR. The best oracle SR is 26.30% (AOA-V), which had only 4.20% final SR. — [arXiv 2508.00288](https://arxiv.org/html/2508.00288v4)

**CognitiveDrone / RaceVLA (Skoltech, 2025): OpenVLA-style drone VLAs**
- [sim] On CognitiveDroneBench: RaceVLA 31.3%, CognitiveDrone 59.6%, CognitiveDrone-R1 (adds a reasoning VLM) 77.2%. Trained on more than 8,000 simulated trajectories, including a "Human Recognition" category. Outputs 4D action commands from first-person images. — [arXiv 2503.01378](https://arxiv.org/html/2503.01378v1); [HF papers](https://huggingface.co/papers/2503.01378)
- RaceVLA reportedly beats OpenVLA on motion (75.0 vs 60.0) and semantic generalization (45.5 vs 36.3), with mean speed 1.04 m/s and peak 2.02 m/s. This comes from a secondary summary and was not verified in the primary paper. — [deeppaper summary of 2503.02572](https://arxiv.deeppaper.ai/papers/2503.02572v1)

**GRaD-Nav++ (2025): the only VLA found fully onboard a drone**
- [onboard] Runs on a Jetson Orin Nano with a Pixracer and a RealSense D435. A frozen OpenAI CLIP feeds a small mixture-of-experts MLP policy at **25 Hz**. CLIP runs asynchronously and refreshes every 10 steps. — [arXiv 2506.14009](https://arxiv.org/html/2506.14009v1)
- Trained tasks: 83% (20/24) in [sim] vs 67% (16/24) [real]. Unseen tasks: 75% [sim] vs 50% [real]. With only 3 trials per task, the samples are small. Fails on wholly new sub-tasks, and the authors "do not claim … a general solution for open-vocabulary embodied AI". — [arXiv 2506.14009](https://arxiv.org/html/2506.14009v1)

**UAV person-following VLAs**
- **UAV-Track VLA** (arXiv 2604.02241, Apr 2026) is built on π0.5 with a PaliGemma backbone. [sim only, CARLA 0.9.14] Pedestrian "far" tracking SR is **61.76%** vs 44.44% for π0.5 on seen maps, and 55.00% vs 5.88% on unseen maps. Step latency is 57 ms vs 86 ms for π0.5, on hardware not stated. Each episode has 20 pedestrians and 30 vehicles as distractors, but there is no dedicated mechanism for similar-looking people. Physical deployment is future work. — [arXiv 2604.02241](https://arxiv.org/html/2604.02241)
- **WareFly-VLA** (arXiv 2610.08526, Oct 2026): [sim, Isaac Sim] language-guided person following and target approach in warehouses. 507 teleoperated episodes compare SmolVLA, GR00T N1.7, π0 and OpenVLA. Continuous action heads beat discrete tokenization. "Only the forward channel is reliably learnable from a single frame", and foundation-model interfaces transfer poorly from ground and humanoid robots to aerial platforms. Performance drops substantially under strict generalization. No real-world tests. Licence CC BY-NC-ND 4.0. — [arXiv 2610.08526](https://arxiv.org/abs/2610.08526)

### Inferences
- The only drone result with real-world person following and a VLM in the loop (SPF, 10/10 Follow) uses the VLM as a **pointer, not a controller**: image-space waypoints plus a classical controller. This matches the lab's Molmo2 design (point → depth → bounded velocity step). It also suggests that if a foundation model is added to Track Fly, it should emit pixels or boxes and never velocities.
- Every high-performing drone-VLM result either ran on cloud or offboard GPUs (SPF, TypeFly) or was simulation-only (CognitiveDrone, UAV-Track VLA, WareFly, AerialVLN, UAV-ON). End-to-end aerial VLA for person following on an Orin is not established in the literature as of Nov 2026.
- The 1.5–3 s latency SPF tolerates for following a walking person is close to the lab's measured Molmo2-ER point latency on vLLM (0.7–1.7 s, Section 4). The latency class is therefore viable for **slow, supervisory** decisions, not for the 15 Hz tracking loop.

### Gaps
- No aerial VLN/VLA paper found that reports distractor-person robustness (similar clothing) for a drone in the real world.
- AeroVerse, UAV-VLA (satellite mission planning), UAV-VLN and CityNavAgent: exact SR tables and latencies were not retrieved within the time budget.
- SPF does not state whether Gemini is reached over the network. It is presumably a cloud API, but this is not stated explicitly.
- RaceVLA and CognitiveDrone inference hardware and Hz were not found in the snippets retrieved.

---

## 2. Embodied visual tracking / following with VLAs, and language-referred tracking: robustness to similar-looking distractors

### Takeaway
State-of-the-art embodied tracking VLAs (TrackVLA and TrackVLA++, built on 7B LLMs) are clearly better than earlier methods, but **distractors still cost them roughly 20–30 points of success** in simulation. TrackVLA drops from 85.1% to 57.6% SR (STT → DT), and TrackVLA++ from 86.0% to 66.5%. Their language-attribute person recognition is about 80% accurate. All of them run **offboard on an RTX 4090 or A100 at roughly 5–10 Hz**. Zero-shot referring trackers (ReferGPT, CloudTrack) pair a classical tracker with an MLLM matcher, which is the pattern Track Fly can copy.

### Cited Findings
**TrackVLA (CoRL 2025, PKU-EPIC)**
- Architecture: Vicuna-7B backbone, frozen EVA-CLIP encoder, a language-modelling head for recognition and an anchor-based diffusion (DiT) action head for tracking, with a 32-frame history. About **10 FPS** inference. — [arXiv 2505.23189](https://arxiv.org/html/2505.23189v1)
- [sim, EVT-Bench] SR / TR / CR by split:
  - Single-target tracking (STT): 85.1 / 78.6 / 1.65.
  - **Distracted tracking (DT): 57.6 / 63.2 / 5.80.**
  - Ambiguity tracking (AT): 50.2 / 63.7 / 17.1.
  - Baselines on DT: Uni-NaVid 11.3 SR, EVT 3.23 SR, EVT with SoM+GPT-4o 15.7 SR, IBVS 10.6 SR. — [arXiv 2505.23189](https://arxiv.org/html/2505.23189v1)
- Visual recognition test (identify the described person): **TrackVLA 80.7% at 10 FPS vs SoM+GPT-4o 82.4% at 0.1 FPS.** Removing random backgrounds from recognition training dropped accuracy to 67.4%. — [arXiv 2505.23189](https://arxiv.org/html/2505.23189v1)
- [real] Unitree GO2 with a RealSense D455 (RGB 640×480, 90° FOV). Images are compressed and sent to an **offboard RTX 4090** server, and trajectories come back. Locally the robot runs pure pursuit plus LiDAR elastic-band avoidance. Against a **DJI Flip** drone (10 trials per level): Easy 100% vs 100%, Medium (occlusions) 70% vs 90%, Hard (fast target) 50% vs 70%, DJI vs TrackVLA. — [arXiv 2505.23189](https://arxiv.org/html/2505.23189v1)
- Authors' limitations: the narrow 90° FOV, and a waypoint controller that limits speed. — [arXiv 2505.23189](https://arxiv.org/html/2505.23189v1)

**TrackVLA++ (Oct 2025)**
- Built on NavFoM with a Qwen2-7B LLM. Adds Polar-CoT spatial reasoning (target angle and distance tokens) and a **Target Identification Memory (TIM)**: 4 tokens updated by confidence-gated averaging, frozen when an `<invalid>` token says the target is not visible. — [arXiv 2510.07134](https://arxiv.org/html/2510.07134v1)
- [sim, EVT-Bench] Single view: STT 86.0, DT **66.5**, AT 51.2 SR. Four views: STT 90.9, DT 74.0, AT 55.9 SR. Removing TIM drops DT four-view SR from 74.0 to 71.2. — [arXiv 2510.07134](https://arxiv.org/html/2510.07134v1)
- Speed is **4.8 FPS** on the recognition task, against 5.2 FPS without Polar-CoT. [real] GO2 with 4 cameras, **offboard RTX 4090**. Reported gains over TrackVLA of +14 (Obstacle), +7 (Winding) and +17 (Distractor) points, metric presumed to be SR. No UAV experiments. — [arXiv 2510.07134](https://arxiv.org/html/2510.07134v1); [project page](https://pku-epic.github.io/TrackVLA-plus-plus-Web)

**Uni-NaVid (RSS 2025)**
- A video VLA unifying VLN, ObjectNav, EQA and following. About **5 Hz on a single A100** through online token merging. [real] GO2 with D455 and the model on a **remote A100** over the internet. It predicts several future actions per call so the robot can run non-blocking. — [arXiv 2412.06224](https://arxiv.org/html/2412.06224v2); [project page](https://pku-epic.github.io/Uni-NaVid)
- NaVILA splits the problem: the VLA emits mid-level language actions ("move forward 75 cm") and an RL locomotion policy executes them. No Hz figure was found. — [Uni-NaVid/NaVILA search context](https://arxiv.org/html/2412.06224v2)

**Zero-shot referring tracking: tracker plus MLLM matcher**
- **ReferGPT** (CVPR 2025 workshop): a 3D Kalman tracker plus an MLLM that writes spatially aware captions per track, matched to the query with CLIP embeddings and fuzzy matching. Competitive with trained RMOT methods on Refer-KITTI v1, v2 and +, with no training. Code is at Tzoulio/ReferGPT. — [arXiv 2504.09195](https://arxiv.org/html/2504.09195v1); [CVPR listing](https://cvpr.thecvf.com/virtual/2025/35785)
- **CloudTrack** (2024): the closest architecture to "fast onboard tracker + slow VLM verifier" on a UAV.
  - On an **RTX A6000 server**, Grounding DINO detects a superset class ("person"). Each crop, with a 50 px margin, goes to a VLM with the full description.
  - Latency per frame / per object: GPT-4o-mini 6.96 s / 2.24 s; LLaVA-13B 4.92 s / 1.48 s. Runtime grows linearly with the number of detections.
  - The confirmed box initializes an **onboard** tracker: 66 FPS tracker-only and 35.5 FPS pipeline on a Jetson Orin NX.
  - Detection mAP on SARD: GPT-4o-mini 49.4%, LLaVA-13B 42.3%, LLaVA-7B 41.3%, PaliGemma 25.3%, Grounding DINO alone 30.2%.
  - Failure modes: VLMs give random or hallucinated answers on small objects. LLaVA-7B was overly conservative and rejected true positives. Results are prompt-sensitive, and bandwidth stalls slow the cloud path. — [arXiv 2409.16111](https://ar5iv.labs.arxiv.org/html/2409.16111)
- **SDG-Track** (Dec 2025) runs on a Jetson Orin Nano. It recovers lost targets with training-free colour-histogram matching under geometric constraints, deliberately avoiding learned re-ID because of compute cost. YOLOv11 runs below 7 FPS at 1080p on the Orin Nano even with TensorRT FP16. — [arXiv 2512.04883](https://arxiv.org/html/2512.04883v1)

**VLMs as re-identification verifiers**
- Auto-ReID (ACL Findings 2026) argues that general-purpose VLMs lack the fine attribute sensitivity and verification logic that fine-grained re-ID needs, and proposes tuned pairwise verification with corrective instructions. A 2026 zero-shot text-description re-ID study reports retrieval comparable to a supervised CNN, but flags attribute inconsistency across viewpoints and weak discrimination between visually similar instances. — [ACL Findings 2026.312](https://aclanthology.org/2026.findings-acl.312.pdf); [ChatReID arXiv 2502.19958](https://web3.arxiv.org/pdf/2502.19958) (search-snippet level; full papers not read)

### Inferences
- Even with a 7B LLM, attribute training and memory, simulated distracted-tracking SR is only 57–74%. TrackVLA's recognition accuracy (about 80%) is comparable to GPT-4o with set-of-marks. A VLM alone will therefore **not** eliminate Track Fly's 24–39% takeover rate. It is useful as **one vote** in a gated decision alongside geometry (LiDAR range continuity, motion prediction) and the colour histogram.
- The two cases differ in how much latency they tolerate. Re-acquisition after loss (the 55–90% wrong-adoption problem) tolerates about 1 s: the drone is already holding or searching, so a verifier delay costs little. Mid-track takeovers happen within a few frames at 15 Hz. A 1 Hz verifier can only detect a takeover after the fact and trigger hold or re-verify, not prevent it. **The verifier therefore offers the most benefit for re-acquisition gating.**
- CloudTrack's per-object VLM cost scaling linearly with candidate count means the verifier should only see the top-k (1–3) geometrically plausible candidates, never every person.
- TrackVLA++'s confidence-gated memory (freeze identity memory when not confidently visible) maps directly onto Track Fly's colour-histogram update. The cheap transferable idea is to stop updating the appearance model whenever the identity confidence is low or a distractor is near.

### Gaps
- Language-guided single-object trackers (JointNLT, UVLTrack, VLT, Elysium, OVTrack) on distractor-heavy subsets: no Orin latency or distractor-specific numbers were retrieved.
- No published measurement was found of VLM pairwise "same person?" accuracy on similar-clothing pairs. This is exactly the experiment proposed in Section 7.
- TrackVLA and TrackVLA++ weights and licence were not checked.

---

## 3. Open-vocabulary / referring detection and pointing models for target selection and verification: accuracy, Orin latency, licences

### Takeaway
Two tiers exist.
- **Fast open-vocabulary detectors** (YOLOE, YOLO-World v2, NanoOWL, Grounding DINO 1.5 Edge) run at 10–95 FPS on Orin-class hardware. They handle category- and attribute-level prompts ("person in red") with LVIS AP around 33–36, but cannot do fine identity reasoning.
- **Pointing/grounding VLMs** (Molmo2, Moondream 3, Qwen2.5-VL/Qwen3-VL) reach roughly 85–94% on RefCOCO-style referring tasks, at 0.2–1.5 s per query on Orin.

On this Jetson, Molmo2-ER is already resident and measured: **94% RefCOCO pointing hit, 0% absent-target false positives (n=32), and 0.73–1.67 s per point on vLLM FP8.** Licences matter. YOLOE and YOLO-World (Ultralytics) are AGPL or GPL. Moondream 3 is under BSL 1.1. Qwen2.5-VL-3B is under a research licence. Molmo2 is Apache 2.0 but marked for research and educational use.

### Cited Findings
**Pointing VLMs: local measurements on this Jetson (AGX Orin 32 GB, JP 6.2, MODE_50W)**
- RefCOCO pointing (100 samples: 50 testA people + 50 testB objects; hit = first point inside the GT mask):
  - Molmo2-4B: **92%** overall, 92% on people.
  - Molmo2-4B at 1 crop: 92% overall, 88% on people.
  - **Molmo2-ER: 94%** overall, 90% on people, 98% on objects.
  - "No point" rate 1%. — [local REPORT.md](file:///home/cpsl/drone_vla/Molmo_testing/results/REPORT.md)
- Absent-target hallucination, a safety test: asked to point at objects not present in office frames (8 objects × 4 frames, n=32), both Molmo2-4B and Molmo2-ER had a **0% false-positive rate**. Typical answer: "There are none." — [local REPORT.md](file:///home/cpsl/drone_vla/Molmo_testing/results/REPORT.md)
- Left/right spatial QA on RefCOCO pairs: Molmo2-4B 86%, Molmo2-ER 90% (n=50). Video tracking on simulated drone ego-motion clips (8 frames @ 2 fps, 12 clips): Molmo2-ER 92% hit with transformers bf16, and **89.6% on vLLM FP8**. — [local REPORT.md](file:///home/cpsl/drone_vla/Molmo_testing/results/REPORT.md); [local server README](file:///home/cpsl/drone_vla/Molmo_testing/server/README.md)
- Molmo2 (Ai2, Dec 2025) comes as 4B, 8B and 7B-O variants. Ai2 claims Molmo2 is the strongest video tracker in its evaluations, beating open VLMs, Sa2VA and Molmo+SAM2 baselines, and Gemini 3 Pro on video tracking benchmarks. Ai2 also says video grounding remains hard, with no model above 40%. — [Ai2 press release](https://secure.businesswire.com/news/home/20251216910167/en/Ai2-Releases-Molmo-2-State-of-the-Art-Open-Multimodal-Family-for-Video-and-Multi-Image-Understanding); [Ai2 blog](https://allenai.org/blog/molmo2)
- **Molmo2 licence: Apache 2.0**, "intended for research and educational use" under Ai2's Responsible Use Guidelines. Some training data is academic or non-commercial only. — [HF model card allenai/Molmo2-4B](https://huggingface.co/allenai/Molmo2-4B)

**Other grounding VLMs**
- **Moondream 3 Preview** (9B MoE, about 2B active): RefCOCO 91.1, RefCOCO+ 81.8, RefCOCOg 88.6 on detection. Some figures were computed on 100-question random samples. Frontier chat models were queried through templates, which is not a fair comparison. Skills include point, detect, count and segment. Licence: **Business Source License 1.1** with an additional use grant; commercial hosting needs an agreement. Moondream 3.1 has a new "Moondream Model License" and preliminary numbers. — [Moondream docs](https://docs.moondream.ai/); [Moondream models](https://moondream.ai/models)
- **Qwen2.5-VL-3B** averages about 85.0 across RefCOCO, RefCOCO+ and RefCOCOg (third-party evaluations in the PerceptionLM and InternVL3 papers). **Qwen2.5-VL-7B** averages 86.6 per the InternVL3.5 paper, while PerceptionLM lists 85.0; values vary by evaluation setup. — [InternVL3 arXiv 2504.10479](https://arxiv.org/pdf/2504.10479); [PerceptionLM arXiv 2504.13180](https://arxiv.org/pdf/2504.13180); [InternVL3.5 arXiv 2508.18265](https://arxiv.org/pdf/2508.18265)
- **Qwen2.5-VL-3B licence is `qwen-research`** (Qwen Research License, not Apache). The 7B is reported as Apache 2.0, but only community discussion confirms this. — [HF Qwen2.5-VL-3B discussion](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/discussions/12); [HF Qwen2.5-VL-7B discussion](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/discussions/31)
- **Qwen3-VL** (2B/4B/8B/32B dense): the technical report evaluates RefCOCO/+/g. Its RefCOCO-avg row reads 84.8–89.1 across sizes, but per-size assignment could not be confirmed from the snippet. NVIDIA's EGM-8B fine-tune reports 91.4 vs 87.8 average IoU for base Qwen3-VL-8B-Thinking. The licence is reportedly Apache 2.0, unverified. — [Qwen3-VL tech report arXiv 2511.21631](https://arxiv.org/pdf/2511.21631); [EGM-8B page](https://friendli.ai/models/nvidia/EGM-8B)

**Fast open-vocabulary detectors**
- **Grounding DINO 1.5 Edge:** zero-shot LVIS-minival **33.5 AP at 10.7 FPS on Orin NX** (640×640, TensorRT), and 36.2 AP at 5.5 FPS at 800×1333. For comparison, YOLO-World v2-L is 32.9 AP and OmDet-Turbo-T 30.3 AP. Access is through the DeepDataSpace API; the API repo is Apache 2.0, but whether downloadable Edge weights exist is unclear. — [arXiv 2405.10300](https://arxiv.org/pdf/2405.10300); [IDEA API repo](https://github.com/idea-research/grounding-dino-1.5-api)
- **YOLOE** (ICCV 2025, THU-MIG): text, visual or prompt-free detection and segmentation in one model. YOLOE-v8-S beats YOLO-Worldv2-S by +3.5 LVIS AP, with 3× less training cost and 1.4× faster inference on a **T4** (no Jetson numbers found). Built on Ultralytics, **AGPL-3.0**. — [arXiv 2503.07465](https://arxiv.org/html/2503.07465v2); [Roboflow licence page](https://roboflow.com/model-licenses/yoloe); [Ultralytics licence](https://www.ultralytics.com/request-license)
- **NanoOWL** (NVIDIA, OWL-ViT via TensorRT): the repo table lists **95 FPS** (ViT-B/32) and **25 FPS** (ViT-B/16) on AGX Orin, and supports AGX Orin 32 GB on JetPack 6. A forum user measured 40–60 ms per call (about 18 FPS) on AGX Orin 64 GB, so benchmark method matters. Its "tree prompt" allows nested detect-then-classify, e.g. person → [red jacket, blue jacket]. — [Jetson AI Lab NanoOWL tutorial](https://www.jetson-ai-lab.com/tutorials/nanoowl); [NVIDIA forum](https://forums.developer.nvidia.com/t/nanoowl-inference-takes-more-time-than-nanoowl-official-github-shows/293051)
- Jetson AI Lab's archived ViT table for **Orin Nano** (units not stated; deprecated page): Grounding DINO 4.11 (original) / 6.23 (Super), SAM2-base 4.42 / 6.34, CLIP ViT-B/32 196 / 314. — [Jetson AI Lab archive benchmarks](https://www.jetson-ai-lab.com/archive/benchmarks.html)

### Inferences
**Licensing.** Track Fly already uses YOLOv8n (Ultralytics, AGPL-3.0), so YOLOE adds no new licence class. Moondream 3 (BSL) and Qwen2.5-VL-3B (research licence) are risky if the project ever leaves research use. Molmo2 (Apache 2.0, research-use note) and Qwen3-VL (reportedly Apache 2.0) are the cleanest choices.

**Recommended split for target selection** ("follow the person in the red jacket"):
- Molmo2-ER is already loaded, so it adds no memory cost. It points at the target, and the point is associated to the YOLO box that contains it.
- The operator confirms with one click. This replaces searching for the person, but keeps the human in the loop.
- RefCOCO testA (people) at 90–92% gives a realistic prior: roughly 1 in 10 language selections would pick the wrong person, so confirmation is mandatory.

**Verification models.**
- Fast detectors (NanoOWL or YOLOE) can serve as a **per-frame attribute pre-filter**, e.g. "is this candidate wearing red?". They cannot distinguish two people in the same outfit.
- Only a VLM, or a dedicated re-ID embedding, can attempt identity verification, and the literature says even that is weak on visually similar instances.

### Gaps
- Florence-2, PaliGemma 2, SmolVLM2, OWLv2 and InternVL3: no first-party RefCOCO-plus-AGX-Orin latency pairs were found. Third-party Florence-2 Orin numbers (60.5 tok/s; a "Florence-2-Edge" at 31 ms) are from unverified sites and excluded.
- YOLOE TensorRT export with text prompts on Jetson was not confirmed; no Jetson FPS was found.
- Moondream 3 latency on AGX Orin was not found. One secondary source says the hosted endpoint shuts down on 13 Nov 2026 after an acquisition, with weights staying open. This is unverified. — [OrcaRouter blog](https://www.orcarouter.ai/blog/moondream-3-preview-endpoint-shutdown)

---

## 4. VLM inference on Jetson AGX Orin: TTFT, tokens/s, memory, runtimes, and co-running with a real-time detector

### Takeaway
On this board at 50 W, the resident **Molmo2-ER on vLLM FP8** answers:
- a yes/no question in about **1.0 s**,
- a single point in **0.73 s** (1 crop, forced prefix) to **1.4 s** (default),
- a one-sentence caption in **2.3 s**.

It decodes at about 35 ms/token with 5.7 GiB of weights. NVIDIA's TensorRT Edge-LLM numbers for AGX Orin 64 GB are an order of magnitude faster per request on small images, for example Qwen3-VL-2B INT4 at **46 ms TTFT and 99 tok/s, 4.5 GB**. That makes 2–5 Hz verification plausible with a 2B model, but those numbers come from a different JetPack, a different memory size and an unknown power mode. No source quantifies YOLO slowdown when a VLM shares the Orin GPU, so this must be measured.

### Cited Findings
**Local measurements, this Jetson** (AGX Orin 32 GB, JetPack 6.2, MODE_50W, CPU 1.5 GHz, GPU 816 MHz)
- **Molmo2-ER, vLLM 0.20, FP8 language model** (vision encoder kept in bf16), median latency per request, 640×480 frame:

  | Request | Latency |
  |---|---|
  | Point, full answer | 1.67 s |
  | Point, fast | 1.40 s |
  | Point, 2 crops | 1.18 s |
  | Point, 1 crop | 1.01 s |
  | **Point, 1 crop + forced prefix** | **0.73 s** |
  | **Yes/no** | **1.02 s** |
  | Caption | 2.31 s |
  | Action JSON | 1.59 s |
  | 8-frame video track | 6.64 s |
  | 16-frame video track | 12.57 s |

  - Phase split: image plus prompt 0.87 s, decode **35 ms/token** (164 ms/token in HF transformers).
  - Weights 9.1 GiB in bf16 vs **5.7 GiB in FP8**. Energy per point is 44 J. Accuracy is unchanged: RefCOCO 94% and 92% at 1 crop.
  - Server memory share is `MOLMO_GPU_UTIL` 0.25 by default. — [local server README](file:///home/cpsl/drone_vla/Molmo_testing/server/README.md)
- The same models in **HF transformers bf16**:
  - TTFT (vision + prefill) is about 1.10 s at default crops and 0.58 s at 1 crop. Decode is 160–166 ms/token.
  - A point takes 3.56 s and a yes/no 1.50 s, at 21–26 W board power and 64–85% GPU utilization.
  - Phase split: vision encoder 475 ms, LLM prefill 623 ms. — [local REPORT.md](file:///home/cpsl/drone_vla/Molmo_testing/results/REPORT.md)
- Earlier local runs:
  - llama3.2-vision 11B on Ollama: 11.86 s per short answer, about 10 tok/s.
  - LLaVA-1.5-7B in HF: 1.46 s for a 7-token answer, 122 ms/token. — [local REPORT.md](file:///home/cpsl/drone_vla/Molmo_testing/results/REPORT.md)
- Memory notes: Molmo2-8B needs about 19.5 GiB free and only one large model fits at a time. All GPU jobs share a `.gpu.lock` file. llama.cpp has no Molmo2 support. JPEG frames lowered tracking from 90% to 81%, so BMP is used. — [local Molmo README](file:///home/cpsl/drone_vla/Molmo_testing/README.md); [local server README](file:///home/cpsl/drone_vla/Molmo_testing/server/README.md)
- The lab's `qwen_test` has TensorRT Edge-LLM engines for Qwen3.5-9B AWQ (LLM plus visual engine) built and tested on this Jetson. It notes that llama.cpp was the winning runtime for its Qwen GGUF models. — [local qwen_test README](file:///home/cpsl/drone_vla/qwen_test/README.md); [local server README](file:///home/cpsl/drone_vla/Molmo_testing/server/README.md)

**NVIDIA TensorRT Edge-LLM 0.10 on AGX Orin 64 GB** (BS=1, "vanilla", INT4 AWQ LLM / FP16 ViT, about 292–296 input tokens incl. image; software listed as JetPack 7.2, CUDA 13.2, TRT 10.16):

| Model | TTFT | Decode | ViT | GPU memory |
|---|---|---|---|---|
| Qwen3-VL-2B | 45.7 ms | 98.9 tok/s | 36 ms | 4.55 GB |
| Qwen3-VL-4B | 105.7 ms | 54.7 tok/s | 37 ms | 6.08 GB |
| Qwen3-VL-8B | 178.3 ms | 32.1 tok/s | 53 ms | 9.0 GB |
| Qwen3.5-0.8B VLM | 83.5 ms | 157.8 tok/s | — | 2.78 GB |
| Qwen3.5-2B VLM | 106.7 ms | 83.2 tok/s | — | 4.75 GB |
| Qwen3.5-4B VLM | 197.5 ms | 47.3 tok/s | — | 6.46 GB |
| Qwen3.5-9B VLM | 275.3 ms | 27.9 tok/s | — | 9.85 GB |

With 2,048 input tokens, Qwen3-VL-2B prefill is 298 ms and Qwen3-VL-8B 1,388 ms. — [TensorRT Edge-LLM performance benchmarks](https://nvidia.github.io/TensorRT-Edge-LLM/latest/user_guide/performance/performance-benchmarks.html)

**Other sources**
- **vLLM, Qwen2.5-VL-3B on AGX Orin 64 GB** (forum): a user got about 30 tok/s (w4a16, concurrency 8, 2048 in / 128 out) against NVIDIA's published 216. NVIDIA staff reproduced **225.65 output tok/s aggregate** at concurrency 8. This is a throughput figure, not single-request latency. — [NVIDIA forum](https://forums.developer.nvidia.com/t/the-token-speed-of-qwen-2-5-vl-3b-model-is-very-lower-on-jeston-agx-orin/345073)
- On AGX **Thor** (for context): Qwen2.5-VL-3B 71.7 tok/s at concurrency 1, Qwen2.5-VL-7B 45 tok/s (vLLM). — [NVIDIA Jetson benchmarks page](https://developer.nvidia.com/embedded/jetson-nano-dl-inference-benchmarks)
- VILA1.5-3B is about **7 fps on Orin** per an NVIDIA forum reply, with `nvpmodel -m 0` and `jetson_clocks` recommended. The post is undated and the conditions are unclear. — [NVIDIA forum](https://forums.developer.nvidia.com/t/vlm-refresh-rate/315785/4)
- Jetson AI Lab archived **Orin Nano** VLM table (units not stated; deprecated page; original / Super): VILA1.5-3B 0.7 / 1.06, Qwen2-VL-2B 2.8 / 4.4, InternVL2.5-4B 2.5 / 5.1, PaliGemma2-3B 13.7 / 21.6, SmolVLM-2B 8.1 / 12.9. — [Jetson AI Lab archive benchmarks](https://www.jetson-ai-lab.com/archive/benchmarks.html)

**Co-running a VLM with a real-time detector**
- No source measures the YOLO slowdown under a co-resident LLM or VLM on Orin. The general mechanisms are documented:
  - Time-slicing and preemption when several processes share the GPU, with more blocking beyond about four processes (Orin Nano). — [imec study](https://imec-publications.be/bitstreams/99035855-96ef-47c7-832e-3fc6890a7a47/download)
  - Contention when GPU and DLAs are used together on AGX Orin. — [arXiv 2503.09546](https://arxiv.org/html/2503.09546v1)
  - Per-inference latency rises when kernels wait on SMs or memory bandwidth held by another model. — [NVIDIA forum](https://forums.developer.nvidia.com/t/running-multiple-parallel-pipeline-with-nvinfer-vs-batched-inference/379270)
  - An on-device LLM (Gemma-2B on Orin NX/Nano) slows noticeably under concurrent foreground activity. — [CLONE arXiv 2506.02847](https://arxiv.org/pdf/2506.02847)
- Reference point: YOLOv8n 640×640 TensorRT FP16 runs at about 4.4 ms on an Orin Nano 8 GB, isolated. — [community benchmark](https://github.com/hokwangchoi/jetson-orin-nano-benchmarks)

### Inferences
**Usable rates on today's stack.** With the resident Molmo2-ER server, a yes/no identity check is about 1.0 s and a 1-crop point about 0.7–1.0 s. That gives an **asynchronous supervisor at about 0.5–1 Hz** with no new model loaded. A multi-image prompt (reference crops plus candidate crop) will cost more prefill. This is unmeasured; a rough extrapolation from 0.58 s per 1-crop image in TTFT gives about 1.5–2.5 s.

**Faster path.** A 2B–4B Qwen3-VL engine on TensorRT Edge-LLM could plausibly answer a short yes/no on small crops in roughly 0.1–0.3 s:
- TTFT 46–106 ms plus a few tokens at 55–99 tok/s, scaled down for the 32 GB board at 50 W.
- That would allow 2–5 Hz verification.
- It needs about 4.5–6 GB more unified memory and must not starve the Molmo server or the drone stack.
- Treat this as a hypothesis until measured. The NVIDIA rows used a different JetPack, the 64 GB board and an unstated power mode.

**Power mode.** MODE_50W caps the GPU at 816 MHz. MAXN would speed every stage but was not measured, and on a flying hexacopter power and thermal limits apply.

**Contention.** LLM decode is memory-bandwidth-bound and Orin's memory is unified. Concurrent VLM decode is therefore most likely to raise YOLO and ranging **tail** latency (p99), not the median. This must be measured before any flight; it is Experiment 3 in Section 7.

### Gaps
- No first-party AGX Orin 32 GB numbers for Qwen2.5-VL-3B/7B, VILA1.5-3B, NVILA, InternVL3, Gemma 3 4B, Moondream or SmolVLM2 with image TTFT. The Jetson AI Lab Orin charts are images only.
- Power mode and image resolution for the TensorRT Edge-LLM Orin rows are not stated. It is also unclear whether JetPack 7.2 rows apply to Orin on JP 6.2; the lab did build Edge-LLM engines on JP 6.2, but no latency was recorded in the build notes.
- No measurement of detector or VLM interference on Orin was found.

---

## 5. Architectures for using a slow VLM safely: asynchronous verifier, language re-acquisition, operator summaries, dual-system designs

### Takeaway
The pattern is well established in tracking and in robotics:
- **PTAV** (2017–18): a fast tracker plus an asynchronous verifier thread that corrects the tracker only when needed.
- **Helix**: S1 at 200 Hz, S2, a 7B VLM, at 7–9 Hz, on separate embedded GPUs, with a training-time latency offset.
- **Hi Robot**: a high-level VLM over a low-level VLA.
- **CloudTrack**: an onboard tracker plus a cloud VLM verifier.

For Track Fly the safe form is a **slow VLM that only votes on identity and points at candidates, with the result timestamp-aligned to the tracker's history**. Geometry and the existing belief tracker must agree before any switch, and the VLM never commands motion. Ranked by benefit versus effort, the best first step is gating re-acquisition after loss, where 1 s latency is harmless.

### Cited Findings
**Dual-system precedents**
- **Figure Helix:**
  - System 2 is a 7B open-weight VLM at **7–9 Hz**. System 1 is an 80M cross-attention transformer at **200 Hz**.
  - S2 passes a single continuous latent vector to S1.
  - Each robot has dual low-power embedded GPUs, with S1 and S2 each on a dedicated GPU.
  - Training applies a temporal offset between S1 and S2 inputs, "calibrated to match the gap between S1 and S2's deployed inference latency". No millisecond latencies are given. — [Figure Helix](https://www.figure.ai/news/helix)
- **Hi Robot** (Physical Intelligence, ICML 2025): a high-level VLM, on the same backbone as π0, reasons over prompts and feedback and issues language sub-commands to a low-level VLA. PI reports 40% higher instruction-following accuracy than GPT-4o-based high-level control. No latency figures were found. — [arXiv 2502.19417](https://arxiv.org/html/2502.19417v2); [PI research page](https://www.pi.website/research/hirobot)
- **PTAV:** a fast tracker T for real-time inference plus a verifier V that checks sampled frames and corrects T only when needed. They run in separate threads, asynchronously. — [arXiv 1801.10496](https://arxiv.org/pdf/1801.10496)
- **SPLT:** the verifier improves long-term tracking "by a large margin" but slows the tracker significantly when run inline. — [ICCV 2019 SPLT](https://openaccess.thecvf.com/content_ICCV_2019/papers/Yan_Skimming-Perusal_Tracking_A_Framework_for_Real-Time_and_Robust_Long-Term_Tracking_ICCV_2019_paper.pdf)
- A long-term tracking evaluation found that some trackers with re-detection (LCT, PTAV) "nearly never" re-detected the target because they searched only near the last position. — [arXiv 1906.08675](https://arxiv.org/pdf/1906.08675)
- **GRaD-Nav++:** CLIP refreshes asynchronously every 10 steps while a 25 Hz policy flies. **Uni-NaVid:** predicts several future actions per call so the robot runs non-blocking at about 5 Hz of model updates. — [arXiv 2506.14009](https://arxiv.org/html/2506.14009v1); [arXiv 2412.06224](https://arxiv.org/html/2412.06224v2)
- **CloudTrack:** detector proposes, VLM verifies per-crop (1.5–2.2 s per object), onboard tracker follows. Failure modes are small-object hallucination, over-conservative small VLMs and prompt sensitivity. — [arXiv 2409.16111](https://ar5iv.labs.arxiv.org/html/2409.16111)
- **TrackVLA++ TIM:** identity memory is updated only when reasoning confidence is high, and frozen on `<invalid>` (target not visible). Removing it costs 2.8 SR points on DT. — [arXiv 2510.07134](https://arxiv.org/html/2510.07134v1)

**Hallucination and gating evidence**
- Local absent-target test: Molmo2-4B and Molmo2-ER returned 0/32 false points. Forcing the answer prefix assumes the target is visible, so it must only be used when the detector already has a candidate. — [local REPORT.md](file:///home/cpsl/drone_vla/Molmo_testing/results/REPORT.md)
- SPF lists VLM hallucination and poor small or distant target grounding among its failure modes. CloudTrack reports random or hallucinated answers on small objects and LLaVA-7B rejecting true positives. — [arXiv 2509.22653](https://arxiv.org/html/2509.22653v1); [arXiv 2409.16111](https://ar5iv.labs.arxiv.org/html/2409.16111)
- Molmo2-ER RefCOCO people pointing is 90%. TrackVLA's description-based person recognition is 80.7%. — [local REPORT.md](file:///home/cpsl/drone_vla/Molmo_testing/results/REPORT.md); [arXiv 2505.23189](https://arxiv.org/html/2505.23189v1)

### Inferences
**Proposed architecture: "Track Fly Supervisor"**, an asynchronous, advisory sidecar node. Rules:
1. **Never in the control path.** The VLM node publishes only `identity_vote{track_id, frame_stamp, verdict, confidence}` and `language_point{u, v, frame_stamp}`. The belief tracker treats these as one more likelihood term. The follower and the SUPER planner never subscribe to the VLM.
2. **Time alignment.** Every request carries the frame timestamp and the candidate track IDs at that time. The answer is applied to the track history at that stamp, as in Helix's latency-offset idea, and discarded if the track ID no longer exists or the answer is older than about 2–3 s.
3. **Agreement rule.**
   - An identity switch or adoption requires VLM "yes" **and** geometric plausibility: LiDAR range and position within a gate predicted from the last motion, plus colour-histogram distance below threshold.
   - A VLM "no" can only *block* or *demote*: it triggers hold-position or search, never "go to the other person".
   - A disagreement goes to a visible alert on the dashboard, with the operator as final arbiter.
4. **Gate hallucination.**
   - Ask closed-form questions (yes/no, or "point or say none") about **detector-proposed crops only**.
   - Use the forced pointing prefix only when YOLO already has a box.
   - Require two consecutive consistent votes before adoption.
   - Log abstentions ("There are none") as "unknown", never "no".
5. **Freeze appearance updates** (TrackVLA++ TIM-style) when a distractor is within an overlap or proximity gate or the VLM confidence is low. This stops the colour histogram drifting toward an intruder.

**Ranked by benefit vs effort:**

| Rank | Use | Benefit | Effort | Notes |
|---|---|---|---|---|
| 1 | **Re-acquisition gate after loss** | **High.** Targets the 55–90% wrong-adoption rate. | **Low.** Reuses the resident Molmo2-ER server; one ROS node; yes/no prompt with reference crops. | The drone is already holding or searching, so 1–2 s per check is acceptable. |
| 2 | **Language-specified target selection** with click confirmation | Medium-high: removes manual searching and enables re-acquisition by description ("the person in the red jacket") | Low (point → YOLO box association) | RefCOCO people about 90%, so keep human confirmation. |
| 3 | **Crossing-event identity audit** while tracking | Medium-high: targets the 24–39% takeovers, but detects them after the fact | Medium: needs crossing detection, timestamp alignment and hold logic | Runs at about 0.5–1 Hz only when a distractor is near, which saves GPU. |
| 4 | Operator scene and intent summaries (captions every 3–10 s) | Medium (situational awareness) | Low (2.3 s per caption on vLLM FP8) | Display only. |
| 5 | Faster 2B–4B verifier on TensorRT Edge-LLM (Qwen3-VL-2B/4B) | Medium: could raise audit rate to 2–5 Hz | Medium-high: build engines, memory budget, contention testing | Licence reportedly Apache 2.0; verify. |
| 6 | Fast open-vocabulary pre-filter (NanoOWL or YOLOE attribute prompts) per frame | Low-medium: separates different clothing only | Medium | YOLOE is AGPL. Does not help with same-clothing distractors. |
| 7 | End-to-end tracking VLA (TrackVLA-style) | Unproven for drones | Very high | Needs offboard 4090-class GPU and sim training; distracted SR still 57–74% in sim. Not recommended. |

### Gaps
- No published drone system combining an onboard real-time person tracker with an **onboard** VLM verifier and reporting identity-error rates was found. CloudTrack's VLM was on a server.
- Hi Robot and Helix latencies (milliseconds) are not published. Only rates (Hz) are given for Helix.
- No published numbers were found for VLM pairwise same-person accuracy on similar clothing; the experiment in Section 7 would supply this.

---

## 6. Safety and robustness of VLA/VLMs on drones, and evaluation benchmarks

### Takeaway
Safety research on VLAs (adversarial patches, backdoors, jailbreak-style attacks) is active, with attack success above 50% in embodied safety benchmarks, but **no drone-specific VLA attack study was found**. The main practical risks for Track Fly are:
- hallucinated or wrong-person targets (about 10–20% error in referring and recognition tasks),
- stale decisions from 1–3 s latency,
- prompt sensitivity.

All three are mitigated by keeping the VLM advisory and gated, as in Section 5. Relevant benchmarks for evaluation are EVT-Bench (DT and AT splits), UAV-Flow, OpenFly, UAV-ON, CognitiveDroneBench, Refer-KITTI (RMOT) and RefCOCO (testA, RefCOCO+).

### Cited Findings
**Attacks on VLAs**
- **AttackVLA** (Nov 2025) benchmarks adversarial and backdoor attacks on VLAs. Its BackdoorVLA makes a model execute an attacker-chosen long action sequence when a trigger appears. — [arXiv 2511.12149](https://arxiv.org/html/2511.12149v1)
- **Jones et al.** (2025) present the first study of adversarial attacks on VLA-controlled robots, motivated by LLM jailbreak vulnerabilities carrying over. — [arXiv 2506.03350](https://arxiv.org/abs/2506.03350)
- **Annie** (2025): a 2,400-sequence embodied-AI safety benchmark whose attack framework exceeds 50% attack success across all safety categories. — [arXiv 2509.03383](https://arxiv.org/html/2509.03383v1)
- **Adversarial patches** in the camera view disrupt robot action generation, demonstrated digitally and physically. — [arXiv 2411.13587](https://arxiv.org/abs/2411.13587v1)

**Reliability limits from drone papers**
- SPF: hallucination, small or distant target grounding, prompt sensitivity, 1–3 s latency. — [arXiv 2509.22653](https://arxiv.org/html/2509.22653v1)
- CloudTrack: small-object hallucination and bandwidth stalls. — [arXiv 2409.16111](https://ar5iv.labs.arxiv.org/html/2409.16111)
- GRaD-Nav++: sim-to-real drop from about 81% to 67%. — [arXiv 2506.14009](https://arxiv.org/html/2506.14009v1)
- WareFly-VLA: poor transfer of ground or humanoid VLA interfaces to aerial platforms; only the forward channel is reliably learnable from a single frame. — [arXiv 2610.08526](https://arxiv.org/abs/2610.08526)

**Local safety design**
- The lab's Molmo VLA harness is shadow by default. Live mode requires connected + armed + GUIDED with fresh pose, has a deadman, caps commands (≤0.3 m/s forward, ≤20° yaw per 1 s step) and adds a depth obstacle guard. The README also notes a MAVROS frame pitfall: `setpoint_velocity` defaults to LOCAL_NED/ENU, so `linear.x` means east. — [local Molmo README](file:///home/cpsl/drone_vla/Molmo_testing/README.md)

**Benchmarks**

| Benchmark | Measures | Source |
|---|---|---|
| EVT-Bench | STT, DT (distracted) and AT (ambiguous) splits; SR, TR, CR | [arXiv 2505.23189](https://arxiv.org/html/2505.23189v1) |
| UAV-Flow Colosseo | Real-world, fine-grained language flight | [NeurIPS 2025](https://papers.neurips.cc/paper_files/paper/2025/hash/92cfa104db7fdd053492df3589ddfd49-Abstract-Datasets_and_Benchmarks_Track.html) |
| OpenFly | Aerial VLN, 100k trajectories | [ICLR 2026](https://iclr.cc/virtual/2026/poster/10009791) |
| UAV-ON | Aerial object-goal navigation | [arXiv 2508.00288](https://arxiv.org/html/2508.00288v4) |
| CognitiveDroneBench | Cognitive drone tasks | [arXiv 2503.01378](https://arxiv.org/html/2503.01378v1) |
| Refer-KITTI | Referring multi-object tracking | [ReferGPT arXiv 2504.09195](https://arxiv.org/html/2504.09195v1) |
| UAV-Track VLA dataset | CARLA aerial tracking, LeRobot format | [arXiv 2604.02241](https://arxiv.org/html/2604.02241) |

### Inferences
- For a person-follower, the most relevant attacks are **physical**: adversarial patches or clothing, a look-alike person, and text on clothing or signs read by the VLM as instructions. A prompt-injection-like failure ("follow me instead" written on a shirt) is plausible for any VLM that reads text in the image. Closed-form identity questions and never giving the VLM a free-form action vocabulary limit this attack surface.
- Hallucination evaluation for Track Fly should report, per operating point:
  - the **false-adoption rate** (VLM says "same person" for a distractor),
  - the **false-rejection rate**,
  - **abstention**,
  - and latency.

  The absent-target test (0/32) should be extended to "present but different person" cases, which is the harder and more relevant one.

### Gaps
- No drone-specific adversarial or prompt-injection study against a VLA or VLM follower was found.
- No published hallucination rate was found for VLM identity verification on look-alike persons.

---

## 7. Concrete experiments for this Jetson (without disturbing the resident vLLM server)

### Takeaway
Three light experiments can quantify what a slow VLM buys Track Fly. Each reuses the **already-running Molmo2-ER vLLM server** (port 8092) at low request rates, or the existing local RefCOCO harness, so no new large model is loaded:
- **E1: identity verification** on similar-clothing pairs, to measure false-adoption reduction.
- **E2: language-specified target selection** on RefCOCO people plus YOLO association.
- **E3: co-running contention**: YOLO and ranging p99 latency while the VLM answers at 1 Hz.

### Cited Findings
- The resident server is Molmo2-ER on vLLM, OpenAI-compatible, on 127.0.0.1:8092, FP8, with `MOLMO_GPU_UTIL` 0.25 by default. Measured latencies: point 0.73–1.67 s, yes/no 1.02 s. GPU jobs coordinate through `.gpu.lock`. — [local server README](file:///home/cpsl/drone_vla/Molmo_testing/server/README.md); [local Molmo README](file:///home/cpsl/drone_vla/Molmo_testing/README.md)
- A RefCOCO harness already exists (`refcoco_data.py`, `bench_offline.py`, `eval_backends.py`) with GT masks, left/right pairs and simulated ego-motion clips. The 100-sample baseline is Molmo2-ER 94%, people 90%. — [local Molmo README](file:///home/cpsl/drone_vla/Molmo_testing/README.md); [local REPORT.md](file:///home/cpsl/drone_vla/Molmo_testing/results/REPORT.md)
- Track Fly's measured weaknesses (from the task brief): similar-dressed takeover 24–39%, wrong adoption during search 55–90%.
- Precedents for the methods: CloudTrack's VLM crop verification with Grounding DINO candidates ([arXiv 2409.16111](https://ar5iv.labs.arxiv.org/html/2409.16111)), ReferGPT's tracker plus MLLM matcher ([arXiv 2504.09195](https://arxiv.org/html/2504.09195v1)), and PTAV's asynchronous verifier ([arXiv 1801.10496](https://arxiv.org/pdf/1801.10496)).

### Inferences
**E1: VLM identity verifier on look-alike pairs (highest priority; answers "does rank 1 work?")**
- **Data:**
  - From existing Track Fly Gazebo runs (and any real D435i logs), extract (a) 3–5 reference crops of the target captured at selection time, and (b) candidate crops at re-acquisition and crossing events, labelled same or different from simulator ground truth. Include the hard "similar clothing" actor pairs that caused the 24–39% and 55–90% failures.
  - Optionally add real-image pairs from a public re-ID set for realism. Check its licence.
- **Prompts:**
  - (i) Multi-image: "Image 1–3 show the target. Is the person in the last image the same person? Answer yes, no or unsure."
  - (ii) Text-anchored: the operator's description plus the candidate crop.
  - (iii) Pointing: the full frame plus "Point to the person matching <description>", then check which YOLO box contains the point.
- **Baselines:** the current colour histogram, and a small re-ID embedding (e.g. OSNet) if one is available.
- **Metrics:**
  - False-adoption rate (yes on a distractor) and false-rejection rate at the operating point.
  - Abstention rate.
  - Latency p50/p90 per query type; multi-image prefill is unmeasured.
  - Simulated effect on the 55–90% adoption error when adoption requires histogram AND VLM agreement (replay the logged search episodes offline).
- **Load:** a few hundred queries at no more than 1 request/s to the resident server, outside others' busy periods. No new model in memory.

**E2: language-specified target selection (RefCOCO people + association)**
- Extend the existing harness to RefCOCO testA (people) and RefCOCO+ (appearance-only expressions, closer to "red jacket" phrasing). Use images with **≥2 people**.
- Run YOLOv8n TRT on the same images. Associate the Molmo point to the YOLO box containing it, choosing the smallest box if several contain it.
- **Metrics:**
  - Correct-person selection rate.
  - "Point outside any person box" rate.
  - Ambiguity cases where the point falls in two boxes.
  - Latency at 1 crop with and without the forced prefix.
- Expected prior: about 90% on people (local), so measure how often confirmation would be needed.
- **Optional:** if the lab owners agree to free about 5 GB at a quiet time, compare Qwen3-VL-2B or 4B via TensorRT Edge-LLM on the same samples. NVIDIA's Orin-64GB rows suggest 46–106 ms TTFT. The aim is to test whether a 2B model keeps people-grounding accuracy at 5–10× lower latency. Stop the run if the shared server's latency degrades.

**E3: contention test (needed before any in-flight use)**
- Replay a recorded D435i bag through the Track Fly perception stack (YOLOv8n TRT plus ranging) at 15 Hz. Meanwhile, send 1 Hz yes/no and point requests to the Molmo server.
- Record:
  - YOLO and ranging p50/p99/max latency, with and without VLM load.
  - Dropped frames.
  - VLM latency under detector load.
  - tegrastats GPU/EMC utilization, power and temperature at MODE_50W.
- Pass criterion (suggested): YOLO p99 stays below its frame budget (66 ms at 15 Hz), with no change in tracker output.
- This is light: it uses only the existing server plus the existing TRT engine.

**After E1–E3:** implement rank-1 (the re-acquisition gate) in shadow mode, then rank-3 (the crossing audit). Report the false-adoption and takeover rates on the same Gazebo scenarios used for the 24–39% and 55–90% baselines.

### Gaps
- Multi-image same-person latency and accuracy for Molmo2-ER is unmeasured; E1 measures it.
- Whether the resident server's memory share (0.25) leaves room for the Track Fly stack plus a second VLM engine is not known. Check with tegrastats before E2-optional.
- The licence of any public re-ID dataset used for E1 must be checked; many are research-only.

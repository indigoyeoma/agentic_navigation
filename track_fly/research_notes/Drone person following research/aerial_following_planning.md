# Aerial target-following: planning, control, safety and validation for a LiDAR-equipped multirotor that follows a person (2024–2026 SOTA plus key 2018–2023 foundations)

Scope note for the report writer: research done 8 Nov 2026. "Foundation" = 2018–2023 work. Numbers are as reported by the authors (mostly simulation, their own setups); they are not directly comparable across papers. Licences were read from the GitHub API / repo LICENSE files on 8 Nov 2026. Anything marked "Inference" is my reasoning applied to the Track Fly context (Aurelia X6, ArduCopter 4.5.4, MID-360, SUPER patched for following, returns-only ROG-style map); it is not from a source.

## 1. Academic aerial tracking planners (2021–2026): what they do, what they report, licences

### Takeaway
The state of the art for single-drone following in clutter is a two-stage "visibility-aware front-end path search over predicted target positions + spatio-temporal trajectory optimisation with an occlusion/FOV cost" (Elastic-Tracker lineage → Eva-Tracker ICRA 2026), replanning in ~3–11 ms; the best reported occlusion rate is ~4% and failure rate ~7% in a cluttered sim, versus ~9%/12% for Elastic-Tracker. Learned end-to-end trackers (YOPOv2-Tracker) are faster and reach 6 m/s but have no occlusion reasoning or prediction. HKU MARS's own follow-up to SUPER for tracking is Swarm-Tracker (LiDAR-only, MID-360/Avia, GPL-3.0), which keeps ~99.7% full visibility at 2.5 m/s in a forest sim.

### Cited Findings
**Elastic-Tracker (ZJU FAST Lab; foundation, ICRA 2022; GPL-3.0)**
- Ji, Pan, Xu, Gao, "Elastic Tracker: A Spatio-temporal Trajectory Planner for Flexible Aerial Tracking", arXiv 2109.07111 (v1 Sep 2021, v2 Mar 2022); cited as ICRA 2022 by later work — [arXiv/ar5iv](https://ar5iv.labs.arxiv.org/html/2109.07111); [Eva-Tracker ref list](https://arxiv.org/html/2602.12549)
- Method: occlusion-aware path finding gives a topology, a flight corridor is built around that guiding path, then a spatio-temporal trajectory is optimised; visibility is a sector-shaped region around each predicted target position with an analytical occlusion cost, avoiding an ESDF — [ar5iv](https://ar5iv.labs.arxiv.org/html/2109.07111)
- Target prediction: "intention-free" — generate motion primitives and pick the safe, minimum-acceleration one; detection via OpenPose + EKF with constant-velocity model — [ar5iv](https://ar5iv.labs.arxiv.org/html/2109.07111)
- Compute (i7-6700, sim): 3.18 ms total at 1 m/s target vs 9.94 ms for Fast-Tracker (Han et al.) and 12.56 ms (Wang); 5.2 ms at 2 m/s vs 15.56 ms (Fast-Tracker). Sim limits: target max 2 m/s, chaser max 3 m/s, 6 m/s². Failure/occlusion only given in figures (no numbers in text) — [ar5iv](https://ar5iv.labs.arxiv.org/html/2109.07111)
- Hardware: Jetson Xavier NX (detection) + DJI Manifold2 (rest), RealSense D435. Limitations stated: target's own points removed manually from the map, yaw planned separately, no intention estimation, escaping targets not handled, no target-lost handling — [ar5iv](https://ar5iv.labs.arxiv.org/html/2109.07111)
- Repo ZJU-FAST-Lab/Elastic-Tracker: GPL-3.0, last push Jun 2023 — [GitHub](https://github.com/ZJU-FAST-Lab/Elastic-Tracker)
- Later critique: Elastic-Tracker models visibility with 2D sectors, so it overlooks occlusion by 3D obstacles — [Eva-Tracker](https://arxiv.org/html/2602.12549); YOPOv2-Tracker reports Elastic-Tracker failures are mainly planning failures caused by noise-sensitive corridors — [YOPOv2-Tracker](https://arxiv.org/html/2505.06923v1)

**Fast-Tracker / Fast-Tracker 2.0 (ZJU FAST Lab; foundation, 2021)**
- Repo ZJU-FAST-Lab/Fast-Tracker: GPL-3.0, last push Jun 2021 — [GitHub](https://github.com/ZJU-FAST-Lab/Fast-Tracker). Benchmark vs Elastic-Tracker: 3x slower replanning (above).

**Eva-Tracker (Dalian Univ. of Technology; ICRA 2026; AGPL-3.0) — current best published single-drone numbers found**
- Lin, Liu, Wang, Lu, arXiv 2602.12549 (13 Feb 2026); repo tagged "[ICRA2026]" — [arXiv](https://arxiv.org/html/2602.12549); [GitHub Yue-0/Eva-Tracker](https://github.com/Yue-0/Eva-Tracker) (AGPL-3.0)
- Pipeline: (1) target prediction by closed-form Bézier fit to recent observations (τ = 0.5 s, m = 2 → ~1 s horizon); (2) visibility-aware initial path: sample observation points at preferred distance 2.5 m, adjust to avoid occlusion; keeps generating waypoints from predicted positions after the target is lost, for reacquisition; (3) a precomputed, never-updated "FoV-ESDF" (distance to the FOV boundary) + occlusion/distance/angle costs on a MINCO trajectory solved with L-BFGS — [arXiv](https://arxiv.org/html/2602.12549)
- Sim benchmark (200 s target trajectory, 100 random obstacles; all trackers given a 69.4°×42.5° FOV): occlusion rate / failure rate = Eva-Tracker 4.36% / 6.75%; Elastic-Tracker 8.71% / 12.27%; Vis-Planner 17.32% / 28.50%; SF-Tracker 27.50% / 40.58%. Tracking distance 2.50±0.24 m (Eva) vs 2.52±0.41 (Elastic) — [arXiv](https://arxiv.org/html/2602.12549)
- Replanning time (i7-1165G7 NUC): Eva 10.75 ms, Elastic 7.12 ms, Vis-Planner 36.69 ms, SF-Tracker 37.52 ms; real flights fully onboard a Jetson Orin NX — [arXiv](https://arxiv.org/html/2602.12549)
- Stated limitations: reacquisition works only for short-term losses; recovery fails when the target deviates from the prediction during prolonged occlusion; fixed-FOV assumption — [arXiv](https://arxiv.org/html/2602.12549)
- Related 2022–2025 trackers cited by Eva-Tracker (not individually verified): Auto Filmer (RA-L 2023), Intention-aware planner (IROS 2024), BPMP-Tracker (RA-L 2024, Bernstein-polynomial motion primitives), REACTER (RA-L 2025, perception-informed adaptive tracker), SF-Tracker (IROS 2024, safety-first omnidirectional tracking), Adaptive tracking & perching (T-RO 2024), ROAR (RA-L 2025, robust tracking with a Markov-chain reacquisition mechanism), occlusion-aware neural policy via differentiable optimisation (RA-L 2024), Follow Anything (RA-L 2024, open-set detect/track/follow) — [Eva-Tracker references](https://arxiv.org/html/2602.12549)

**YOPOv2-Tracker (Tianjin Univ.; arXiv May 2025; MIT licence)**
- End-to-end: RGB-D + vel/acc in, attitude + thrust out; ResNet-18-like FCN on 160×96 input with a 5×3 grid of motion-primitive anchors; trained by back-propagating trajectory-cost gradients from a privileged map (no expert demos) — [arXiv](https://arxiv.org/html/2505.06923v1)
- No explicit occlusion module and no target trajectory prediction (CV EKF only for filtering); occlusion is the main failure mode — [arXiv](https://arxiv.org/html/2505.06923v1)
- Numbers: ~3 ms sim latency vs 66.7 ms for Vis. Tracker; 8.2 ms perception-to-action on Orin NX; real flights 6 m/s in dense forest (vs 2.5 m/s reported for Vis. Tracker) and 5.6 m/s among buildings; 7 m/s in sim with lateral error within ±0.5 m and longitudinal ±0.75 m; 155 mm, 850 g quad, D455, PX4 + VINS-Fusion — [arXiv](https://arxiv.org/html/2505.06923v1)
- Repo TJU-Aerial-Robotics/YOPO-Tracker: LICENSE = MIT (GitHub API shows NOASSERTION, LICENSE file text is MIT), active Oct 2026 — [GitHub](https://github.com/TJU-Aerial-Robotics/YOPO-Tracker)

**HKU MARS follow-ups relevant to SUPER-based tracking**
- Swarm-Tracker: "Visibility-Aware Cooperative Tracking with Decentralized LiDAR-Based Aerial Swarms", Yin, Ren (SUPER first author), …, Fu Zhang; arXiv 2512.01280 (v1 Dec 2025, v2 Jul 2026) — [arXiv](https://arxiv.org/html/2512.01280v2)
  - LiDAR-only target detection: Euclidean clustering, centroid as measurement, high-reflectivity markers on the target to filter its points; constant-velocity error-state KF; prediction by CV extrapolation, replaced by a primitive-based collision-free alternative if the CV prediction hits an obstacle — [arXiv](https://arxiv.org/html/2512.01280v2)
  - Spherical Signed Distance Field (SSDF) occlusion metric updated onboard; FOV-alignment cost for heterogeneous LiDARs (Mid360 up/down, Avia); kinodynamic front-end + SE(3) back-end; replanning < 16 ms (i9-12900K sim) — [arXiv](https://arxiv.org/html/2512.01280v2)
  - Forest, 2.5 m/s target: full-visibility ratio 99.686% (proposed) vs 80.298% (Yin et al.), 62.3% (Zhou et al.), 61.8% (Ho et al.); Walls: 99.331% vs 80.223% — [arXiv](https://arxiv.org/html/2512.01280v2)
  - No dedicated lost-target recovery; notes a unimodal KF may struggle in prolonged occlusion — [arXiv](https://arxiv.org/html/2512.01280v2)
  - Repo hku-mars/Swarm-Tracker: GPL-3.0 — [GitHub](https://github.com/hku-mars/Swarm-Tracker)
- SUPER README mentions SUPER was used for "object tracking under both day and night conditions" in a demo, but no tracking mode/interface is documented — [GitHub hku-mars/SUPER](https://github.com/hku-mars/SUPER)
- hku-mars/IPC, "Integrated Planning and Control for Quadrotor Navigation in Presence of Sudden Crossing Objects and Disturbances" (no licence declared) — [GitHub](https://github.com/hku-mars/IPC)

**Intention-aware / prediction-centric planners**
- Ren et al., "Intention-Aware Planner for Robust and Safe Aerial Tracking", IROS 2024 (arXiv 2309.08854): argues CV / constant-rotation assumptions fail on sudden turns or deceleration; uses a potential-assessment + observation function to estimate turning intention over a reachable region, intention-driven hybrid A* for future positions, then intention-aware spatio-temporal optimisation. Numbers not retrieved — [arXiv](https://arxiv.org/abs/2309.08854)
- QP Chaser (2023): notes that CV prediction of the target makes target and obstacles overlap, giving wrong visibility cost; proposes reachable-area prediction — [arXiv](https://arxiv.org/html/2302.14273)
- "Visibility-aware Trajectory Optimization with Application to Aerial Tracking" (arXiv 2103.06742, 2021): visibility metric combining distance, viewing angle and occlusion — [arXiv](https://arxiv.org/html/2103.06742v1)

**Perception-aware MPC and cinematography (foundations)**
- PAMPC (Falanga, Foehn, Lu, Scaramuzza, IROS 2018): perception objectives (keep point of interest visible and centred, minimise its image-plane velocity) as cost terms, not constraints; runs onboard a low-power ARM computer with VIO — [arXiv 1804.04811](https://arxiv.org/abs/1804.04811v2). Code uzh-rpg/rpg_mpc: GPL-3.0 — [GitHub](https://github.com/uzh-rpg/rpg_mpc)
- Bonatti et al., "Autonomous aerial cinematography in unstructured environments with learned artistic decision-making", JFR 37(4) 2020: ~55 Hz replanning with a 10 s horizon (covariant gradient descent); people predicted with a linear KF, constant-velocity 2D model, 10 s horizon; cars/bikes with a bicycle-model EKF; VLP-16 LiDAR (±15° vertical, 100 m), 1 m voxel 250×250×100 m map; Jetson TX2; DJI M210 — [ar5iv](https://ar5iv.arxiv.org/html/1910.06988)
- CineMPC (Pueyo, Dendarieta, Montijano, Schwager), IEEE T-RO vol. 40, 2024: NMPC over drone pose plus camera intrinsics (zoom, focus, depth of field) — [arXiv 2401.05272](https://arxiv.org/html/2401.05272v1); [Zaguán](https://zaguan.unizar.es/record/132201). Code ppueyor/CineMPC_ros, no licence declared — [GitHub](https://github.com/ppueyor/CineMPC_ros)

**RL-based active tracking**
- GC-VAT (NeurIPS 2025, arXiv 2412.00744): DAT benchmark (24 city-scale scenes), goal-centred rewards + curriculum; ~72% tracking success in sim; real-world evaluation limited to images — [arXiv](https://arxiv.org/abs/2412.00744v2); [NeurIPS](https://neurips.cc/virtual/2025/poster/118512)
- D-VAT (2024): end-to-end deep RL for MAV visual active tracking, sim → quadrotor with mixed reality — [Univ. Perugia](https://research.unipg.it/handle/11391/1573855)
- OA-VAT (arXiv 2604.21453, Apr 2026): instance-level discrimination + diffusion-based occlusion-aware trajectory planner; demonstrated on a DJI Tello at 35 FPS ignoring a similarly dressed distractor; success-rate numbers not retrieved — [arXiv](https://arxiv.org/html/2604.21453v1)
- StableTracker (2025, differentiable simulation): tracking error spikes at target turns where the trajectory deviates from the prediction — [arXiv 2509.14147](https://arxiv.org/pdf/2509.14147)

**Other**
- Occlusion-aware ground-target tracking by a Dubins (fixed-wing) UAV with visibility volumes: 98–99% visibility vs 66.5–71.1% for fixed non-visibility orbits — [arXiv 2506.03400](https://arxiv.org/html/2506.03400)
- Licences of related infrastructure: ROG-Map GPL-3.0 — [GitHub](https://github.com/hku-mars/ROG-Map); GCOPTER/MINCO MIT — [GitHub](https://github.com/ZJU-FAST-Lab/GCOPTER); Fast-Planner GPL-3.0 — [GitHub](https://github.com/HKUST-Aerial-Robotics/Fast-Planner); EGO-Planner-swarm GPL-3.0 — [GitHub](https://github.com/ZJU-FAST-Lab/ego-planner-swarm); FAST_LIO GPL-2.0 — [GitHub](https://github.com/hku-mars/FAST_LIO); hku-mars/SUPER: GitHub reports no licence and the repo root has no LICENSE file (only README, mars_uav_sim, mission_planner, rog_map, super_planner, scripts, misc) — [GitHub API/repo](https://github.com/hku-mars/SUPER)

### Inferences
- Track Fly's evasion-course numbers (98% tracking, 0.5° median bearing, stand-off within 1 m 89% of the time) are already in the range academic planners report in clutter (Eva-Tracker ~95.6% non-occluded, Swarm-Tracker ~99.7% full visibility). The weak point is not occlusion reasoning in clutter but open-space behaviour, prediction and command smoothness. Adopting the ideas (predicted viewpoints, visibility sector/occlusion cost, reacquisition from predicted positions) matters more than adopting any codebase.
- Licensing: copying Elastic-Tracker / Swarm-Tracker / ROG-Map code makes derivatives GPL-3.0; Eva-Tracker is AGPL-3.0 (stricter if served over a network); YOPO-Tracker, GCOPTER, Ruckig are MIT; FASTER is BSD-3. SUPER has no declared licence, so by default all rights are reserved. Fine for internal research, but ask HKU MARS before redistributing the patched SUPER.
- The Swarm-Tracker detection approach (LiDAR clustering + reflective markers) and its CV-plus-primitive prediction are a close analogue of what a MID-360 follower can do without the camera. That suggests a LiDAR-cluster fallback when the RGB track drops, given that the person is ~5 m away where the MID-360 still sees them densely.

### Gaps
- Could not retrieve quantitative results for Fast-Tracker 2.0, AutoTrans, CREPES, Jeon & Kim's visibility work, or the Intention-aware planner. Could not identify "Fu et al. CAP/active vision" with confidence.
- No numbers on ROAR's Markov-chain reacquisition (cited only via Eva-Tracker's reference list).
- No published benchmark compares these planners in large open fields with a LiDAR-only map, which is the regime where Track Fly fails.

## 2. Commercial state of the art (Skydio, DJI, HoverAir): re-acquisition, open-space planning, speeds

### Takeaway
Commercial followers rely on (a) dense 360° vision (Skydio, DJI) or LiDAR plus vision (Mavic 4 Pro), (b) appearance + motion prediction of the subject, and (c) short "predictive reacquisition" through brief occlusions, with GPS beacons or phone GPS as an extra cue (Skydio 2). Published following speeds are 11–16 m/s, but how they plan in open space and how long they search for a lost subject are not publicly documented. Treat all mechanism claims as marketing-level.

### Cited Findings
- Skydio 2 (2019): six 4K navigation cameras with 200° fisheye lenses; Skydio says it estimates each object's position, trajectory and appearance from geometric reasoning plus deep networks, and refines the flight plan "500 times per second" balancing smoothness, tracking, framing and obstacles — [Skydio blog](https://skydio.com/blog/inside-the-mind-of-the-skydio-2) (summarised via search; the fetched page version was product-line generic); [Skydio autonomy datasheet](https://pages.skydio.com/rs/784-TUF-591/images/skydio-autonomy-datasheet.pdf)
- Skydio 2 can track up to 10 subjects at once; top speed about 36 mph (~16 m/s); can use the phone's GPS to reacquire the user, and the Beacon accessory lets it lock onto subjects it can't see — [VentureBeat](https://venturebeat.com/2019/10/01/skydio-2-can-track-up-to-10-subjects-while-avoiding-obstacles/); [Digital Camera World](https://www.digitalcameraworld.com/news/skydio-2-drone-sets-off-to-rewrite-the-rules-for-aerial-photography)
- Skydio R1 (2018) predicted where a person would go next and combined that with a safe trajectory around obstacles — [IEEE Spectrum](https://spectrum.ieee.org/skydio-r1-drone)
- Current Skydio Autonomy page: "Shadow" predicts subject motion from speed, direction and visual appearance, reacquires a subject "briefly hidden behind obstacles", switches colour/thermal; avoids obstacles "as small as a ½-inch wire"; no rates, timeouts or limits given — [Skydio](https://skydio.com/blog/inside-the-mind-of-the-skydio-2)
- Skydio X10 release notes: Dec 2025 Dock-for-X10 early access, "Track in Place… even through brief occlusions by predicting subject movement"; Mar 2026 Cayley release adds "Shadow Track and Follow" with "predictive reacquisition"; Apr 2026 X10D release still labels Shadow as Beta — [Skydio support Dec 2025](https://support.skydio.com/hc/en-us/articles/44456354648731); [Skydio support Mar 2026](https://support.skydio.com/hc/en-us/articles/47694908030491-Skydio-X10-Cayley-v43-147-11-March-2026) (403 on direct fetch; content from search excerpts)
- Reviewer view (DC Rainmaker): Skydio's consumer products were limited to a roughly 1 m avoidance bubble in all directions. DJI Neo/Flip, which lack obstacle avoidance in ActiveTrack, track subjects better than Skydio's consumer drones did — [DC Rainmaker](https://www.dcrainmaker.com/2025/05/dji-mavic4-pro-activetrack-testing-review.html)
- DJI Mavic 4 Pro (2025): forward LiDAR plus 6 obstacle cameras and 2 ground sensors; stayed locked on a car at up to 30 mph with full obstacle avoidance (Engadget); reviewer says it "excels at identifying and reacquiring me when lost" (DroneXL) — [DC Rainmaker](https://www.dcrainmaker.com/2025/05/dji-mavic4-pro-activetrack-testing-review.html); [Engadget](https://www.engadget.com/cameras/dji-mavic-4-pro-review-a-new-standard-for-consumer-drones-120006235.html); [DroneXL](https://dronexl.co/2025/06/02/dji-mavic-4-pro-activetrack-flight)
- DJI ActiveTrack 6.0: a dealer FAQ says it loses the subject less often when occluded in multi-person scenes and swaps people by mistake less often; no mechanism given — [Sekido (JP dealer)](https://sekido-rc.com/blog/technical/faq_231207_032/)
- DJI Neo 2: max tracking speed 12 m/s per retailer spec tables (DJI's own page not retrieved) — [Calumet](https://www.calumet.de/magazin/dji-neo-2-dein-fliegender-kameramann); [DroneXL Neo 2 test at 48 km/h](https://dronexl.co/2026/01/08/dji-neo-2-gauntlet-test-tight-trails-48-kmh)
- DJI Mini 3 Pro manual (per a forum user) gives no tracking-speed figure, only that max tracking speed is the same in Cine/Normal/Sport — [MavicPilots](https://mavicpilots.com/threads/mini-3-pro-active-track-mode.127043/post-1437840)
- DJI Air 3S anecdote: caught in thin autumn branches less than a minute into an ActiveTrack flight — [DroneXL](https://dronexl.co/2024/10/22/dji-air-3s-activetrack-flight-small-crash/)
- HoverAir X1 Pro/ProMax: auto-follow up to 42 km/h (26 mph, ~11.7 m/s), short bursts to 60 km/h; official site lists only rear-side active collision detection — [HoverAir cycling page](https://hoverair.com/pages/cycling); [Adorama listing](https://www.adorama.com/hoverair-x1-promax-8k-self-flying-action-camera-drone/p/hasp06h006)

### Inferences
- Commercial products pair a prediction-based short-horizon "coast through occlusion" with an external cue (phone GPS, beacon, RC Track) for long losses. For Track Fly, the analogue is a cheap position cue from the person (phone GPS / UWB tag) as an optional reacquisition aid, plus coasting on the predicted track before a search.
- No vendor documents stopping when the map is unknown in open fields. Vision-based 360° depth sees the ground and nearby clutter everywhere, so the "no observed-free space" failure is probably specific to returns-only LiDAR maps (see Q3).
- Consumer followers at 11–16 m/s fly much faster than Track Fly's 1.2 m/s cap, but they are 250 g – 1 kg aircraft. The Aurelia X6 (6.7 kg with batteries) has a much higher impact energy, so a conservative cap is justified.

### Gaps
- No primary technical description (paper/patent text) of Skydio's or DJI's lost-subject search: how long they coast, whether they climb, orbit or hover. Skydio patents exist (e.g., US 11,295,458 — [uspto.report](https://uspto.report/patent/grant/11,295,458)) but their text was not reviewed.
- No official DJI ActiveTrack 360°/6.0 tracking-speed specs were retrieved (Neo 2's 12 m/s comes from retailers).
- Insta360/Antigravity: no following-related technical information found.

## 3. Open-space planning with LiDAR: unknown-space policy, free rays, MID-360 geometry, corridors

### Takeaway
SUPER itself is not conservative about unknown space. Each cycle it plans an exploratory trajectory through known-free plus unknown space (for progress) and a backup trajectory inside known-free space (for safety); FASTER (MIT) did the same earlier. A follower that only accepts goals and paths in observed-free space throws away the mechanism that stops SUPER from stalling in open space. A second, independent cause is MID-360 geometry: in an open field at 1.5–3 m altitude, only rays between −7° and a few degrees below horizontal return anything, so the observed-free region at 5 m range lies below the drone's altitude, and space at flight altitude 5 m away stays unknown.

### Cited Findings
- SUPER (Ren, …, Fu Zhang, Science Robotics 10(98), 29 Jan 2025, DOI 10.1126/scirobotics.ado6187): each replanning cycle yields two trajectories, one through known-free space for safety and one through known-free plus unknown space to maximise speed; both come straight from LiDAR point clouds via an "on-point-cloud known-free area extraction theorem"; failure rate 35.9× lower than baselines while flying faster with half the planning time; >20 m/s in unknown environments; 280 mm wheelbase, thrust-to-weight > 5 — [HKUST research portal](https://researchportal.hkust.edu.hk/en/publications/safety-assured-high-speed-navigation-for-mavs/); [HKU MechE](https://mech.hku.hk/post/safety-assured-high-speed-navigation-for-mavs)
- If a replan fails, SUPER keeps executing the last committed trajectory, and it switches to the backup when LiDAR detects an obstacle on the fast path (secondary press summaries) — [QuData](https://qudata.com/en/news/genius-super-drones-two-trajectory-strategy/); [SingularityHub](https://singularityhub.com/2025/01/31/this-autonomous-drone-can-track-humans-through-dense-forests-at-high-speed/)
- SUPER repo: ROS1 Noetic is tier-1, ROS2 (Foxy) experimental; bundles rog_map, super_planner, mars_uav_sim (perfect_drone_sim) and mission_planner — [GitHub](https://github.com/hku-mars/SUPER)
- FASTER (Tordesillas, Lopez, How; IROS 2019 → T-RO 2022; BSD-3): the local planner optimises through free-known and unknown space while always keeping a safe back-up trajectory in free-known space; MIQP interval allocation; flights up to 7.8 m/s in unknown cluttered environments — [arXiv 2001.04420](https://alphaxiv.org/abs/2001.04420); [GitHub mit-acl/faster](https://github.com/mit-acl/faster)
- ROG-Map raycasting (as configured in the public repo):
  - With raycasting disabled, only occupied cells are kept and everything else is unknown. `ray_range` is [min, max]: the code default is [0.3, 10] m and the MARSIM example uses [0, 5] m. — [ROG-Map example config](https://github.com/hku-mars/ROG-Map/blob/main/examples/rog_map_example/config/marsim_example.yaml); [config.hpp](https://github.com/hku-mars/ROG-Map/blob/main/rog_map/include/rog_map/rog_map_core/config.hpp)
  - Points farther than `ray_range` max are pulled back to that range and inserted as free-only rays (`update_hit=false`). The sphere of radius `ray_range` min around the robot is forced free. — [prob_map.cpp](https://github.com/hku-mars/ROG-Map/blob/main/rog_map/src/rog_map/prob_map.cpp)
  - `unk_thresh` sets how many fine unknown cells make a coarse inflation cell unknown: 1.0 is "more aggressive" and 0.0 "more conservative". There are also `unk_inflation_en` and virtual ceiling/ground heights; points outside the virtual ceiling or ground count as occupied. — [ROG-Map example config](https://github.com/hku-mars/ROG-Map/blob/main/examples/rog_map_example/config/marsim_example.yaml)
  - ROG-Map is built around zero-copy map sliding, incremental map expansion and a counter-based multi-resolution map, with incremental frontier generation — [ROG-Map README](https://github.com/hku-mars/ROG-Map)
- Livox MID-360: 360° horizontal × −7° to +52° vertical FOV; 0.1 m close-proximity blind zone; 40 m range @10% reflectivity and 70 m @80%; 200,000 points/s (first return) — [Livox specs](https://www.livoxtech.com/mid-360/specs)
- MID-360 rosette (non-repetitive) scanning can leave small or distant targets with only 1–2 points at practical ranges (UAV-detection context) — [arXiv 2603.11586](https://arxiv.org/html/2603.11586v1)
- How no-return beams are usually handled: implementations either skip zero/no-return beams (they stay unknown), or treat beams returning beyond max range as free out to max range without marking a hit; free-ray length is typically capped at the range where the sensor reliably detects objects (e.g., r_max = 50 m for a Velodyne grid method) — [sweep PR #251](https://github.com/worldofhacks/sweep/pull/251); [dual top-view grid, arXiv 2204.07887](https://arxiv.org/pdf/2204.07887)
- Conservative free-space estimation is an active topic (e.g., FreeDOM 2025 for dynamic-object removal) — [arXiv 2504.11073](https://arxiv.org/pdf/2504.11073)
- Bonatti's cinematography system ran in unstructured outdoor terrain using a VLP-16 (±15°) occupancy map at 1 m voxels — [ar5iv](https://ar5iv.arxiv.org/html/1910.06988)

### Inferences
- Geometry of the open-field problem (computed from the Livox spec, flat ground assumed, LiDAR level and upright):
  - The −7° lower edge first hits the ground at a horizontal distance of h / tan 7° ≈ 8.1·h: about 12 m at h = 1.5 m, 16 m at h = 2 m, 24 m at h = 3 m and 41 m at h = 5 m. The last is at the 40 m @10% spec, so dark grass may return nothing at all.
  - At h = 2 m, ground returns exist only for elevation angles between −7° and about −3° (the ground 40 m away). That is about 4° of the 59° FOV. Every beam above that returns nothing in an open field.
  - With ROG-Map's ray truncation, those rays carve free space only within `ray_range` max. A −7° ray descends 0.61 m over 5 m and 1.23 m over 10 m. So at 5 m horizontal range the observed-free band sits roughly 0.25–0.6 m below flight altitude, and a viewpoint 5 m away at the same altitude is never observed-free.
  - This matches the holds of 17–41% on the spiral course. Rays to the person (and to their own ground shadow) carve a narrow free cone toward them, which may be why tracking works only partially.
  - If the MID-360 is tilted or mounted upside down, these numbers change. Check the actual extrinsics.
- Remedies, ordered by effort:
  - (a) Restore SUPER-native behaviour: allow exploratory trajectories and follow goals in unknown space, and require only the backup trajectory to stay in known-free. This needs no map change and is the method's published safety argument.
  - (b) Set flight altitude and `ray_range` together. Lower h, longer ray_range (≥ 10–15 m) and a virtual ground plane (ROG-Map `virtual_ground_height`) mean more ground hits carve free space at altitude.
  - (c) Add synthetic "max-range free rays":
    - Accumulate MID-360 scan coverage over ~0.1–0.5 s in angular bins (e.g., 1–2°).
    - For bins the scan pattern covered but that produced no return, insert free-only rays to R_free.
    - Set R_free well below the 40 m @10% spec (e.g., 8–15 m) to stay robust to dark clothing, thin poles and wires, and keep the existing inflation.
    - Gate it by elevation (e.g., only bins above −3°) so ground holes and drop-offs are not declared free.
  - (d) Use a ground-plane prior or a height band. A "terrain-following free slab" between ground +0.5 m and a ceiling is a common trick, but it is less principled than (a) or (c).
- Danger of (c): free-ray assumptions fail for low-reflectivity or specular objects, glass, and thin wires. Keep R_free short, keep the backup trajectory in really-observed free space, and evaluate the pillar-clearance metric (Q7).
- The 0.14 m pillar pass may come from inflation radius versus actual vehicle radius, or from the person cluster being cut out of the map. It needs a separate check: min clearance measured from the airframe hull, not the centre.

### Gaps
- Could not confirm whether the Livox ROS driver / SDK2 marks no-return beams (e.g., zero-coordinate points) or drops them; this decides whether (c) can use actual "no return" flags or must infer from coverage.
- SUPER paper details (CIRI corridor sizes, how the exploratory trajectory's unknown-space portion is bounded, backup trajectory length) were not retrieved from the full paper; only abstract-level and press material.
- No paper found that quantifies "open-field stall rate" for returns-only LiDAR maps.

## 4. Target motion prediction for following and how much it helps

### Takeaway
Most fielded trackers still use a constant-velocity (CV) Kalman/EKF; the improvements come from (a) checking CV predictions against obstacles and swapping in collision-free motion primitives (Elastic-Tracker, Swarm-Tracker), (b) smooth curve fits over ~1 s (Eva-Tracker), or (c) intention/reachable-set models (Intention-aware planner, QP Chaser). No source isolates the gain from a better predictor with a clean ablation; reported errors and losses concentrate at target turns and long occlusions.

### Cited Findings
- Elastic-Tracker: motion primitives, choose the safe, minimum-acceleration one; CV EKF for detection — [ar5iv](https://ar5iv.labs.arxiv.org/html/2109.07111)
- Swarm-Tracker: CV linear extrapolation; if it intersects an obstacle, a primitive-based collision-free low-effort alternative — [arXiv](https://arxiv.org/html/2512.01280v2)
- Eva-Tracker: closed-form Bézier fit, τ = 0.5 s, m = 2 (≈1 s horizon); reacquisition uses these predictions; fails on prolonged occlusion when the target deviates — [arXiv](https://arxiv.org/html/2602.12549)
- YOPOv2-Tracker: CV EKF with large process noise, filtering only (no prediction) — [arXiv](https://arxiv.org/html/2505.06923v1)
- Bonatti 2020: people predicted with a CV linear KF over 10 s; vehicles with bicycle-model EKF — [ar5iv](https://ar5iv.arxiv.org/html/1910.06988)
- Intention-aware planner (IROS 2024): CV/constant-rotation models fail on sudden turns or decelerations; intention-driven hybrid A* predicts future positions — [arXiv](https://arxiv.org/abs/2309.08854)
- QP Chaser: CV prediction leads to target–obstacle overlap and wrong visibility evaluation; reachable-area prediction proposed — [arXiv](https://arxiv.org/html/2302.14273)
- StableTracker 2025: errors spike at turning points where the target deviates from prediction — [arXiv](https://arxiv.org/pdf/2509.14147)
- UAV estimation work notes CV filters degrade when the target accelerates — [arXiv 1906.02573](https://arxiv.org/pdf/1906.02573)
- Skydio markets predictive reacquisition from "speed, direction and visual appearance" — [Skydio](https://skydio.com/blog/inside-the-mind-of-the-skydio-2)

### Inferences
- For a walking person (≤ 1.5–2 m/s) at 5 m stand-off, a CV or constant-turn-rate (CTRV) model with a ~1–2 s horizon, obstacle-checked (primitive fallback), is the practical sweet spot:
  - IMM (CV + CTRV + stationary) adds robustness to stops and turns at low cost.
  - Trajectron++/social models mainly help in crowds and are probably not worth the Jetson budget for a single subject.
- Prediction should feed three places: (1) viewpoint selection (aim at the target's predicted position t+τ, not its current one, which removes "arrive then stop"); (2) yaw lead (already present; scale with predicted angular rate); (3) search seeding after loss (Q5).
- A cheap visibility gain is to evaluate line of sight to the predicted positions over the horizon, not just the current one, which is the core of the Elastic/Eva sector-visibility idea.

### Gaps
- No paper found with a head-to-head ablation (CV vs IMM vs learned) measuring visibility or reacquisition for aerial following; benefit must be measured in our own sim (Q7, experiment E2).

## 5. Lost-target search and re-acquisition

### Takeaway
Published trackers handle short losses by continuing to plan viewpoints around predicted positions (Eva-Tracker) or by "predictive reacquisition" through brief occlusions (Skydio). Long-loss search is mostly unaddressed in academic tracking planners, and I found no standardised reacquisition success-rate numbers. External cues (phone GPS/beacon) are the commercial fallback.

### Cited Findings
- Eva-Tracker keeps generating observation waypoints (2.5 m from predicted target) after loss; qualitative indoor demo: target hidden by a closing door is reacquired and tracking resumes; no reacquisition rates/times; works only for short-term losses — [arXiv](https://arxiv.org/html/2602.12549)
- ROAR (RA-L 2025) uses a Markov-chain reacquisition mechanism (cited by Eva-Tracker; details not retrieved) — [Eva-Tracker refs](https://arxiv.org/html/2602.12549)
- Swarm-Tracker has no dedicated recovery; relies on visibility-aware planning + teammates — [arXiv](https://arxiv.org/html/2512.01280v2)
- A 2025 Scientific Reports paper uses Kalman-filter predictions to define reacquisition search regions, reporting a 2.3 s average recovery time (setting unclear from snippet) — [Sci. Reports](https://www.nature.com/articles/s41598-025-13698-6.pdf)
- Detection-level recovery: a 2025 Drones (MDPI) paper reports correct re-acquisition within 5 frames in one occlusion example (anecdotal) — [MDPI Drones 9(7):467](https://www.mdpi.com/2504-446X/9/7/467)
- Track-HCL (IEEE TASE 2025): deep RL with hybrid curriculum learning for UAV reacquisition of a ground vehicle (details not retrieved) — via search summary only.
- Skydio 2 uses phone GPS to reacquire and the Beacon to lock onto subjects it can't see; X10 Shadow "predictive reacquisition" for brief occlusions — [Digital Camera World](https://www.digitalcameraworld.com/news/skydio-2-drone-sets-off-to-rewrite-the-rules-for-aerial-photography); [Skydio support](https://support.skydio.com/hc/en-us/articles/47694908030491-Skydio-X10-Cayley-v43-147-11-March-2026)
- Visibility-volume orbits keep ~98–99% visibility vs 66–71% for fixed orbits (fixed-wing, ground target) — suggests orbit placement chosen for visibility outperforms fixed patterns — [arXiv 2506.03400](https://arxiv.org/html/2506.03400)

### Inferences
- Recommended staged policy:
  - Stage 0, 0–2 s: coast on the predicted track (keep moving toward the predicted viewpoint; never drop to zero velocity).
  - Stage 1, 2–8 s: probabilistic search. Propagate a particle or reachable-set cloud from the last state at walking speed and pick viewpoints that maximise the probability mass under the camera FOV with line of sight in the map. Frontier-like: prefer viewpoints that also reveal unknown space behind occluders near the last-seen point.
  - Stage 2, after ~8 s: climb by 1–3 m (wider view and over low occluders; MID-360's +52° upper FOV doesn't help, the camera does) and yaw-scan. Optionally use the LiDAR cluster of human-sized objects as candidates for ReID.
  - Stage 3, timeout (the current 20 s): hold or return-to-launch rather than hover where the person last was.
- The observed "person walked to within 0.3–0.5 m of the hovering drone after loss" is a search-stage safety bug as much as a tracking one. The MID-360 sees everyone within 0.1–40 m in 360°, so even without identity, a "human-sized dynamic cluster approaching" trigger can drive retreat (see Q6).

### Gaps
- No standardised reacquisition success rates found in 2024–2026 aerial-tracking literature; no source quantifies benefit of climbing for reacquisition. These must be measured in our sim.

## 6. Smooth, jerk-limited command generation, ArduPilot guided-mode interface, and safety near people

### Takeaway
ArduCopter 4.5 already jerk-shapes velocity setpoints in Guided mode (PSC_JERK_XY default 5 m/s³; WPNAV_ACCEL default 2.5 m/s²), stops after GUID_TIMEOUT (default 3 s) without new velocity/accel commands, and applies AC_Avoid proximity/fence limiting only to velocity(-accel) commands. The companion side should therefore stream a smooth, continuous, jerk-limited reference (pos+vel+acc or vel+acc) at 10–50 Hz, never single-cycle zeros, with a shorter GUID_TIMEOUT. There is no standard for "retreat from approaching person"; proxemics studies suggest ~1–2 m comfort distances, so a 2 m keep-out with active retreat is reasonable.

### Cited Findings
**ArduPilot interface (Copter, official wiki + 4.5 source)**
- SET_POSITION_TARGET_LOCAL_NED / _GLOBAL_INT accepted in Guided:
  - type_mask bits select pos / vel / accel / yaw / yaw-rate. All three axes of a provided quantity must be given, and yaw or yaw-rate alone is not supported.
  - Example masks: Use Pos+Vel+Accel = 0x0C00 (3072); Use Acceleration = 0x0C3F (3135); velocity-only examples use 3527 or 1479 (with yaw-rate 0).
  - Body-frame (MAV_FRAME_BODY_OFFSET_NED = 9) and local NED frames are shown.
  - — [ArduPilot wiki: Copter commands in Guided mode](https://ardupilot.org/dev/docs/copter-commands-in-guided-mode.html) (source: [ardupilot_wiki repo](https://github.com/ArduPilot/ardupilot_wiki/blob/master/dev/source/docs/copter-commands-in-guided-mode.rst))
- "If sending velocity or acceleration commands, they should be re-sent every second (the vehicle will stop after 3 seconds if no command is received)" — [ArduPilot wiki](https://ardupilot.org/dev/docs/copter-commands-in-guided-mode.html)
- GUID_TIMEOUT: "Guided mode timeout after which vehicle will stop or return to level if no updates are received", applies to velocity/accel/angle/rate control; units s, range 0.1–5, default 3.0 — [ArduCopter 4.5 Parameters.cpp](https://github.com/ArduPilot/ardupilot/blob/Copter-4.5/ArduCopter/Parameters.cpp). On timeout, vel and accel targets are zeroed and yaw switches to HOLD — [mode_guided.cpp (Copter-4.5)](https://github.com/ArduPilot/ardupilot/blob/Copter-4.5/ArduCopter/mode_guided.cpp)
- Older forum reports that the timeout did not trigger (5 s gaps) and a GitHub issue flagging fly-away risk from velocity/accel commands without timeout that ignore the fence — [ArduPilot Discourse](https://discuss.ardupilot.org/t/set-position-target-local-ned-does-not-time-out-when-sending-velocity/64187); [ArduPilot issue #27028](https://www.github.com/ArduPilot/ardupilot/issues/27028)
- Guided velocity commands (set_velocity → set_velaccel → velaccel_control_run) feed the position controller via `input_vel_accel_xy/z` (kinematic shaping), and in that path `copter.avoid.adjust_velocity(...)` limits velocity for obstacle/fence avoidance (AC_Avoid). The accel-only and pos-vel-accel run functions do not call it in 4.5 — [mode_guided.cpp (Copter-4.5)](https://github.com/ArduPilot/ardupilot/blob/Copter-4.5/ArduCopter/mode_guided.cpp)
- Guided rejects position destinations outside an enabled fence (`check_destination_within_fence`) — [mode_guided.cpp](https://github.com/ArduPilot/ardupilot/blob/Copter-4.5/ArduCopter/mode_guided.cpp)
- The guided position controller is initialised with WPNAV default speed and WPNAV acceleration; WPNAV_ACCEL default 250 cm/s² — [mode_guided.cpp](https://github.com/ArduPilot/ardupilot/blob/Copter-4.5/ArduCopter/mode_guided.cpp); [AC_WPNav.h](https://github.com/ArduPilot/ardupilot/blob/Copter-4.5/libraries/AC_WPNav/AC_WPNav.h)
- PSC_JERK_XY: "Jerk limit for the horizontal kinematic input shaping", default 5 m/s³, range 1–20; PSC_JERK_Z default 5, range 5–50 — [AC_PosControl.cpp/.h (Copter-4.5)](https://github.com/ArduPilot/ardupilot/blob/Copter-4.5/libraries/AC_AttitudeControl/AC_PosControl.cpp)
- GUID_OPTIONS bits include WPNavUsedForPosControl, DoNotStabilizePositionXY/VelocityXY, AllowWeatherVaning, IgnorePilotYaw — [mode_guided.cpp](https://github.com/ArduPilot/ardupilot/blob/Copter-4.5/ArduCopter/mode_guided.cpp)

**Jerk-limited trajectory generation**
- Ruckig (Berscheid & Kröger, RSS 2021): time-optimal, jerk-limited online trajectory generation from any state to an arbitrary target state (pos, vel, acc) for multi-DoF systems; MIT licence; actively maintained (push Sep 2026) — [arXiv 2105.04830](https://arxiv.org/abs/2105.04830v2); [GitHub pantor/ruckig](https://github.com/pantor/ruckig)
- MINCO/GCOPTER (MIT) is the trajectory class used by Elastic/Eva-Tracker and the FAST-Lab ecosystem — [GitHub](https://github.com/ZJU-FAST-Lab/GCOPTER)
- PAMPC/rpg_mpc (GPL-3.0) is the reference perception-aware MPC — [GitHub](https://github.com/uzh-rpg/rpg_mpc)

**Proximity to people**
- Proxemics evidence is mixed. Duncan & Murphy (2013, N=16) found no conclusive comfort difference between above-head and below-head approaches. Yeh et al. (2017) found that a social drone shape with a greeting voice, pet ownership and being male reduced acceptable distance, and that flying at 1.8 m rather than 1.2 m and approaching from an offset direction also reduced it. Wojciechowska et al. (HRI 2019, N=24) studied approach speed, direction and trajectory, and their review cites a 2 m preferred-distance design. — [Duncan & Murphy](https://digitalcommons.unl.edu/cseconfwork/240/); [Yeh et al. via Chalmers record](https://research.chalmers.se/en/publication/254169); [Wojciechowska et al. HRI'19](https://apps4cloud.bgu.ac.il/cauchard/papers/wojciechowska_HRI19.pdf)
- Skydio consumer drones reportedly kept ~1 m avoidance bubble (reviewer statement) — [DC Rainmaker](https://www.dcrainmaker.com/2025/05/dji-mavic4-pro-activetrack-testing-review.html)
- Aurelia X6 Standard: 4.2 kg empty, 6.725 kg with standard batteries (7.2 kg LE), payload up to 5 kg — [UAV Systems International](https://uavsystemsinternational.com/products/aurelia-x6-standard)

### Inferences
- What ArduCopter will do to Track Fly's commands, calculated from the defaults (PSC_JERK_XY = 5 m/s³, WPNAV_ACCEL = 2.5 m/s²):
  - A single 50 ms zero "blip" can change the shaped acceleration by at most 5 × 0.05 = 0.25 m/s², or about 0.006 m/s of velocity before recovery. Physically negligible, but each blip restarts deceleration/acceleration shaping and logs as stop-and-go. It also shows the planner's state machine is dropping proposals. Yaw switches to HOLD only on a GUID_TIMEOUT, not on a single zero.
  - A real "stop on arrival" from 1.2 m/s is a jerk-limited triangle (peak decel √(1.2·5) ≈ 2.45 m/s² < 2.5). It takes ≈ 0.98 s and ≈ 0.59 m, so the vehicle overshoots any instantly-stopped proposal by ~0.6 m.
  - With a 2 m keep-out and a person closing at 1.5 m/s, the drone has under ~1 s of margin unless it retreats proactively.
- If the companion process freezes with the default GUID_TIMEOUT = 3 s, the X6 keeps its last velocity for up to 3 s: 3.6 m at 1.2 m/s. Recommend GUID_TIMEOUT ≈ 0.5–1.0 s with a 20 Hz stream. Also run a companion-side watchdog that commands a zero-velocity hold or LOITER on internal faults, and keep a fence enabled.
- Interface choice:
  - Velocity(+accel) setpoints get AC_Avoid limiting and are simplest. Pos+vel+acc setpoints from a smooth trajectory, sampled at 20–50 Hz, track better (feed-forward) but bypass AC_Avoid in 4.5.
  - Use vel+acc first, with SUPER's trajectory sampled for velocity plus acceleration feed-forward and yaw/yaw-rate in the same message.
  - Command rate: ArduPilot only requires ≥ 1 Hz. 10–50 Hz is a common practice choice, not an ArduPilot spec.
- Smoothing layer (cheap, high value):
  - (1) Never publish single-cycle zeros. Hold or decay the last valid command for up to N cycles (e.g., 3–5 × 50 ms), then decelerate along a jerk-limited profile.
  - (2) Pass the reference through Ruckig (MIT) with limits slightly inside ArduCopter's (v ≤ 1.2 m/s, a ≤ 1.5–2 m/s², j ≤ 3–4 m/s³) so the FC shaper never saturates and shadow-mode displays match what the FC would fly.
  - (3) Replace "stop on arrival" with continuous tracking of a moving viewpoint, using the predicted target from Q4.
- Retreat behaviour: in all states (tracking, search, hover), if any human-sized LiDAR cluster is within keep-out + margin (e.g., 3 m) and closing at more than about 0.3 m/s, command a retreat. Retreat along the person→drone direction, rotated toward known-free space, and/or climb 1 m. Keep yaw on the person. Cap retreat speed at the following cap. This mirrors commercial "avoidance bubble" behaviour. Note that the MID-360 0.1 m blind zone is irrelevant at these distances.

### Gaps
- No official ArduPilot number for end-to-end MAVROS→FC command latency; measure in SITL and on the bench (MAVROS timestamps vs. FC logs: GUID/PSCN messages).
- Did not verify whether ArduCopter's AC_Avoid can be fed by companion MAVLink OBSTACLE_DISTANCE/DISTANCE_SENSOR data for a "proximity bubble" around the X6 in 4.5.4 (likely, but not confirmed here).
- No standard or regulation gives a minimum person-to-drone separation for following; proxemics distances are lab results with small samples.

## 7. Validation methodology before live flight + proposed simulation experiments + ranked adoption list

### Takeaway
The standard ladder is: shadow mode (current) → ArduPilot SITL + Gazebo with the full MAVROS chain (ardupilot_gazebo, LGPL-3.0) → HIL/bench on the Jetson with props off → tethered or low-altitude flights with a safety pilot on an RC mode switch → open-field following with a participating subject only. In the US, a 6.7 kg X6 is not eligible for any Part 107 operations-over-people category, so only the participating subject and crew may be under it, and never non-participants. In the EU it would sit in A3/Specific, with large separation from uninvolved persons.

### Cited Findings
- ArduPilot/ardupilot_gazebo: "Plugins and models for vehicle simulation in Gazebo Sim with ArduPilot SITL controllers", LGPL-3.0, active Oct 2026 — [GitHub](https://github.com/ArduPilot/ardupilot_gazebo)
- SUPER's own mars_uav_sim / perfect_drone_sim loads custom .pcd maps for planner testing — [GitHub hku-mars/SUPER](https://github.com/hku-mars/SUPER)
- FAA 14 CFR 107.39 prohibits flight over people except the pilot/participants, people in a covered structure or stationary vehicle, or under Subpart D. Subpart D categories:
  - Cat 1: < 250 g (0.55 lb).
  - Cat 2: injury below that of 11 ft-lb of kinetic energy from a rigid object, and no exposed rotating parts that could lacerate.
  - Cat 3: same at 25 ft-lb, plus operating limits.
  - Cat 4: special airworthiness certificate.
  - Any drone outside these categories is not eligible for operations over people. Sustained flight over open-air assemblies requires Remote ID; otherwise only "brief, one-time transiting".
  - — [UC drones guide](https://ucdrones.github.io/New_User_Guide/operations-over-people.html); [Federal Register final rule](https://www.federalregister.gov/documents/2021/01/15/2020-28947/operation-of-small-unmanned-aircraft-systems-over-people); [FAA OOP executive summary](https://www.faa.gov/sites/faa.gov/files/2021-08/OOP_Executive_Summary.pdf)
  - Note: secondary sources disagree on Cat 3 details (open-air assemblies, moving vehicles); the eCFR text was not reachable — [Unmanned Aerial Online](https://unmanned-aerial.com/drone-operations-over-people-category-1-2-3-4-explained/)
- EASA: Open category subdivided into A1 (over people but not assemblies), A2 (close to people: horizontal distance ≥ max(30 m, or 5 m in low-speed mode, height) — the 1:1 rule), A3 (far from people; often stated as 150 m from residential/urban areas, must not overfly uninvolved persons); anything outside Open falls into Specific (operational authorisation/risk assessment) — [EASA FAQ](https://www.easa.europa.eu/en/faq/116452); [Swiss FOCA/BAZL](https://www.bazl.admin.ch/en/flight-rules-drones); [EASA Easy Access Rules UAS](https://www.easa.europa.eu/en/document-library/easy-access-rules/online-publications/easy-access-rules-unmanned-aircraft-systems?page=5); [ENAC A1/A2/A3](https://www.enac.gov.it/sicurezza-aerea/droni/categoria-aperta-open-category/sottocategorie-a1-a2-a3/)
- Aurelia X6 Standard all-up weight 6.725 kg with standard batteries — [UAV Systems International](https://uavsystemsinternational.com/products/aurelia-x6-standard)

### Inferences
**Regulatory implications (not legal advice; verify with the university's drone office)**
- At ~6.7 kg the X6 cannot qualify for Part 107 Category 1–3 without an FAA-accepted declaration of compliance, which is impractical. So:
  - The followed person must be a briefed, directly participating crew member.
  - The test area must exclude non-participants, e.g. a closed field with a perimeter.
  - The trajectory should avoid passing over the subject: keep a lateral and above-head offset, which the 5 m stand-off and 2 m keep-out already approximate.
- In EASA terms, the X6 would need Specific-category authorisation for close following, or a legacy/A3-style setup with no uninvolved persons nearby.

**Pre-flight validation ladder**
1. Shadow mode (done): log what would have been commanded and compare with what the human pilot did.
2. SITL + Gazebo + the real MAVROS bridge, with GUID_TIMEOUT, PSC_JERK_XY, WPNAV_ACCEL and the fence matching the aircraft parameter file. Measure command latency, timeout behaviour, and that companion-side faults yield a hold.
3. Bench HIL: Jetson + CubeOrange+ on the bench, props off, real sensors pointed at a walking person; verify the command stream at rate with no blips.
4. Field, stepwise:
   - (a) Guided with velocity capped (e.g., 0.5 m/s), large keep-out (≥ 5 m), geofence a few metres around the test area, safety pilot holding a mode switch to LOITER/AltHold, altitude floor and ceiling.
   - (b) Static-subject tests, then slow walking, then the full speed cap.
   - (c) A tether for the first closed-loop flights if the X6 can carry one.
   - Abort criteria written down: lost track for > X s, min separation < Y, unexpected yaw.

### Proposed Gazebo experiments (run off the Jetson where possible, or one at a time)
- **E1 Open-space map policy (highest value).**
  - Arms:
    - A0: current returns-only map, unknown never free.
    - A1: SUPER-native (exploratory trajectory and follow goals may enter unknown; backup must stay in known-free).
    - A2: synthetic max-range free rays (angular bins with no return within R_free = 10 m, elevation > −3°).
    - A3: A1 + A2. Optionally A4: longer ray_range (10–15 m) + lower altitude.
  - Courses: open spiral (the failure case), evasion course (regression check), plus a "thin pole field" with 5–10 cm poles and a dark-material obstacle to probe A2's failure mode.
  - Metrics: % time tracking (in FOV + LOS), % time holding still while the person moves, permanent-loss count, time-to-reacquire, min hull clearance to obstacles (distribution, not only the min), any LOS-through-obstacle errors.
  - Runs: ≥ 10 seeds per arm, since 2/4 permanent losses is too few to separate arms. Report Wilson 95% CIs.
- **E2 Motion-predicted moving viewpoints vs. stop-on-arrival.**
  - Predictors: none (current), CV-EKF, CTRV, IMM (CV + CTRV + stop), each with a 1 s and a 2 s horizon. The viewpoint is computed for the predicted target at t+τ and continuously re-targeted, with no stop on arrival.
  - Person scripts: straight walk, sudden 90° turns, stop-start, a U-turn behind an occluder.
  - Metrics: bearing error, stand-off error, occlusion rate, number of zero-velocity cycles, RMS jerk, reacquisition time after a scripted occlusion.
- **E3 Command smoothing + SITL closed loop.**
  - Arms: (a) raw planner output; (b) hold-last + Ruckig (v 1.2, a 1.5–2, j 3–4); (c) b + vel+acc feed-forward.
  - Run through ArduPilot SITL + ardupilot_gazebo with the X6's parameters, sending SET_POSITION_TARGET_LOCAL_NED via MAVROS at 20 Hz. Inject 50–500 ms command dropouts and a companion freeze, with GUID_TIMEOUT at 3 s and at 0.5 s.
  - Metrics: blip count, RMS jerk/accel of the simulated vehicle, tracking lag, distance travelled after a freeze, AC_Avoid/fence interventions.
- **E4 People-approach and search safety.**
  - Scripts: (i) the person walks straight at the hovering or searching drone at 0.5, 1.0 and 1.5 m/s from 0°, 90° and 180°; (ii) after a scripted loss, the person reappears behind the drone; (iii) a second, unrelated person approaches during search.
  - Compare: no retreat (current) vs. retreat + climb.
  - Metrics: min person–drone separation (target ≥ 2 m), time below 2 m, collisions with obstacles during retreat.
  - Also compare search policies after loss (hover vs. predicted-coast + particle search vs. + climb): reacquisition rate within 20 s and time-to-reacquire.

**Ranked adoption list (benefit vs effort; my judgement, based on the findings above)**
1. Command layer hygiene. Low effort, high benefit, needed before any live flight:
   - Hold-last/decay instead of zero blips; continuous moving viewpoint instead of stop-on-arrival; Ruckig jerk limits inside ArduCopter's.
   - Stream vel+acc+yaw at 20 Hz, set GUID_TIMEOUT to 0.5–1 s, keep a fence enabled, and add a companion watchdog.
2. Retreat-on-approach in all states, using LiDAR human-sized clusters. Low–medium effort, high safety benefit; fixes the 0.3–0.5 m approach.
3. Open-space unknown-space policy. Medium effort, high benefit; fixes the 17–41% holding and permanent losses on the spiral course.
   - First restore SUPER's own exploratory-in-unknown + backup-in-known-free behaviour.
   - Then add elevation-gated short-range free rays and tune ray_range/altitude. Validate with E1, including thin and dark obstacles.
4. Target prediction (CV/IMM, obstacle-checked) driving viewpoints, yaw lead and search seeding. Low–medium effort, medium–high benefit.
5. Staged lost-person search: coast → particle/frontier search → climb + yaw scan → hold/RTL. Medium effort, medium benefit; optional phone-GPS/UWB cue.
6. Visibility/occlusion cost over the predicted horizon (Elastic/Eva-style sector visibility, or Swarm-Tracker's SSDF). Medium–high effort; the obstacle-rich benchmark is already at 98%, so the gain is mainly at corners and turns. Mind GPL/AGPL if code is copied.
7. Full perception-aware MPC or RL end-to-end trackers. High effort, uncertain benefit for a 1.2 m/s hexacopter; not recommended now.

### Gaps
- No primary source found for recommended tethered-test protocols or university-specific safety-pilot procedures; HIL specifics for CubeOrange+ with MAVROS not researched.
- The eCFR text of 14 CFR 107 Subpart D could not be fetched (redirected); category details come from FAA-summary-derived secondary sources and should be confirmed against the eCFR/FAA site.
- Whether the user's lab is US (FAA) or EU (EASA) is not stated; both are summarised.

# Target-local ONNX and TensorRT preparation

## Native TensorRT backend (Jetson default)

Added 2026-11-05. `track_fly.trt_detector.TrtPersonDetector` runs a serialized
TensorRT engine directly (TensorRT 10 Python API with `pycuda`), with the same
`detect(rgb)` contract, preprocessing, decoding and NMS as the ONNX Runtime
path below; the two share that code. The engine is built from the ONNX model
on first use (FP16 by default) and cached next to it as
`<model>.<precision>.engine` with a JSON sidecar recording the model SHA-256,
input shape, precision, TensorRT version, build time and engine SHA-256. A
cached engine is reused only when the sidecar matches; otherwise it is rebuilt.
Builds take 7-12 minutes on the AGX Orin at the 50 W CPU cap and run in a
child process; concurrent starts wait on a file lock instead of building twice.

ROS parameters of the `onnx_detector` executable for the Jetson:

| Parameter | Value | Note |
| --- | --- | --- |
| `backend` | `tensorrt` | `onnxruntime` keeps the provider-based path below (node default) |
| `precision` | `fp16` | or `fp32` |
| `engine_path`, `engine_cache_dir` | empty | default: next to the model |
| `allow_engine_build` | `true` | `false` turns a missing or stale engine into a start-up error |
| `resize_mode` | `ultralytics_linear` | the preprocessing the exported YOLOv8 model expects |
| `confidence` | `0.4` | |
| `cpu_threads` | `4` | ONNX Runtime CPU provider only |

Every way of failing to start (missing model, missing engine with building
disabled, corrupt engine, unknown backend, unavailable provider) exits with a
message; there is no silent fallback to another backend.

Measured on the AGX Orin (50 W mode, CPU capped at 1.5 GHz, YOLOv8n,
640x480 input, other jobs sharing the machine; details in
`docs/verification-2026-11.md`):

| Backend | `detect()` p50 / p95 | Process RSS |
| --- | --- | --- |
| TensorRT FP16 (native) | 7.9 / 11.8 ms | about 350 MiB |
| TensorRT FP32 (native) | 10.4 / 17.2 ms | about 340 MiB |
| ONNX Runtime CUDA provider | 14.5 / 29.3 ms | about 900 MiB |
| ONNX Runtime CPU provider, 4 threads | 149 / 184 ms | |

TensorRT FP16 and ONNX Runtime CPU agree on every frame tested (86 RealSense
frames, one Gazebo frame, two COCO sample images and 60 Gazebo video frames)
at confidence 0.4: same detection count, worst box IoU 0.987, worst confidence
difference 0.007.

To build or check the engine by hand:

```bash
python3 scripts/prepare_tensorrt.py ~/track_fly_ws/models/yolov8n.onnx --shape 1 3 640 640 --engine
# --force rebuilds, --precision fp32 builds the FP32 variant
```

ONNX Runtime 1.20 on aarch64 can return class scores one float32 rounding step
below zero. The decoder accepts scores within 1e-6 of [0, 1] and clamps them;
anything further out, NaN or infinite is still rejected.

The sections below describe the original provider-based tooling, which remains
available.

No detector model is included. An optional ONNX Runtime backend is available
for the fixed contract described below; it has been tested with synthetic
tensors, a fake session, and a generated graph running on CPU ONNX Runtime.
No trained detector model has been validated. The preparation tool
accepts a self-contained ONNX model with one float32 image input in NCHW order
and batch size 1, and one or more outputs. It checks the ONNX graph, input type
and shape, and records output names. **This does not establish that the model is
a person detector**, validate output semantics, or establish prediction
accuracy. Export procedure and
pinned training/inference dependencies depend on the model selected after
benchmarking candidate models; they cannot be specified reproducibly until that
selection is made.

## Optional ONNX Runtime backend

`track_fly.onnx_detector.OnnxPersonDetector` accepts a model with exactly one
static float32 `[1, 3, H, W]` input and one float32 output `[1, 4+C, N]`.
Input is RGB normalized by 255, resized with the implementation's nearest
neighbor sampling and letterboxed with value 114. The output must contain
decoded `(cx, cy, width, height)` in network-input pixels, followed by `C`
class probabilities between zero and one, with no objectness field and no
embedded NMS. The backend selects detections whose highest-scoring class is
the configured person index, applies confidence filtering and NMS, and
restores coordinates to the original RGB image. It considers at most the top
3,000 candidates and returns at most 100 detections by default.

The optional `resize_mode='ultralytics_linear'` requires OpenCV and implements
static `LetterBox(auto=False)` linear interpolation and continuous-gain
coordinate restoration. It has been compared to Ultralytics 8.3.40's LetterBox,
NMS and scale_boxes with two real candidate models on one image; see
[the candidate notes](benchmarks/workstation-candidates.md). The ROS detector
accepts the same `resize_mode` startup parameter, and the stress/validation
scripts accept `--resize-mode`. The legacy `nearest` default remains explicit;
select the preprocessing validated for the actual model.

Install a compatible `onnxruntime` for the actual platform separately; it is
not a required project dependency and has not been tested on the Nano.
Provider availability depends on that installation. For an
already exported and independently validated compatible model:

```python
from track_fly.onnx_detector import OnnxPersonDetector
from track_fly.detector import LatestFrameWorker

backend = OnnxPersonDetector(
    'person.onnx', class_count=80, person_class=0,
    providers=('CPUExecutionProvider',),
)
worker = LatestFrameWorker(backend)
try:
    # rgb is an H x W x 3 uint8 RGB array; stamp_ns is its source timestamp.
    worker.submit(rgb, stamp_ns)
    # Poll worker.take() from the application and check result timestamp and
    # result.error before using it; do not block navigation waiting for it.
finally:
    stopped = worker.close(timeout=1.0)
```

The example assumes an 80-class model with person at index zero; those values
must match the actual model. Closing can return `False` if inference is still
running. A model's own preprocessing, output layout, activation, class mapping,
and NMS must be checked against a reference; many exports use a different
resize algorithm or tensor layout. Graph validation and synthetic tests cannot
establish detection accuracy or interoperability with a given model.

The opt-in ROS adapter `onnx_detector` runs this backend in the bounded
latest-frame worker. For example, after building and sourcing the Jazzy
package, with a compatible model and ONNX Runtime already installed:

```bash
ros2 run track_fly onnx_detector --ros-args -p enabled:=true \
  -p rgb_topic:=/camera/camera/color/image_raw \
  -p model_path:=/absolute/path/to/validated_person.onnx \
  -p class_count:=80 -p person_class:=0 -p provider:=CPUExecutionProvider
```

The class count and index above are examples and must match the model. The
private `~/detections` output is a `vision_msgs/Detection2DArray` bearing the
original RGB stamp and optical frame. Configure the RGB-D adapter's
`detections_topic` to that output and its `rgb_topic` to the same source.
The detector is disabled by default and requires explicit configuration.
Inference errors and results older than `max_result_age_ms` (default 200 ms,
maximum 250 ms) are dropped. Its input and the RGB-D adapter must share a ROS
clock; ensure the adapter's bounded image history covers the detector latency.
An empty successful batch means no detections, while a dropped/error result
is not published. Its node is read-only and does not command the vehicle.
Synthetic ROS tests do not validate model accuracy, actual camera messages,
the selected provider, or performance.

Install a compatible `onnx` package in the target environment, using versions
compatible with the model exporter and JetPack. For a model already exported:

```bash
python3 scripts/prepare_tensorrt.py model.onnx --shape 1 3 640 640
python3 scripts/prepare_tensorrt.py model.onnx --shape 1 3 640 640 \
  --engine artifacts/person-fp16.engine --trtexec /usr/src/tensorrt/bin/trtexec
```

Create the output directory first. The second command is intentionally limited
to Jetson and requests an FP16 TensorRT build using that device's `trtexec`.
Dynamic inputs get a fixed min/opt/max shape; static inputs must match the
specified dimensions. TensorRT may use other precision for some layers. A log
and JSON sidecar record the model and engine SHA-256, shapes, output names,
command, L4T, available GPU, CUDA, and TensorRT version information. Review the
build log for actual precision and versions; tools such as `nvidia-smi` or
`nvcc` may be unavailable on Jetson. Existing engine/log/metadata paths are not
overwritten. Do not distribute this engine as portable across devices or software
versions. Rebuild after any target software or model change.

Validation of the ONNX graph is not inference validation. Before deployment,
compare reference, ONNX and TensorRT outputs on representative images and
measure target Nano latency, throughput, detection accuracy, dropped frames,
resource usage, and sustained temperature. No such measurements have been made.

## Target-local fixed-image stress tool

After obtaining a compatible model and target-specific ONNX Runtime provider,
the following opt-in tool runs a resident RGB image through the bounded worker
at the requested producer rate; it issues no flight commands:

```bash
python scripts/benchmark_detector.py --model person.onnx --image representative.jpg \
  --class-count 80 --person-class 0 --provider TensorrtExecutionProvider \
  --duration 600 --rate 30 --output nano-stress.json --tegrastats-log nano-tegrastats.log
```

The provider name is an example; it must exist in the target's ONNX Runtime
installation. Verify execution-provider placement and precision independently;
provider availability alone does not prove all nodes ran in TensorRT or FP16.
Use a model and matching class configuration that have been validated against a
reference. The report includes model and image hashes, input contract, platform
and installed CUDA/TensorRT packages, session-run and full backend p50/p95,
submit-to-poll p50/p95, completed rate, worker drops/errors, producer scheduling
misses, process CPU, RSS and thermal samples. If requested, the raw tegrastats
log and parsed GPU utilization and system RAM are saved; a missing usable GPU or
RAM sample causes a nonzero exit. Model loading and three warmups occur before
the measured interval. An unfinished worker or inference error also returns
nonzero. Temperatures depend on sensors exposed in sysfs.

This is a **fixed-image** load test. Submit-to-poll time includes queueing and
postprocessing but excludes camera capture, ROS, fusion, mapping, planning and
commands. Its producer rate caps measured throughput, so repeat at multiple
rates and durations. A long run can reveal sustained thermal behavior, but
camera-to-command latency, representative accuracy and actual Nano performance
still require measurements on the target system. No target measurements are
claimed here.

To run the offline tooling tests in a disposable workstation environment:

```bash
python3 -m venv /tmp/track-fly-onnx-verify
/tmp/track-fly-onnx-verify/bin/pip install 'onnx==1.17.0' 'pytest==9.2.0'
/tmp/track-fly-onnx-verify/bin/python -m pytest -q scripts/test_prepare_tensorrt.py
```

These versions were used for this workstation test and are not a target JetPack
compatibility recommendation. The root pytest configuration does not discover
the script tests by default. If ONNX is absent, pytest skips these tests. The
test fixtures are synthetic graphs; they do not exercise TensorRT.

The real-runtime integration test uses a generated ONNX graph whose output
depends on image intensity; it is not a trained person detector. To reproduce
the CPU-only x86-64 workstation check in a fresh Python 3.12 environment:

```bash
python3 -m venv /tmp/track-fly-ort-verify
/tmp/track-fly-ort-verify/bin/pip install 'numpy==2.5.4' 'protobuf==7.36.2' 'onnx==1.17.0' 'onnxruntime==1.20.1' 'pytest==9.2.0'
/tmp/track-fly-ort-verify/bin/python -m pytest -q src/track_fly/test/test_onnx_runtime_integration.py
```

This test constructs an actual CPU `InferenceSession`, feeds black, red, and
white images, and checks thresholding and NMS. It is skipped when ONNX or
ONNX Runtime is absent. These workstation package versions do not establish
compatibility with JetPack, GPU or TensorRT providers. The test provides no
evidence about real person-detection accuracy, deployed latency, or Nano
resource and thermal behavior.

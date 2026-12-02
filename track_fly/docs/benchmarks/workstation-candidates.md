# Workstation detector compatibility probe

Two candidate Ultralytics YOLOv8 detection checkpoints (`n` and `s`) were
exported to static batch-one FP32 ONNX at 640 × 640, opset 17, with no embedded
NMS. On the same downloaded `bus.jpg`, the repository's nearest-neighbor
letterbox, decoder and NMS were applied to PyTorch and ONNX outputs. Raw output
maximum absolute differences were 0.00107 (`n`) and 0.00132 (`s`); the resulting
person boxes and scores passed the script's tolerances. Both returned four
person detections on this single image. These are model-compatibility checks,
not evidence of detection accuracy or identity performance.

On the x86-64 workstation's AMD Ryzen 9 7950X, ONNX Runtime CPU with one intra-op
thread, three warmups and 30 sequential runs, measured preprocessing, inference,
and postprocessing together had p50/p95 72.21/72.91 ms (`n`) and 202.33/202.87
ms (`s`). The machine was not isolated for a controlled benchmark. See the
respective [n record](yolov8n-workstation-cpu.json) and
[s record](yolov8s-workstation-cpu.json) for versions, hashes and detections.
The sample is not a representative dataset; these figures do not select a
model or measure TensorRT, the Jetson Orin Nano, throughput under load, resource
usage, thermals, or flight behavior. Nano candidate benchmarks and accuracy
comparisons are still required.

The input uses the repository's nearest-neighbor resize, which differs from
the usual Ultralytics preprocessing. The test compares both backends on the
same input; it does not establish equivalence to the default Ultralytics
prediction pipeline. Model evaluation must include that difference.

An additional `ultralytics_linear` compatibility mode now matches the pinned
Ultralytics 8.3.40 static `LetterBox(auto=False)` tensor exactly on this image.
For both candidate exports, final detections agree with the pinned native NMS
and `scale_boxes` operations applied to PyTorch output within 0.1 pixel and
0.001 score absolute tolerances. Run the validation command with
`--resize-mode ultralytics_linear` to repeat this check. This is a static square
input comparison; the pinned package's PyTorch predictor may use automatic
rectangular padding. It is not a general prediction-pipeline equivalence or
accuracy claim. The extra runs used three timing iterations, so they are
compatibility evidence and do not replace the earlier timing records.
The [n linear record](yolov8n-linear-compatibility.json) and
[s linear record](yolov8s-linear-compatibility.json) preserve hashes and output
detections for those checks.

## Reproduce the workstation probe

The experiment used Python 3.11, NumPy 1.26.0, Ultralytics 8.3.40, PyTorch
2.7.0+cu128, torchvision 0.22.0+cu128, ONNX 1.19.1, ONNX Runtime 1.20.1 and
OpenCV 4.11.0. Install these versions in an isolated environment. GPU execution
was not used; a CPU-only PyTorch build may behave differently and would be a
different environment. These top-level versions are not a complete transitive
dependency lock. Ultralytics distributes its software and models under its own
[license terms](https://github.com/ultralytics/ultralytics/blob/v8.3.40/LICENSE);
review them before distribution or deployment. `.pt` checkpoints can execute
code when loaded, so use only trusted weights. No model is included in this
repository.

From the repository root, with those dependencies and this package installed:

```bash
mkdir -p /tmp/track-fly-candidates
curl -fL -o /tmp/track-fly-candidates/yolov8n.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt
curl -fL -o /tmp/track-fly-candidates/yolov8s.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s.pt
curl -fL -o /tmp/track-fly-candidates/bus.jpg https://raw.githubusercontent.com/ultralytics/ultralytics/v8.3.40/ultralytics/assets/bus.jpg
if (cd /tmp/track-fly-candidates && sha256sum -c <<'EOF'
f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36  yolov8n.pt
1f47a78bf100391c2a140b7ac73a1caae18c32779be7d310658112f7ac9aa78a  yolov8s.pt
c02019c4979c191eb739ddd944445ef408dad5679acab6fd520ef9d434bfbc63  bus.jpg
EOF
); then
  python scripts/export_yolov8_candidate.py /tmp/track-fly-candidates/yolov8n.pt &&
  python scripts/export_yolov8_candidate.py /tmp/track-fly-candidates/yolov8s.pt &&
  python scripts/validate_yolov8_candidate.py --weights /tmp/track-fly-candidates/yolov8n.pt --onnx /tmp/track-fly-candidates/yolov8n.onnx --image /tmp/track-fly-candidates/bus.jpg --output /tmp/track-fly-candidates/n-result.json &&
  python scripts/validate_yolov8_candidate.py --weights /tmp/track-fly-candidates/yolov8s.pt --onnx /tmp/track-fly-candidates/yolov8s.onnx --image /tmp/track-fly-candidates/bus.jpg --output /tmp/track-fly-candidates/s-result.json
else
  printf '%s\n' 'Hash verification failed; do not load these files.' >&2
fi
```

Export and result commands refuse to overwrite an existing output. ONNX graph
hashes can differ with exporter versions and platforms. The scripts assume a
COCO 80-class model with person at index zero and fail if the tested raw output
contract or cross-backend comparison does not match.

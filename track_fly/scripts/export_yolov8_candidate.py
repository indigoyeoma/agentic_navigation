#!/usr/bin/env python3
"""Export a local, trusted YOLOv8 detection checkpoint to static ONNX.

This does not download models or select a deployment detector. PyTorch .pt
checkpoints can execute code when loaded; use only a trusted checkpoint.
"""
import argparse
from pathlib import Path

import onnx
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weights', type=Path)
    args = parser.parse_args()
    if args.weights.suffix != '.pt' or not args.weights.is_file():
        parser.error('supply an existing .pt checkpoint')
    expected = args.weights.with_suffix('.onnx')
    if expected.exists():
        parser.error('output already exists; choose another weights path')
    output = Path(YOLO(str(args.weights)).export(
        format='onnx', imgsz=640, batch=1, dynamic=False, simplify=False,
        opset=17, device='cpu', nms=False))
    if output.resolve() != expected.resolve() or not output.is_file():
        raise RuntimeError('exporter returned an unexpected output path')
    onnx.checker.check_model(str(output))
    print(f'Validated ONNX graph: {output}')


if __name__ == '__main__':
    main()

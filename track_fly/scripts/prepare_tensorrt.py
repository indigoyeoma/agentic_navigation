#!/usr/bin/env python3
"""Validate a single-image ONNX contract and build the device-local TRT engine.

With `--engine` this builds (or confirms) exactly the cached engine that
`track_fly.trt_detector.TrtPersonDetector` loads at run time: the engine file
plus its `.json` sidecar (model SHA-256, input shape, precision, TensorRT
version, build time). An engine whose sidecar already matches is not rebuilt
unless `--force` is given. Only static [1,3,H,W] models can be built.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def validate(path, shape):
    try:
        import onnx
    except ImportError as exc:
        raise ValueError('install the onnx Python package to validate the model') from exc
    try:
        model = onnx.load(str(path), load_external_data=False)
        if any(t.data_location == onnx.TensorProto.EXTERNAL for t in model.graph.initializer):
            raise ValueError('external tensor data is unsupported; use a self-contained ONNX model')
        onnx.checker.check_model(model)
    except Exception as exc:
        raise ValueError(f'ONNX validation failed: {exc}') from exc
    initializer_names = {t.name for t in model.graph.initializer}
    inputs = [value for value in model.graph.input if value.name not in initializer_names]
    if len(inputs) != 1 or len(model.graph.output) == 0:
        raise ValueError('expected one image input and at least one output')
    inp = inputs[0]
    tensor = inp.type.tensor_type
    if tensor.elem_type != onnx.TensorProto.FLOAT:
        raise ValueError('expected float32 image input')
    dims = tensor.shape.dim
    if len(dims) != 4 or shape[0] != 1 or shape[1] != 3:
        raise ValueError('expected input shape [1,3,H,W]')
    for dim, requested in zip(dims, shape):
        if dim.HasField('dim_value') and dim.dim_value > 0 and dim.dim_value != requested:
            raise ValueError('requested shape does not match a fixed model dimension')
    return {'name': inp.name, 'shape': shape,
            'dynamic': any(not d.HasField('dim_value') or d.dim_value <= 0 for d in dims),
            'outputs': [output.name for output in model.graph.output],
            'onnx_version': onnx.__version__,
            'opsets': [{'domain': op.domain, 'version': op.version} for op in model.opset_import]}


def engine_cache():
    """The runtime's engine cache module, from the source tree if not installed."""
    try:
        from track_fly import trt_detector
    except ImportError:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src' / 'track_fly'))
        from track_fly import trt_detector
    return trt_detector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('--shape', nargs=4, type=int, required=True, metavar=('N', 'C', 'H', 'W'))
    parser.add_argument('--engine', type=Path, nargs='?', const=Path(),
                        help='build on the Jetson to this file, or with no value to the runtime default '
                             '<model stem>.<precision>.engine next to the model; omit to validate only')
    parser.add_argument('--precision', choices=('fp16', 'fp32'), default='fp16')
    parser.add_argument('--force', action='store_true',
                        help='rebuild even if the cached engine matches the model')
    parser.add_argument('--trtexec', help='ignored: engines are built with the TensorRT Python API '
                                          'so that the runtime accepts them')
    args = parser.parse_args()
    if any(v <= 0 for v in args.shape):
        parser.error('all shape dimensions must be positive')
    try:
        if not args.model.is_file():
            raise ValueError(f'model not found: {args.model}')
        try:
            contract = validate(args.model, args.shape)
        except ValueError as exc:
            if args.engine is None or 'install the onnx Python package' not in str(exc):
                raise
            # Explicit, not silent: the build below parses the model with
            # TensorRT, which enforces the static float32 [1,3,H,W] contract.
            contract = {'onnx_checker': 'skipped: onnx Python package not installed; '
                                        'the TensorRT parser validates the model instead'}
        print(json.dumps({'model_sha256': sha256(args.model), 'input_contract': contract}, indent=2))
        if args.engine is None:
            return 0
        if platform.machine() != 'aarch64' or not Path('/etc/nv_tegra_release').is_file():
            raise ValueError('engine build requires a Jetson; build on the intended target')
        if args.trtexec:
            print('note: --trtexec is ignored; building with the TensorRT Python API', file=sys.stderr)
        try:
            engine, info, built = engine_cache().ensure_engine(
                args.model, precision=args.precision,
                engine_path=None if args.engine == Path() else args.engine,
                force=args.force, log=lambda message: print(message, file=sys.stderr, flush=True))
        except RuntimeError as exc:
            raise ValueError(str(exc)) from exc
        if info['input_shape'] != args.shape:
            raise ValueError(f'engine input shape {info["input_shape"]} differs from --shape {args.shape}')
        info = dict(info, jetpack_l4t=Path('/etc/nv_tegra_release').read_text().strip())
        print(json.dumps({'engine': str(engine), 'metadata': str(engine) + '.json',
                          'built': built, 'engine_metadata': info}, indent=2))
        print(('Built' if built else 'Up to date, not rebuilt:'), engine)
        return 0
    except (ValueError, OSError) as exc:
        print('error:', exc, file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

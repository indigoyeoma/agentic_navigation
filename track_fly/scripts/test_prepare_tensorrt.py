"""Offline ONNX preparation tests; the graph checks need the optional onnx package."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

try:
    import onnx
except ImportError:
    onnx = None
needs_onnx = pytest.mark.skipif(onnx is None, reason='onnx Python package not installed')
spec = importlib.util.spec_from_file_location('prepare_tensorrt', Path(__file__).with_name('prepare_tensorrt.py'))
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


def make_model(path, dims, dtype=None):
    helper = onnx.helper
    dtype = onnx.TensorProto.FLOAT if dtype is None else dtype
    value = helper.make_tensor_value_info('image', dtype, dims)
    output = helper.make_tensor_value_info('output', dtype, dims)
    model = helper.make_model(helper.make_graph([helper.make_node('Identity', ['image'], ['output'])],
                                               'fixture', [value], [output]))
    onnx.save(model, path)


@needs_onnx
def test_fixed_and_dynamic_shapes(tmp_path):
    model = tmp_path / 'model.onnx'
    make_model(model, [1, 3, 8, 8])
    assert not prepare.validate(model, [1, 3, 8, 8])['dynamic']
    with pytest.raises(ValueError, match='fixed model dimension'):
        prepare.validate(model, [1, 3, 16, 8])
    make_model(model, [1, 3, 'height', 'width'])
    assert prepare.validate(model, [1, 3, 16, 8])['dynamic']
    with pytest.raises(ValueError, match='shape'):
        prepare.validate(model, [2, 3, 16, 8])


@needs_onnx
def test_dtype_and_malformed_file_fail_cleanly(tmp_path):
    model = tmp_path / 'model.onnx'
    make_model(model, [1, 3, 8, 8], onnx.TensorProto.UINT8)
    with pytest.raises(ValueError, match='float32'):
        prepare.validate(model, [1, 3, 8, 8])
    model.write_bytes(b'not onnx')
    result = subprocess.run([sys.executable, str(Path(prepare.__file__)), str(model),
                             '--shape', '1', '3', '8', '8'], capture_output=True, text=True)
    assert result.returncode == 1
    assert 'ONNX validation failed' in result.stderr
    assert 'Traceback' not in result.stderr


@needs_onnx
def test_non_jetson_refuses_engine(tmp_path, monkeypatch, capsys):
    model = tmp_path / 'model.onnx'
    engine = tmp_path / 'engine'
    make_model(model, [1, 3, 8, 8])
    monkeypatch.setattr(prepare.platform, 'machine', lambda: 'x86_64')
    monkeypatch.setattr(sys, 'argv', ['prepare_tensorrt.py', str(model), '--shape', '1', '3', '8', '8',
                                    '--engine', str(engine)])
    assert prepare.main() == 1
    assert 'requires a Jetson' in capsys.readouterr().err
    assert not engine.exists()


class EngineCache:
    """Stands in for track_fly.trt_detector; records what the script asks for."""
    def __init__(self, shape=(1, 3, 8, 8), built=True, error=None):
        self.requests, self.shape, self.built, self.error = [], list(shape), built, error

    def ensure_engine(self, model, *, precision, engine_path, force, log):
        self.requests.append(dict(model=model, precision=precision, engine_path=engine_path, force=force))
        log('building')
        if self.error:
            raise self.error
        engine = engine_path or model.with_name(f'{model.stem}.{precision}.engine')
        return engine, {'input_shape': self.shape, 'precision': precision}, self.built


def run_main(monkeypatch, capsys, cache, *arguments, jetson=True, checker=None):
    monkeypatch.setattr(prepare.platform, 'machine', lambda: 'aarch64' if jetson else 'x86_64')
    monkeypatch.setattr(prepare, 'engine_cache', lambda: cache)
    if checker is not None:
        monkeypatch.setattr(prepare, 'validate', checker)
    monkeypatch.setattr(sys, 'argv', ['prepare_tensorrt.py', *map(str, arguments)])
    code = prepare.main()
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def no_onnx(path, shape):
    raise ValueError('install the onnx Python package to validate the model')


def checked(path, shape):
    return {'name': 'images', 'shape': shape, 'dynamic': False}


on_jetson = pytest.mark.skipif(not Path('/etc/nv_tegra_release').is_file(),
                               reason='engine builds are refused off a Jetson')


@on_jetson
def test_engine_goes_through_the_runtime_cache_at_the_default_or_given_path(tmp_path, monkeypatch, capsys):
    model = tmp_path / 'person.onnx'
    model.write_bytes(b'onnx')
    cache = EngineCache()
    code, out, err = run_main(monkeypatch, capsys, cache, model, '--shape', 1, 3, 8, 8, '--engine',
                              checker=checked)
    assert code == 0 and 'Built' in out and 'building' in err
    assert cache.requests == [dict(model=model, precision='fp16', engine_path=None, force=False)]
    target = tmp_path / 'custom.engine'
    cache.built = False
    code, out, err = run_main(monkeypatch, capsys, cache, model, '--shape', 1, 3, 8, 8,
                              '--engine', target, '--precision', 'fp32', '--force',
                              '--trtexec', '/usr/src/tensorrt/bin/trtexec', checker=checked)
    assert code == 0 and 'Up to date, not rebuilt' in out and '--trtexec is ignored' in err
    assert cache.requests[-1] == dict(model=model, precision='fp32', engine_path=target, force=True)
    report = json.loads(out[out.index('{\n  "engine"'):out.rindex('}') + 1])
    assert report['engine'] == str(target) and report['built'] is False


@on_jetson
def test_missing_onnx_package_is_stated_and_only_blocks_validate_only_runs(tmp_path, monkeypatch, capsys):
    model = tmp_path / 'person.onnx'
    model.write_bytes(b'onnx')
    cache = EngineCache()
    code, out, err = run_main(monkeypatch, capsys, cache, model, '--shape', 1, 3, 8, 8, checker=no_onnx)
    assert code == 1 and 'install the onnx Python package' in err and not cache.requests
    code, out, err = run_main(monkeypatch, capsys, cache, model, '--shape', 1, 3, 8, 8, '--engine',
                              checker=no_onnx)
    assert code == 0 and 'skipped: onnx Python package not installed' in out
    assert len(cache.requests) == 1


@on_jetson
def test_build_failure_and_shape_mismatch_exit_nonzero_without_traceback(tmp_path, monkeypatch, capsys):
    model = tmp_path / 'person.onnx'
    model.write_bytes(b'onnx')
    code, out, err = run_main(monkeypatch, capsys, EngineCache(error=RuntimeError('TensorRT engine build failed')),
                              model, '--shape', 1, 3, 8, 8, '--engine', checker=checked)
    assert code == 1 and 'TensorRT engine build failed' in err and 'Traceback' not in err
    code, out, err = run_main(monkeypatch, capsys, EngineCache(shape=(1, 3, 16, 16)),
                              model, '--shape', 1, 3, 8, 8, '--engine', checker=checked)
    assert code == 1 and 'differs from --shape' in err
    code, out, err = run_main(monkeypatch, capsys, EngineCache(), tmp_path / 'absent.onnx',
                              '--shape', 1, 3, 8, 8, '--engine', checker=checked)
    assert code == 1 and 'model not found' in err


def test_engine_request_off_jetson_is_refused_before_any_build(tmp_path, monkeypatch, capsys):
    model = tmp_path / 'person.onnx'
    model.write_bytes(b'onnx')
    cache = EngineCache()
    code, out, err = run_main(monkeypatch, capsys, cache, model, '--shape', 1, 3, 8, 8, '--engine',
                              jetson=False, checker=checked)
    assert code == 1 and 'requires a Jetson' in err and not cache.requests

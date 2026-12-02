from types import SimpleNamespace

import numpy as np
import pytest

from track_fly.onnx_detector import OnnxPersonDetector, decode_person, preprocess


def test_letterbox_rgb_normalization_and_coordinate_restoration():
    image = np.zeros((2, 4, 3), dtype=np.uint8)
    image[..., 0] = 255
    tensor, geometry = preprocess(image, 8, 8)
    assert tensor.shape == (1, 3, 8, 8) and tensor.dtype == np.float32
    assert tensor[0, 0, 0, 0] == pytest.approx(114/255)
    assert tensor[0, 0, 2, 0] == 1 and tensor[0, 1, 2, 0] == 0
    output = np.array([[[4], [4], [4], [2], [.9], [.1]]], dtype=np.float32)
    detection, = decode_person(output, geometry, class_count=2)
    assert detection.box == pytest.approx((1., .5, 3., 1.5))
    assert detection.confidence == pytest.approx(.9)


def test_nms_class_winner_clipping_and_invalid_boxes():
    _, geometry = preprocess(np.zeros((8, 8, 3), dtype=np.uint8), 8, 8)
    # Two overlapping people, a non-person winner, and a zero-width box.
    output = np.array([[[2, 2, 6, 2, -1], [2, 2, 6, 2, 4],
                        [4, 4, 2, 0, 4], [4, 4, 2, 2, 4],
                        [.8, .7, .8, .8, .6], [.1, .2, .9, .1, .1]]], dtype=np.float32)
    result = decode_person(output, geometry, class_count=2)
    assert len(result) == 2
    assert result[0].box == pytest.approx((0., 0., 4., 4.))
    assert result[1].box == pytest.approx((0., 2., 1., 6.))


@pytest.mark.parametrize('value', [float('nan'), float('inf'), 1.1, -.1])
def test_malformed_scores_fail_closed(value):
    _, geometry = preprocess(np.zeros((8, 8, 3), dtype=np.uint8), 8, 8)
    output = np.array([[[4], [4], [2], [2], [value]]], dtype=np.float32)
    with pytest.raises(ValueError):
        decode_person(output, geometry, class_count=1)


def test_backend_uses_model_names_and_output_contract_without_runtime():
    class Session:
        def get_inputs(self):
            return [SimpleNamespace(name='images', type='tensor(float)', shape=[1, 3, 8, 8])]
        def get_outputs(self):
            return [SimpleNamespace(name='output')]
        def run(self, outputs, inputs):
            assert outputs == ['output'] and list(inputs) == ['images']
            assert inputs['images'].shape == (1, 3, 8, 8)
            return [np.array([[[4], [4], [2], [2], [.75]]], dtype=np.float32)]
    backend = OnnxPersonDetector(class_count=1, session=Session())
    detection, = backend.detect(np.zeros((8, 8, 3), dtype=np.uint8))
    assert detection.box == pytest.approx((3., 3., 5., 5.))


def test_wrong_output_shape_and_config_are_rejected():
    _, geometry = preprocess(np.zeros((8, 8, 3), dtype=np.uint8), 8, 8)
    with pytest.raises(ValueError):
        decode_person(np.zeros((1, 1, 5), dtype=np.float32), geometry, class_count=1)
    with pytest.raises(ValueError):
        decode_person(np.zeros((1, 5, 0), dtype=np.float32), geometry, class_count=1, person_class=1)


def test_linear_resize_interpolates_rgb_and_uses_continuous_restoration_gain():
    pytest.importorskip('cv2')
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    image[1, 1, 0] = 255
    tensor, _ = preprocess(image, 3, 3, resize_mode='ultralytics_linear')
    assert tensor[0, 0, 1, 1] == pytest.approx(64/255)
    assert tensor[0, 1, 1, 1] == 0
    _, geometry = preprocess(np.zeros((3, 5, 3), np.uint8), 8, 8,
                              resize_mode='ultralytics_linear')
    assert geometry.scale_x == geometry.scale_y == 1.6
    assert geometry.top == 1 and geometry.left == 0
    with pytest.raises(ValueError):
        preprocess(image, 8, 8, resize_mode='unknown')


def reference_preprocess(rgb, width, height, resize_mode):
    """The pre-optimization implementation, kept as the bit-exact oracle."""
    src_h, src_w = rgb.shape[:2]
    scale = min(width/src_w, height/src_h)
    dst_w = max(1, min(width, round(src_w*scale)))
    dst_h = max(1, min(height, round(src_h*scale)))
    left, top = (width-dst_w)//2, (height-dst_h)//2
    padded = np.full((height, width, 3), 114, dtype=np.uint8)
    if resize_mode == 'nearest':
        xi = np.minimum((np.arange(dst_w)*src_w//dst_w), src_w-1)
        yi = np.minimum((np.arange(dst_h)*src_h//dst_h), src_h-1)
        resized = rgb[yi[:, None], xi]
        scale_x, scale_y = dst_w/src_w, dst_h/src_h
    else:
        import cv2
        resized = cv2.resize(rgb, (dst_w, dst_h), interpolation=cv2.INTER_LINEAR)
        scale_x = scale_y = scale
    padded[top:top+dst_h, left:left+dst_w] = resized
    tensor = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32) / np.float32(255.)
    return tensor, (src_w, src_h, scale_x, scale_y, left, top)


def reference_decode(output, geometry, *, class_count, person_class=0, confidence=.5,
                     iou_threshold=.45, max_detections=100, max_candidates=3000):
    """The pre-optimization decoder: all-class argmax over every anchor first."""
    predictions = output[0].T
    scores = predictions[:, 4:]
    selected = np.flatnonzero((np.argmax(scores, axis=1) == person_class) &
                              (scores[:, person_class] >= confidence))
    selected = selected[np.argsort(-scores[selected, person_class], kind='stable')][:max_candidates]
    boxes = []
    for idx in selected:
        cx, cy, w, h = map(float, predictions[idx, :4])
        if w <= 0 or h <= 0:
            continue
        x1 = max(0., min(geometry.width, (cx-w/2-geometry.left)/geometry.scale_x))
        y1 = max(0., min(geometry.height, (cy-h/2-geometry.top)/geometry.scale_y))
        x2 = max(0., min(geometry.width, (cx+w/2-geometry.left)/geometry.scale_x))
        y2 = max(0., min(geometry.height, (cy+h/2-geometry.top)/geometry.scale_y))
        if x1 >= x2 or y1 >= y2:
            continue
        area = (x2-x1)*(y2-y1)
        if all(max(0., min(x2, o[2])-max(x1, o[0])) * max(0., min(y2, o[3])-max(y1, o[1])) /
               (area+a-max(0., min(x2, o[2])-max(x1, o[0])) * max(0., min(y2, o[3])-max(y1, o[1])))
               <= iou_threshold for o, _, a in boxes):
            boxes.append(((x1, y1, x2, y2), float(scores[idx, person_class]), area))
            if len(boxes) == max_detections:
                break
    return [(box, score) for box, score, _ in boxes]


@pytest.mark.parametrize('mode', ['nearest', 'ultralytics_linear'])
@pytest.mark.parametrize('size', [(480, 640), (720, 1280), (240, 424), (640, 640), (33, 7), (5, 900)])
def test_preprocess_is_bit_identical_to_the_original_implementation(mode, size):
    if mode == 'ultralytics_linear':
        pytest.importorskip('cv2')
    rng = np.random.default_rng(size[0] * 4099 + size[1])
    image = rng.integers(0, 256, (*size, 3), dtype=np.uint8)
    expected, expected_geometry = reference_preprocess(image, 640, 640, mode)
    tensor, geometry = preprocess(image, 640, 640, resize_mode=mode)
    assert tensor.dtype == np.float32 and tensor.flags.c_contiguous
    assert np.array_equal(tensor, expected)
    assert (geometry.width, geometry.height, geometry.scale_x, geometry.scale_y,
            geometry.left, geometry.top) == expected_geometry
    buffer = np.full((1, 3, 640, 640), -1, dtype=np.float32)
    reused, _ = preprocess(image, 640, 640, resize_mode=mode, out=buffer)
    assert reused is buffer and np.array_equal(buffer, expected)
    # Non-square network input, and a read-only source frame as the worker passes.
    image.setflags(write=False)
    assert np.array_equal(preprocess(image, 96, 64, resize_mode=mode)[0],
                          reference_preprocess(image, 96, 64, mode)[0])


def test_preprocess_matches_original_without_opencv(monkeypatch):
    import track_fly.onnx_detector as module
    image = np.random.default_rng(3).integers(0, 256, (30, 50, 3), dtype=np.uint8)
    monkeypatch.setattr(module, 'cv2', None)
    assert np.array_equal(preprocess(image, 64, 64)[0], reference_preprocess(image, 64, 64, 'nearest')[0])
    with pytest.raises(RuntimeError, match='OpenCV'):
        preprocess(image, 64, 64, resize_mode='ultralytics_linear')


@pytest.mark.parametrize('bad', [np.zeros((1, 3, 8, 8), np.float64), np.zeros((1, 3, 8, 9), np.float32),
                                 np.zeros((1, 3, 16, 8), np.float32)[:, :, ::2], [0.]])
def test_preprocess_rejects_unsuitable_output_buffer(bad):
    with pytest.raises(ValueError, match='output buffer'):
        preprocess(np.zeros((8, 8, 3), np.uint8), 8, 8, out=bad)


@pytest.mark.parametrize('seed', range(6))
def test_person_first_decode_matches_all_class_argmax_reference(seed):
    rng = np.random.default_rng(seed)
    classes, anchors = 5, 400
    output = np.empty((1, 4+classes, anchors), dtype=np.float32)
    output[0, :2] = rng.uniform(0, 64, (2, anchors))
    output[0, 2:4] = rng.uniform(-2, 30, (2, anchors))  # some non-positive sizes
    # Quantized scores produce exact ties between person and other classes, on
    # both sides of the person index, and duplicate person scores for the sort.
    output[0, 4:] = rng.integers(0, 6, (classes, anchors)) / 5
    _, geometry = preprocess(np.zeros((48, 64, 3), dtype=np.uint8), 64, 64)
    for person_class in (0, 2, 4):
        for options in (dict(confidence=.4), dict(confidence=0., max_detections=7, max_candidates=9),
                        dict(confidence=.6, iou_threshold=.9), dict(confidence=1.)):
            options = dict(class_count=classes, person_class=person_class, **options)
            result = decode_person(output, geometry, **options)
            assert [(d.box, d.confidence) for d in result] == reference_decode(output, geometry, **options)
    assert decode_person(output, geometry, class_count=classes, confidence=.4)  # not vacuous


def test_non_person_winner_and_tie_with_lower_class_are_not_people():
    _, geometry = preprocess(np.zeros((8, 8, 3), dtype=np.uint8), 8, 8)
    columns = [(4, 4, 2, 2, .9, .7, .1),   # another class wins
               (4, 4, 2, 2, .7, .7, .1),   # tie: the lower index (class 0) wins
               (4, 4, 2, 2, .1, .7, .7),   # tie: person (class 1) is the lower index
               (4, 4, 2, 2, .1, .6, .2)]   # person wins outright
    for column, expected in zip(columns, (0, 0, 1, 1)):
        output = np.array(column, dtype=np.float32).reshape(1, 7, 1)
        assert len(decode_person(output, geometry, class_count=3, person_class=1)) == expected


def test_float_rounding_outside_unit_interval_is_tolerated_but_not_more():
    _, geometry = preprocess(np.zeros((8, 8, 3), dtype=np.uint8), 8, 8)
    # ONNX Runtime's aarch64 CPU sigmoid returns -2**-23 for very negative logits.
    output = np.array([[[4, 4], [4, 4], [2, 2], [2, 2], [1 + 5e-7, -2.**-23], [-2.**-23, 0]]],
                      dtype=np.float32)
    detection, = decode_person(output, geometry, class_count=2)
    assert detection.confidence == 1.
    for value in (-1e-5, 1 + 1e-5):
        for row, column in ((4, 0), (5, 1)):
            broken = output.copy()
            broken[0, row, column] = value
            with pytest.raises(ValueError, match='probabilities'):
                decode_person(broken, geometry, class_count=2)


@pytest.mark.parametrize('value', [float('nan'), float('inf'), -float('inf'), 2., -1.])
@pytest.mark.parametrize('position', [(4, 0), (9, 63), (83, 8399), (40, 4001)])
def test_bad_score_of_any_class_and_anchor_fails_closed(value, position):
    _, geometry = preprocess(np.zeros((8, 8, 3), dtype=np.uint8), 8, 8)
    output = np.zeros((1, 84, 8400), dtype=np.float32)
    output[0, position[0], position[1]] = value
    with pytest.raises(ValueError):
        decode_person(output, geometry, class_count=80)
    output[0, position[0], position[1]] = 0
    output[0, 2, 17] = value  # geometry rows must be finite as well
    if not np.isfinite(value):
        with pytest.raises(ValueError):
            decode_person(output, geometry, class_count=80)


def test_score_validation_without_opencv(monkeypatch):
    import track_fly.onnx_detector as module
    monkeypatch.setattr(module, 'cv2', None)
    _, geometry = preprocess(np.zeros((8, 8, 3), dtype=np.uint8), 8, 8)
    output = np.array([[[4], [4], [2], [2], [.75], [.2]]], dtype=np.float32)
    assert len(decode_person(output, geometry, class_count=2)) == 1
    for value in (float('nan'), 1.5):
        output[0, 5, 0] = value
        with pytest.raises(ValueError):
            decode_person(output, geometry, class_count=2)


class FakeSession:
    def __init__(self, providers=('CPUExecutionProvider',)):
        self.providers = list(providers)
        self.runs = 0

    def get_inputs(self):
        return [SimpleNamespace(name='images', type='tensor(float)', shape=[1, 3, 8, 8])]

    def get_outputs(self):
        return [SimpleNamespace(name='output')]

    def get_providers(self):
        return self.providers

    def run(self, outputs, inputs):
        self.runs += 1
        return [np.array([[[4], [4], [2], [2], [.75]]], dtype=np.float32)]


def fake_onnxruntime(monkeypatch, active_providers):
    """Install a stand-in `onnxruntime` module that records session creation."""
    import sys
    calls = []

    class SessionOptions:
        intra_op_num_threads = 0

    def inference_session(path, sess_options=None, providers=None, provider_options=None):
        calls.append(SimpleNamespace(path=path, options=sess_options, providers=providers,
                                     provider_options=provider_options))
        return FakeSession(active_providers)

    monkeypatch.setitem(sys.modules, 'onnxruntime', SimpleNamespace(
        SessionOptions=SessionOptions, InferenceSession=inference_session))
    return calls


def test_cpu_threads_are_capped_by_default_and_configurable(monkeypatch):
    from track_fly.onnx_detector import DEFAULT_CPU_THREADS
    calls = fake_onnxruntime(monkeypatch, ['CPUExecutionProvider'])
    OnnxPersonDetector('model.onnx', class_count=1)
    OnnxPersonDetector('model.onnx', class_count=1, intra_op_threads=2)
    assert 1 <= DEFAULT_CPU_THREADS <= 6
    assert [c.options.intra_op_num_threads for c in calls] == [DEFAULT_CPU_THREADS, 2]
    assert calls[0].providers == ['CPUExecutionProvider'] and calls[0].provider_options is None
    own = SimpleNamespace(intra_op_num_threads=7)
    OnnxPersonDetector('model.onnx', class_count=1, session_options=own)
    assert calls[-1].options is own and own.intra_op_num_threads == 7
    for bad in (-1, 1.5, True, None):
        with pytest.raises(ValueError, match='thread'):
            OnnxPersonDetector('model.onnx', class_count=1, intra_op_threads=bad)


def test_gpu_provider_options_reach_the_session(monkeypatch, tmp_path):
    from track_fly.onnx_detector import gpu_provider_options
    cache = tmp_path / 'cache'
    options = gpu_provider_options('TensorrtExecutionProvider', cache_dir=cache)
    assert options == {'trt_fp16_enable': True, 'trt_engine_cache_enable': True,
                       'trt_engine_cache_path': str(cache)}
    assert cache.is_dir()
    assert not gpu_provider_options('TensorrtExecutionProvider', precision='fp32',
                                    cache_dir=cache)['trt_fp16_enable']
    assert gpu_provider_options('CUDAExecutionProvider') == {}
    assert gpu_provider_options('CPUExecutionProvider') == {}
    with pytest.raises(ValueError, match='cache'):
        gpu_provider_options('TensorrtExecutionProvider')
    with pytest.raises(ValueError, match='precision'):
        gpu_provider_options('CUDAExecutionProvider', precision='int8')
    calls = fake_onnxruntime(monkeypatch, ['TensorrtExecutionProvider', 'CPUExecutionProvider'])
    OnnxPersonDetector('model.onnx', class_count=1, providers=('TensorrtExecutionProvider',),
                       provider_options=[options])
    assert calls[0].providers == ['TensorrtExecutionProvider']
    assert calls[0].provider_options == [options]
    for bad in ([options, options], options, ['fp16']):
        with pytest.raises(ValueError, match='provider options'):
            OnnxPersonDetector('model.onnx', class_count=1, providers=('TensorrtExecutionProvider',),
                               provider_options=bad)


def test_unavailable_provider_raises_instead_of_falling_back(monkeypatch):
    # ONNX Runtime itself degrades to CPU with a warning; the detector must not.
    fake_onnxruntime(monkeypatch, ['CPUExecutionProvider'])
    with pytest.raises(RuntimeError, match='CUDAExecutionProvider'):
        OnnxPersonDetector('model.onnx', class_count=1, providers=('CUDAExecutionProvider',))


def test_stage_times_are_recorded_and_input_tensor_is_reused():
    session = FakeSession()
    backend = OnnxPersonDetector(class_count=1, session=session)
    assert backend.last_stage_ms is None
    first = backend.detect(np.zeros((8, 8, 3), dtype=np.uint8))
    second = backend.detect(np.full((8, 8, 3), 255, dtype=np.uint8))
    assert first == second and session.runs == 2
    stages = backend.last_stage_ms
    assert set(stages) == {'preprocess', 'inference', 'decode', 'end_to_end'}
    assert all(value >= 0 for value in stages.values())
    assert stages['end_to_end'] == pytest.approx(
        stages['preprocess'] + stages['inference'] + stages['decode'])
    assert backend.close() is True

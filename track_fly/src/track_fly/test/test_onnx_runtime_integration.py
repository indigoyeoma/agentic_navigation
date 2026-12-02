"""Real CPU ONNX Runtime on a generated input-dependent graph, not a detector model."""
import numpy as np
import pytest

from track_fly.onnx_detector import OnnxPersonDetector


def test_runtime_graph_uses_image_values_and_detector_postprocessing(tmp_path):
    onnx = pytest.importorskip('onnx')
    pytest.importorskip('onnxruntime')
    from onnx import TensorProto, helper, numpy_helper
    # A deterministic test graph, not a learned model: confidence is the
    # mean normalized image intensity; overlapping boxes exercise real NMS.
    graph = helper.make_graph(
        [helper.make_node('ReduceMean', ['images'], ['mean4'], keepdims=1),
         helper.make_node('Reshape', ['mean4', 'score_shape'], ['score']),
         helper.make_node('Concat', ['score', 'score'], ['scores'], axis=2),
         helper.make_node('Concat', ['boxes', 'scores'], ['predictions'], axis=1)],
        'test_person_tensor',
        [helper.make_tensor_value_info('images', TensorProto.FLOAT, [1, 3, 8, 8])],
        [helper.make_tensor_value_info('predictions', TensorProto.FLOAT, [1, 5, 2])],
        initializer=[
            numpy_helper.from_array(np.array([1, 1, 1], dtype=np.int64), 'score_shape'),
            numpy_helper.from_array(np.array([[[4, 4], [4, 4], [4, 4], [4, 4]]], dtype=np.float32), 'boxes'),
        ])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)], ir_version=8)
    onnx.checker.check_model(model)
    path = tmp_path / 'synthetic.onnx'
    onnx.save(model, path)

    detector = OnnxPersonDetector(str(path), class_count=1, confidence=.5,
                                  providers=('CPUExecutionProvider',))
    assert detector.detect(np.zeros((8, 8, 3), dtype=np.uint8)) == []
    red = np.zeros((8, 8, 3), dtype=np.uint8)
    red[:, :, 0] = 255
    assert detector.detect(red) == []
    detections = detector.detect(np.full((8, 8, 3), 255, dtype=np.uint8))
    assert len(detections) == 1
    assert detections[0].box == pytest.approx((2., 2., 6., 6.))
    assert detections[0].confidence == pytest.approx(1.)

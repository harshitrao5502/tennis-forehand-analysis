import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
pytest.importorskip("rtmlib")
from onnx import TensorProto, helper, numpy_helper

from tennis_fh.pose.rtmpose_backend import RTMPoseBackend


def _simcc_standin(path, w=192, h=256, k=26, peak_x=192, peak_y=256):
    sx = np.zeros((1, k, 2 * w), np.float32)
    sy = np.zeros((1, k, 2 * h), np.float32)
    sx[:, :, peak_x] = 0.8
    sy[:, :, peak_y] = 0.8
    inp = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, h, w])
    ox = helper.make_tensor_value_info("simcc_x", TensorProto.FLOAT, [1, k, 2 * w])
    oy = helper.make_tensor_value_info("simcc_y", TensorProto.FLOAT, [1, k, 2 * h])
    zero = numpy_helper.from_array(np.zeros((1,), np.float32), "zero")
    nodes = [
        helper.make_node("ReduceMean", ["input"], ["m"], keepdims=0),
        helper.make_node("Mul", ["m", "zero"], ["z"]),
        helper.make_node("Constant", [], ["cx"], value=numpy_helper.from_array(sx)),
        helper.make_node("Constant", [], ["cy"], value=numpy_helper.from_array(sy)),
        helper.make_node("Add", ["cx", "z"], ["simcc_x"]),
        helper.make_node("Add", ["cy", "z"], ["simcc_y"]),
    ]
    g = helper.make_graph(nodes, "simcc_standin", [inp], [ox, oy], initializer=[zero])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.save(m, path)


def test_rtmpose_mapping_to_frame_pixels(tmp_path):
    p = tmp_path / "standin.onnx"
    _simcc_standin(str(p))
    be = RTMPoseBackend(str(p))
    frame = np.zeros((1440, 2560, 3), np.uint8)
    box = [1150, 950, 1330, 1300]
    k, s = be.estimate(frame, box)
    assert k.shape == (26, 2) and s.shape == (26,)
    assert np.allclose(k, [[1240, 1125]] * 26, atol=2)
    assert np.allclose(s, 0.8, atol=1e-5)
    meta = be.metadata()
    assert meta["keypoint_set"] == "halpe26" and meta["onnx_sha256"]


def test_rtmpose_rejects_wrong_keypoint_count(tmp_path):
    p = tmp_path / "standin17.onnx"
    _simcc_standin(str(p), k=17)
    with pytest.raises(ValueError):
        RTMPoseBackend(str(p))

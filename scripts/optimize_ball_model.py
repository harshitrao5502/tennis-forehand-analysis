"""Create an optional CPU INT8 copy; keep the original float model intact."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.calibrate import CalibraterBase

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tennis_fh.ball.tracknet import TrackNetBallDetector


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    source, target = root / 'models/tracknet_tennis.onnx', root / 'models/tracknet_tennis_int8.onnx'
    if target.exists():
        print('CPU ball model already exists.')
        return
    cap = cv2.VideoCapture(args.video)
    count, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    inputs = []
    try:
        for time in [0, 20, 90, 180]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(max(0, count - 3), round(time * fps)))
            frames = [cap.read()[1] for _ in range(3)]
            if all(f is not None for f in frames):
                inputs.append({'input': TrackNetBallDetector.prepare(frames)})
    finally:
        cap.release()
    if not inputs:
        raise ValueError('No calibration frames could be decoded.')

    class Reader(CalibrationDataReader):
        def __init__(self): self.rows = iter(inputs)
        def get_next(self): return next(self.rows, None)

    def bounded_session(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        self.infer_session = ort.InferenceSession(self.augmented_model_path, sess_options=options, providers=['CPUExecutionProvider'])
    original = CalibraterBase.create_inference_session
    CalibraterBase.create_inference_session = bounded_session
    try:
        quantize_static(source, target, Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                        activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                        op_types_to_quantize=['Conv'], calibration_providers=['CPUExecutionProvider'])
    finally:
        CalibraterBase.create_inference_session = original
    metadata = json.loads(source.with_suffix('.json').read_text())
    metadata.update(name='TrackNet tennis V1, CPU INT8 local export',
                    sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                    quantization='Static per-channel QDQ INT8 convolutions; four unlabelled calibration sequences. No accuracy claim follows from calibration.')
    target.with_suffix('.json').write_text(json.dumps(metadata, indent=2))
    print('Created CPU ball model:', target.name)


if __name__ == '__main__':
    main()

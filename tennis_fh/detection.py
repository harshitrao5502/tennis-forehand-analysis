import cv2
import numpy as np
import onnxruntime as ort


class YoloxPersonDetector:
    def __init__(self, model_path, input_size=640, score_threshold=0.3, nms_threshold=0.45, min_box_height_px=0, tiles=None, providers=None, session=None):
        self.model_path = str(model_path)
        self.input_size = int(input_size)
        self.score_threshold = float(score_threshold)
        self.nms_threshold = float(nms_threshold)
        self.min_box_height_px = float(min_box_height_px)
        self.tiles = tiles
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = session if session is not None else ort.InferenceSession(self.model_path, sess_options=options, providers=providers or ["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        out_shape = self.session.get_outputs()[0].shape
        self.num_classes = int(out_shape[-1]) - 5
        self._grids, self._strides = self._make_grids()

    def _make_grids(self):
        grids, strides = [], []
        for s in (8, 16, 32):
            n = self.input_size // s
            xv, yv = np.meshgrid(np.arange(n), np.arange(n))
            grids.append(np.stack([xv, yv], 2).reshape(-1, 2))
            strides.append(np.full((n * n, 1), s))
        return np.concatenate(grids).astype(np.float32), np.concatenate(strides).astype(np.float32)

    def _detect_region(self, img):
        h, w = img.shape[:2]
        r = min(self.input_size / h, self.input_size / w)
        nh, nw = int(round(h * r)), int(round(w * r))
        padded = np.full((self.input_size, self.input_size, 3), 114, np.uint8)
        padded[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        blob = padded.transpose(2, 0, 1)[None].astype(np.float32)
        out = self.session.run(None, {self.input_name: blob})[0][0]
        xy = (out[:, :2] + self._grids) * self._strides
        wh = np.exp(out[:, 2:4]) * self._strides
        person_score = out[:, 4] * out[:, 5]
        boxes = np.concatenate([xy - wh / 2, xy + wh / 2], 1) / r
        keep = person_score >= self.score_threshold
        return boxes[keep], person_score[keep]

    def __call__(self, frame):
        regions = self.tiles or [[0, 0, frame.shape[1], frame.shape[0]]]
        all_boxes, all_scores = [], []
        for x0, y0, x1, y1 in regions:
            b, s = self._detect_region(frame[int(y0):int(y1), int(x0):int(x1)])
            b[:, [0, 2]] += x0
            b[:, [1, 3]] += y0
            all_boxes.append(b)
            all_scores.append(s)
        boxes = np.concatenate(all_boxes) if all_boxes else np.zeros((0, 4), np.float32)
        scores = np.concatenate(all_scores) if all_scores else np.zeros((0,), np.float32)
        if len(boxes) == 0:
            return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32)
        xywh = np.concatenate([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]], 1)
        idx = np.array(cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), self.score_threshold, self.nms_threshold)).reshape(-1)
        boxes, scores = boxes[idx], scores[idx]
        h, w = frame.shape[:2]
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w - 1)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h - 1)
        tall = (boxes[:, 3] - boxes[:, 1]) >= self.min_box_height_px
        return boxes[tall].astype(np.float32), scores[tall].astype(np.float32)

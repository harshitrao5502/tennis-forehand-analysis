import cv2
import numpy as np


def appearance_histogram(frame, box, h_bins=16, s_bins=8):
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    hgt = y1 - y0
    y0c, y1c = y0 + int(0.1 * hgt), y0 + int(0.6 * hgt)
    crop = frame[max(0, y0c):max(0, y1c), max(0, x0):max(0, x1)]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [h_bins, s_bins], [0, 180, 0, 256]).flatten()
    total = hist.sum()
    return (hist / total).astype(np.float32) if total > 0 else None


def similarity(a, b):
    if a is None or b is None:
        return None
    return float(1.0 - cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA))

import math

import numpy as np


def _starts(length, tile, overlap):
    if length <= tile:
        return [0]
    step = tile - overlap
    if step <= 0:
        raise ValueError("tile overlap must be smaller than the tile size")
    n = math.ceil((length - tile) / step) + 1
    starts = [min(i * step, length - tile) for i in range(n)]
    return sorted(set(starts))


def make_grid_tiles(width, height, tile=640, overlap=96):
    """Tiles [x0, y0, x1, y1] covering the whole frame; the last row/column is flush with the frame edge."""
    return [[x0, y0, min(x0 + tile, width), min(y0 + tile, height)]
            for y0 in _starts(height, tile, overlap) for x0 in _starts(width, tile, overlap)]


def letterbox_ratio(tile_w, tile_h, input_size):
    return min(input_size / tile_h, input_size / tile_w)


def tile_boxes_to_frame(boxes_input_px, ratio, tile_xyxy):
    """Map boxes from model-input pixels (letterboxed tile) back to original frame pixels."""
    b = np.asarray(boxes_input_px, np.float64).reshape(-1, 4) / ratio
    b[:, [0, 2]] += tile_xyxy[0]
    b[:, [1, 3]] += tile_xyxy[1]
    return b


def merge_duplicates(cands, distance_px):
    """Greedy merge of candidates whose centres are within distance_px (e.g. the same ball seen by two overlapping tiles).

    Keeps the highest-scoring candidate of each group and records how many raw candidates and which tiles it absorbed.
    """
    order = sorted(cands, key=lambda c: -c["score"])
    kept = []
    for c in order:
        for k in kept:
            if math.hypot(c["x"] - k["x"], c["y"] - k["y"]) <= distance_px:
                k["n_merged"] += 1
                for t in c.get("tiles", []):
                    if t not in k["tiles"]:
                        k["tiles"].append(t)
                break
        else:
            kept.append({**c, "n_merged": 1, "tiles": list(c.get("tiles", []))})
    return kept


def point_in_regions(x, y, regions):
    return any(r[0] <= x <= r[2] and r[1] <= y <= r[3] for r in regions)

"""Court-plane mapping and positional training zones.

Court dimensions follow the ITF court plan. Zone boundaries are configurable
training conventions, not tennis rules or automatic tactical judgements.
"""

import itertools
import math

import cv2
import numpy as np

COURT_LENGTH = 23.77
SINGLES_WIDTH = 8.23
DOUBLES_WIDTH = 10.97
NET_Y = COURT_LENGTH / 2
SERVICE_NEAR = NET_Y + 6.4
SERVICE_FAR = NET_Y - 6.4
ZONES = [
    {"id": "finish", "label": "FINISH", "start": NET_Y, "end": NET_Y + 3.2, "color": [95, 210, 90]},
    {"id": "attack", "label": "ATTACK", "start": NET_Y + 3.2, "end": SERVICE_NEAR, "color": [225, 145, 65]},
    {"id": "neutral", "label": "NEUTRAL", "start": SERVICE_NEAR, "end": COURT_LENGTH, "color": [80, 220, 230]},
    {"id": "defend", "label": "DEFEND", "start": COURT_LENGTH, "end": COURT_LENGTH + 6, "color": [70, 85, 225]},
]


def zone_at(x, y):
    if abs(x) > DOUBLES_WIDTH / 2 + 4:
        return "outside"
    for zone in ZONES:
        if zone["start"] <= y < zone["end"]:
            return zone["id"]
    return "far_side" if y < NET_Y else "outside"


def project(points, matrix):
    points = np.asarray(points, np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(points, np.asarray(matrix, np.float64)).reshape(-1, 2)


def court_segments():
    rows = []
    for x in [-DOUBLES_WIDTH / 2, -SINGLES_WIDTH / 2, SINGLES_WIDTH / 2, DOUBLES_WIDTH / 2]:
        rows.append([[x, 0], [x, COURT_LENGTH]])
    for y, half_width in [(0, DOUBLES_WIDTH / 2), (COURT_LENGTH, DOUBLES_WIDTH / 2),
                           (SERVICE_FAR, SINGLES_WIDTH / 2), (SERVICE_NEAR, SINGLES_WIDTH / 2)]:
        rows.append([[-half_width, y], [half_width, y]])
    rows.append([[0, SERVICE_FAR], [0, SERVICE_NEAR]])
    return rows


TEMPLATE_POINTS = np.concatenate([np.linspace(a, b, 30) for a, b in court_segments()]).astype(np.float32)


def white_lines(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    # Muted green/blue courts can be low-saturation and bright. Requiring a
    # local bright ridge prevents the entire playing surface counting as paint.
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    size = max(9, round(frame.shape[1] / 60)) | 1
    ridge = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((size, size), np.uint8))
    mask = cv2.inRange(hsv, (0, 0, 130), (180, 95, 255))
    mask[ridge < 10] = 0
    mask[:int(frame.shape[0] * .12)] = 0
    return mask


def mapping_score(world_to_image, mask):
    height, width = mask.shape
    points = project(TEMPLATE_POINTS, world_to_image)
    valid = np.isfinite(points).all(axis=1) & (points[:, 0] >= 2) & (points[:, 0] < width - 2) & (points[:, 1] >= height * .12) & (points[:, 1] < height - 2)
    if valid.sum() < 70:
        return 0.0
    coords = points[valid].astype(int)
    distance = cv2.distanceTransform(255 - mask, cv2.DIST_L2, 3)
    return float((distance[coords[:, 1], coords[:, 0]] <= max(2.5, width / 250)).mean())


def mapping_from_points(points, preset="full", frame_index=0):
    source = np.asarray(points, np.float32)
    if source.shape != (4, 2) or not np.isfinite(source).all():
        raise ValueError("Mark four finite court points.")
    if abs(cv2.contourArea(source)) < 100 or not cv2.isContourConvex(source.astype(np.int32)):
        raise ValueError("Court points must form a clear four-corner rectangle in the shown order.")
    half = SINGLES_WIDTH / 2
    presets = {
        "full": [[-half, COURT_LENGTH], [half, COURT_LENGTH], [half, 0], [-half, 0]],
        "far": [[-half, 0], [half, 0], [half, SERVICE_FAR], [-half, SERVICE_FAR]],
        "near": [[-half, SERVICE_NEAR], [half, SERVICE_NEAR], [half, COURT_LENGTH], [-half, COURT_LENGTH]],
        "right_service": [[0, SERVICE_NEAR], [half, SERVICE_NEAR], [half, SERVICE_FAR], [0, SERVICE_FAR]],
        "left_service": [[-half, SERVICE_NEAR], [0, SERVICE_NEAR], [0, SERVICE_FAR], [-half, SERVICE_FAR]],
    }
    if preset not in presets:
        raise ValueError("Choose a full, near, far, left-service or right-service rectangle.")
    matrix = cv2.getPerspectiveTransform(np.asarray(presets[preset], np.float32), source)
    if not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-10:
        raise ValueError("Those points do not define a usable court plane.")
    return {"world_to_image": matrix.tolist(), "source": "manual", "score": None, "frame_index": int(frame_index)}


def detect_court(frame):
    """Fit line hypotheses to the full ITF painted-line template; abstain if weak."""
    height, width = frame.shape[:2]
    mask = white_lines(frame)
    surface = detect_coloured_court(frame, mask)
    if surface is not None:
        return surface
    lines = cv2.HoughLinesP(mask, 1, np.pi / 720, threshold=max(24, width // 18),
                           minLineLength=max(30, width // 12), maxLineGap=max(8, width // 25))
    if lines is None:
        return None
    horizontal, left, right = [], [], []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        dx, dy = int(x2 - x1), int(y2 - y1)
        length = math.hypot(dx, dy)
        if abs(dx) > width * .18 and abs(dy) / max(1, abs(dx)) < .10:
            y = (y1 + y2) / 2
            if .13 * height <= y <= .95 * height and not any(abs(y - row[0]) < height * .015 for row in horizontal):
                horizontal.append((y, np.cross([x1, y1, 1], [x2, y2, 1]).astype(float), length))
        elif abs(dy) > height * .04 and abs(dx) / max(1, abs(dy)) < 2.5:
            line = np.cross([x1, y1, 1], [x2, y2, 1]).astype(float)
            bottom_x = -(line[1] * height * .75 + line[2]) / line[0] if abs(line[0]) > 1e-6 else width / 2
            rows = left if bottom_x < width / 2 else right
            if not any(abs(bottom_x - row[0]) < width * .025 for row in rows):
                rows.append((bottom_x, line, length))
    horizontal = sorted(horizontal, key=lambda row: -row[2])[:9]
    left, right = sorted(left, key=lambda row: -row[2])[:7], sorted(right, key=lambda row: -row[2])[:7]
    if len(horizontal) < 2 or not left or not right:
        return None
    distance = cv2.distanceTransform(255 - mask, cv2.DIST_L2, 3)

    def intersection(a, b):
        p = np.cross(a, b)
        return p[:2] / p[2] if abs(p[2]) > 1e-6 else None

    models = []
    for x0, x1, y0, y1, label in [
        (-DOUBLES_WIDTH / 2, DOUBLES_WIDTH / 2, 0, COURT_LENGTH, "full_doubles"),
        (-SINGLES_WIDTH / 2, SINGLES_WIDTH / 2, 0, COURT_LENGTH, "full_singles"),
    ]:
        models.append((np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]), label))
    best = None
    for top, bottom in itertools.combinations(sorted(horizontal, key=lambda row: row[0]), 2):
        if not height * .08 <= bottom[0] - top[0] <= height * .75:
            continue
        for l, r in itertools.product(left, right):
            corners = [intersection(top[1], l[1]), intersection(top[1], r[1]),
                       intersection(bottom[1], r[1]), intersection(bottom[1], l[1])]
            if any(p is None for p in corners):
                continue
            corners = np.float32(corners)
            # Automatic full-court calibration needs both baselines and both
            # sidelines inside the image. A cropped centre line can otherwise
            # masquerade as a sideline while white clothing supports the rest.
            if not ((corners[:, 0] >= width * .015).all() and (corners[:, 0] <= width * .985).all()
                    and (corners[:, 1] >= height * .12).all() and (corners[:, 1] <= height * .97).all()):
                continue
            far_width, near_width = corners[1, 0] - corners[0, 0], corners[2, 0] - corners[3, 0]
            if not width * .10 < far_width < width * 2.5 or not far_width * 1.01 < near_width < width * 5:
                continue
            for world, label in models:
                if label.startswith("full") and (far_width < width * .2 or abs((corners[0, 0] + corners[1, 0]) - (corners[2, 0] + corners[3, 0])) / 2 > width * .5):
                    continue
                matrix = cv2.getPerspectiveTransform(world, corners)
                points = project(TEMPLATE_POINTS, matrix)
                valid = np.isfinite(points).all(axis=1) & (points[:, 0] >= 2) & (points[:, 0] < width - 2) & (points[:, 1] >= height * .12) & (points[:, 1] < height - 2)
                if valid.sum() < 120:
                    continue
                coords = points[valid].astype(int)
                matches = np.zeros(len(points), bool)
                matches[valid] = distance[coords[:, 1], coords[:, 0]] < max(2.5, width / 250)
                line_support = [bool(valid[i:i + 30].sum() >= 12 and matches[i:i + 30].sum() / max(1, valid[i:i + 30].sum()) >= .7)
                                for i in range(0, len(points), 30)]
                # Cropped half-courts are ambiguous: service lines, baselines and
                # the net tape can otherwise fit several incompatible planes.
                if sum(line_support[:4]) < 4 or sum(line_support[4:8]) < 4 or not line_support[-1]:
                    continue
                score = float(matches[valid].mean()) * min(1.0, float(valid.sum()) / 150)
                if best is None or score > best["score"]:
                    best = {"world_to_image": matrix.tolist(), "score": score, "source": "auto_estimated", "hypothesis": label}
    if best and best["score"] >= .64:
        return best
    return _detect_partial_court(mask, horizontal, left + right)


def _detect_partial_court(mask, horizontal, vertical):
    """Fit a visible centre/side rectangle, verifying the remaining court lines.

    Court-level cameras often crop one baseline corner. The centre service
    axis plus one sideline can still establish a plane, but only when both
    baselines, both service lines and the visible sidelines agree with it.
    """
    h, w = mask.shape
    distance = cv2.distanceTransform(255 - mask, cv2.DIST_L2, 3)
    best = None
    models = []
    for x0, x1 in [(0, SINGLES_WIDTH / 2), (0, DOUBLES_WIDTH / 2),
                   (-SINGLES_WIDTH / 2, 0), (-DOUBLES_WIDTH / 2, 0)]:
        for y0, y1 in [(0, COURT_LENGTH), (SERVICE_NEAR, COURT_LENGTH)]:
            models.append(np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]))

    def intersect(a, b):
        p = np.cross(a, b)
        return p[:2] / p[2] if abs(p[2]) > 1e-6 else None

    for top, bottom in itertools.combinations(sorted(horizontal, key=lambda row: row[0]), 2):
        if bottom[0] - top[0] < h * .08:
            continue
        for left, right in itertools.combinations(sorted(vertical, key=lambda row: row[0]), 2):
            corners = [intersect(top[1], left[1]), intersect(top[1], right[1]),
                       intersect(bottom[1], right[1]), intersect(bottom[1], left[1])]
            if any(p is None for p in corners):
                continue
            corners = np.float32(corners)
            far_width, near_width = corners[1, 0] - corners[0, 0], corners[2, 0] - corners[3, 0]
            if not w * .08 < far_width < w or not far_width * 1.01 < near_width < w * 1.6:
                continue
            for world in models:
                matrix = cv2.getPerspectiveTransform(world, corners)
                outline = project([[-DOUBLES_WIDTH / 2, 0], [DOUBLES_WIDTH / 2, 0],
                                   [DOUBLES_WIDTH / 2, COURT_LENGTH], [-DOUBLES_WIDTH / 2, COURT_LENGTH]], matrix)
                if not np.isfinite(outline).all() or not ((outline[:, 0] > -w * .8).all() and (outline[:, 0] < w * 1.8).all()
                        and (outline[:, 1] > h * .12).all() and (outline[:, 1] < h * 1.15).all()):
                    continue
                points = project(TEMPLATE_POINTS, matrix)
                valid = np.isfinite(points).all(1) & (points[:, 0] >= 2) & (points[:, 0] < w - 2) & (points[:, 1] >= h * .12) & (points[:, 1] < h - 2)
                if valid.sum() < 160:
                    continue
                xy = points[valid].astype(int)
                matches = np.zeros(len(points), bool)
                matches[valid] = distance[xy[:, 1], xy[:, 0]] <= max(2.5, w / 250)
                counts = [int(valid[i:i + 30].sum()) for i in range(0, len(points), 30)]
                support = [matches[i:i + 30].sum() / max(1, counts[i // 30]) for i in range(0, len(points), 30)]
                if matches[valid].mean() >= .78 and min(support[5], support[7], support[8]) >= .7:
                    refined = _refine_surface_corners(corners, world, distance, partial=True)
                    matrix = cv2.getPerspectiveTransform(world, refined)
                    points = project(TEMPLATE_POINTS, matrix)
                    valid = np.isfinite(points).all(1) & (points[:, 0] >= 2) & (points[:, 0] < w - 2) & (points[:, 1] >= h * .12) & (points[:, 1] < h - 2)
                    if valid.sum() < 160:
                        continue
                    xy = points[valid].astype(int)
                    matches = np.zeros(len(points), bool)
                    matches[valid] = distance[xy[:, 1], xy[:, 0]] <= max(2.5, w / 250)
                    counts = [int(valid[i:i + 30].sum()) for i in range(0, len(points), 30)]
                    support = [matches[i:i + 30].sum() / max(1, counts[i // 30]) for i in range(0, len(points), 30)]
                # Missing painted boundaries may be outside the image, but
                # every sufficiently visible boundary must actually be paint.
                if sum(c >= 8 for c in counts[:4]) < 2 or any(support[i] < .65 for i in range(4) if counts[i] >= 8):
                    continue
                # The net can obscure the foreshortened far lines. Strong
                # near-baseline/service/centre evidence is still required.
                if any(counts[i] < 10 for i in range(4, 9)) or support[4] < .45 or support[6] < .4 or min(support[5], support[7]) < .75 or support[8] < .8:
                    continue
                score = float(matches[valid].mean())
                if score >= .85 and (best is None or score > best["score"]):
                    best = {"world_to_image": matrix.tolist(), "source": "auto_estimated", "score": score,
                            "hypothesis": "partial_court_verified_lines"}
    return best


def _refine_surface_corners(corners, world, distance, partial=False):
    """Align a colour-boundary hypothesis to nearby painted ridges.

    Anti-aliasing, shadows and compressed white paint can inset a segmented
    surface by several pixels. A bounded local search corrects that inset;
    the complete line-support checks still decide whether the fit is usable.
    """
    initial = corners.copy()
    h, w = distance.shape
    bound = max(6, w * .02)

    def cost(candidate):
        if np.max(np.abs(candidate - initial)) > bound:
            return float("inf")
        points = project(TEMPLATE_POINTS, cv2.getPerspectiveTransform(world, candidate))
        xy = np.rint(points).astype(int)
        valid = (xy[:, 0] >= 2) & (xy[:, 0] < w - 2) & (xy[:, 1] >= 2) & (xy[:, 1] < h - 2)
        if valid.sum() < 160 or not partial and not valid.all():
            return float("inf")
        return float(np.minimum(distance[xy[valid, 1], xy[valid, 0]], 8).mean())

    value = cost(corners)
    for step in [4, 2, 1]:
        for _ in range(2):
            improved = False
            for axis in [1, 0]:
                for index in range(4):
                    for delta in [-step, step]:
                        candidate = corners.copy()
                        candidate[index, axis] += delta
                        candidate_cost = cost(candidate)
                        if candidate_cost < value:
                            corners, value, improved = candidate, candidate_cost, True
            if not improved:
                break
    return corners


def detect_coloured_court(frame, paint=None):
    """Use court-surface boundaries as hypotheses, verified by painted lines.

    Wide broadcasts often have an occluded centre service line and a net over
    the floor. Surface shape provides a better hypothesis than that net tape.
    Colour alone never establishes a court or an identity.
    """
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    paint = white_lines(frame) if paint is None else paint
    distance = cv2.distanceTransform(255 - paint, cv2.DIST_L2, 3)
    best = None
    for lower, upper in [((35, 18, 45), (100, 255, 255)), ((90, 20, 40), (145, 255, 255)), ((0, 45, 50), (30, 255, 255))]:
        surface = cv2.inRange(hsv, lower, upper)
        surface[:int(h * .15)] = 0
        surface = cv2.morphologyEx(surface, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        contours, _ = cv2.findContours(surface, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:4]:
            if not .05 <= cv2.contourArea(contour) / (h * w) <= .8:
                continue
            hull = cv2.convexHull(contour)
            polygon = cv2.approxPolyDP(hull, .025 * cv2.arcLength(hull, True), True).reshape(-1, 2)
            if len(polygon) != 4:
                continue
            ordered = polygon[np.argsort(polygon[:, 1])]
            top, bottom = ordered[:2], ordered[2:]
            top, bottom = top[np.argsort(top[:, 0])], bottom[np.argsort(bottom[:, 0])]
            corners = np.float32([top[0], top[1], bottom[1], bottom[0]])
            far_width, near_width = top[1, 0] - top[0, 0], bottom[1, 0] - bottom[0, 0]
            if not ((corners[:, 0] > w * .015).all() and (corners[:, 0] < w * .985).all() and
                    (corners[:, 1] > h * .12).all() and (corners[:, 1] < h * .97).all() and
                    far_width >= w * .12 and near_width >= far_width * 1.05 and
                    bottom[:, 1].mean() - top[:, 1].mean() >= h * .16):
                continue
            for half, label in [(DOUBLES_WIDTH / 2, "surface_doubles"), (SINGLES_WIDTH / 2, "surface_singles")]:
                world = np.float32([[-half, 0], [half, 0], [half, COURT_LENGTH], [-half, COURT_LENGTH]])
                matrix = cv2.getPerspectiveTransform(world, corners)
                points = project(TEMPLATE_POINTS, matrix)
                valid = np.isfinite(points).all(1) & (points[:, 0] >= 2) & (points[:, 0] < w - 2) & (points[:, 1] >= 2) & (points[:, 1] < h - 2)
                if valid.sum() < 230:
                    continue
                coords = points[valid].astype(int)
                matches = np.zeros(len(points), bool)
                matches[valid] = distance[coords[:, 1], coords[:, 0]] <= max(3, w / 210)
                supports = [matches[i:i + 30].sum() / max(1, valid[i:i + 30].sum()) for i in range(0, len(points), 30)]
                def supported(values):
                    return min(values[:4]) >= .55 and min(values[4:6]) >= .65 and min(values[6:8]) >= .5 and values[8] >= .35
                if not supported(supports):
                    if matches[valid].mean() < .70 or min(supports[:4]) < .5:
                        continue
                    refined = _refine_surface_corners(corners, world, distance)
                    matrix = cv2.getPerspectiveTransform(world, refined)
                    points = project(TEMPLATE_POINTS, matrix).astype(int)
                    if not ((points[:, 0] >= 2) & (points[:, 0] < w - 2) & (points[:, 1] >= 2) & (points[:, 1] < h - 2)).all():
                        continue
                    valid = np.ones(len(points), bool)
                    matches = distance[points[:, 1], points[:, 0]] <= max(3, w / 210)
                    supports = [matches[i:i + 30].mean() for i in range(0, len(points), 30)]
                    if not supported(supports):
                        continue
                score = float(matches[valid].mean())
                if score >= .75 and (best is None or score > best["score"]):
                    best = {"world_to_image": matrix.tolist(), "source": "auto_estimated", "score": score, "hypothesis": label}
    return best


def locate_person(box, mapping):
    """Approximate court-plane anchor from a person box, independent of pose."""
    if mapping is None:
        return None
    anchor = [(box[0] + box[2]) / 2, box[3]]
    try:
        point = project([anchor], np.linalg.inv(mapping["world_to_image"]))[0]
    except np.linalg.LinAlgError:
        return None
    if not np.isfinite(point).all() or abs(point[0]) > 7.5 or not -7 <= point[1] <= COURT_LENGTH + 7:
        return None
    return [float(point[0]), float(point[1])]


class CourtTracker:
    """Propagate a mapping using image motion; refit or abstain after discontinuity."""
    def __init__(self, manual=None):
        self.mapping = None
        self.previous_gray = None
        self.points = None
        self.manual = manual
        self.last_fit = -10000
        self.segment = 0

    def update(self, frame, frame_index, fps, boxes=()):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mask = white_lines(frame)
        seeded = self.manual is not None and frame_index == self.manual["frame_index"]
        if seeded:
            self.mapping = dict(self.manual)
            self.segment += 1
            self.points = None
        elif self.mapping is not None and self.previous_gray is not None and self.points is not None and len(self.points) >= 8:
            moved, status, _ = cv2.calcOpticalFlowPyrLK(self.previous_gray, gray, self.points, None, winSize=(21, 21), maxLevel=3)
            good = status.reshape(-1).astype(bool) if status is not None else np.zeros(len(self.points), bool)
            before, after = self.points[good], moved[good] if moved is not None else []
            affine, inliers = cv2.estimateAffinePartial2D(before, after, method=cv2.RANSAC, ransacReprojThreshold=2.5) if len(before) >= 8 else (None, None)
            if affine is not None and inliers is not None and inliers.mean() >= .65:
                scale = math.hypot(affine[0, 0], affine[1, 0])
                if .92 <= scale <= 1.08:
                    matrix = np.vstack([affine, [0, 0, 1]]) @ np.asarray(self.mapping["world_to_image"])
                    score = mapping_score(matrix, mask)
                    if score >= .52:
                        self.mapping = {**self.mapping, "world_to_image": matrix.tolist(), "tracking_score": score}
                    else:
                        self.mapping = None
                else:
                    self.mapping = None
            else:
                self.mapping = None
        elif not seeded:
            self.mapping = None
        if not seeded and self.mapping is None:
            if frame_index - self.last_fit >= max(1, int(fps / 3)):
                fitted = detect_court(frame)
                self.last_fit = frame_index
                if fitted is not None:
                    if self.mapping is None:
                        self.segment += 1
                    self.mapping = fitted
        roi = mask.copy()
        for box in boxes:
            x0, y0, x1, y1 = map(int, box)
            cv2.rectangle(roi, (max(0, x0 - 6), max(0, y0 - 6)), (x1 + 6, y1 + 6), 0, -1)
        self.points = cv2.goodFeaturesToTrack(gray, maxCorners=100, qualityLevel=.01, minDistance=6, mask=roi)
        if self.points is not None:
            self.points = self.points.reshape(-1, 1, 2)
        self.previous_gray = gray
        if self.mapping is None:
            return None
        return {**self.mapping, "segment": self.segment}

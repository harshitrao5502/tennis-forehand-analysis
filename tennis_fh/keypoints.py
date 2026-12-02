HALPE26_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
    "head", "neck", "hip",
    "left_big_toe", "right_big_toe", "left_small_toe", "right_small_toe",
    "left_heel", "right_heel",
]

HALPE26_SKELETON = [
    [17, 18], [18, 19], [18, 5], [18, 6], [5, 7], [7, 9], [6, 8], [8, 10],
    [19, 11], [19, 12], [11, 13], [13, 15], [12, 14], [14, 16],
    [15, 20], [15, 22], [15, 24], [16, 21], [16, 23], [16, 25],
    [0, 1], [0, 2], [1, 3], [2, 4], [0, 18],
]

KEYPOINT_SETS = {"halpe26": {"names": HALPE26_NAMES, "skeleton": HALPE26_SKELETON}}

BODY_GROUPS = {
    "right_arm": ["right_shoulder", "right_elbow", "right_wrist"],
    "left_arm": ["left_shoulder", "left_elbow", "left_wrist"],
    "trunk": ["left_shoulder", "right_shoulder", "left_hip", "right_hip", "neck", "hip"],
    "legs": ["left_knee", "right_knee", "left_ankle", "right_ankle"],
    "feet": ["left_big_toe", "right_big_toe", "left_small_toe", "right_small_toe", "left_heel", "right_heel"],
    "head": ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "head"],
}

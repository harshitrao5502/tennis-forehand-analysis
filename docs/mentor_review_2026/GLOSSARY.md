# Glossary

Each term is explained in plain language, with how it applies to this project.

| Term | Plain-English meaning | In this project |
|---|---|---|
| **RTMPose** | A family of fast human pose models from OpenMMLab. Given a crop around a person, it outputs body keypoints. | RTMPose-m with the Halpe26 keypoint set, 26 points per frame including the feet. |
| **SimCC** | The way RTMPose locates keypoints: separate "which column?" and "which row?" classification for each keypoint, instead of a 2D heat map. | The pose "score" is the peak of these responses. It is not a probability and can exceed 1. |
| **Halpe26** | A keypoint convention with 26 body points: COCO's 17 plus head, neck, hip centre, and big toe, small toe and heel on each foot. | Foot points are used to reject yellow-shoe false detections. |
| **rtmlib** | A small library that runs RTMPose ONNX models without installing the full MMPose framework. | Version 0.0.16. |
| **YOLOX** | An object detector (Megvii, 2021) that predicts boxes and classes in one pass, without predefined "anchor" box shapes. | YOLOX-m (medium) is used for people (class 0) and for "sports ball" (class 32). |
| **ONNX** | A standard file format for trained neural networks, so they can run outside the framework they were trained in. | `yolox_m.onnx`; the RTMPose `.onnx` lives in the rtmlib cache. |
| **ONNX Runtime** | Microsoft's engine for running ONNX models on CPU or GPU ("execution providers"). | Version 1.31.0 with the CPU execution provider. |
| **Execution provider** | The hardware back end ONNX Runtime uses (CPU, CUDA, and so on). | CPU only. A GPU provider is not installed. |
| **COCO / COCO classes** | A large public image dataset with 80 everyday object classes, used to pretrain detectors. | Class 0 = person; class 32 = "sports ball" (any ball, not tennis-specific). |
| **Pretrained model** | A model trained by someone else on their data, used as-is. | Both models are pretrained. Nothing was trained or fine-tuned by us. |
| **Fine-tuning** | Further training of a pretrained model on your own labelled data. | Not done. A possible future step if the measured accuracy is too low. |
| **Bounding box** | A rectangle `[x0, y0, x1, y1]` around an object, in pixels. | Person boxes (target box about 234–399 px tall); ball boxes (about 11–32 px). |
| **Objectness** | The detector's estimate that *some* object is in a box, before deciding which class. | Score = objectness × class probability. |
| **Confidence score** | The model's internal strength of belief. It is **not** the same as accuracy and is often not a calibrated probability. | Yellow shoes reached 0.71 as "sports ball". |
| **Non-maximum suppression (NMS)** | Removing overlapping duplicate boxes for the same object, keeping the highest score. | IoU-based NMS within each tile (0.3) and for people (0.45). |
| **IoU (intersection over union)** | Overlap between two boxes: the shared area divided by the combined area (0 = none, 1 = identical). | Used in NMS and by the person tracker. |
| **Tiled inference** | Cutting a large image into smaller overlapping pieces and running the detector on each, so small objects aren't shrunk. | 15 tiles of 640×640 with 96 px overlap per 2560×1440 frame. |
| **Cross-tile merge** | Joining detections of the same object that appear in two overlapping tiles. | Candidates within 12 px are merged and the best score is kept. This is distance-based, not IoU NMS. |
| **Letterbox** | Resizing an image to fit a square input while keeping its aspect ratio, padding the rest. | The person detector letterboxes the full frame to 640×640. |
| **Keypoint** | A specific body landmark (for example the right wrist) given as x, y image coordinates. | 26 per frame in `pose_raw.json`. |
| **Pose confidence** | The score attached to each keypoint. | < 0.3 is labelled "missing" by QC (value kept); 0.3–0.5 is "low". |
| **Absent value** | Data that does not exist at all (null, NaN, no pose). This is different from a low score. | 0 absent keypoint values in run03. |
| **Object detection** | Finding objects in a *single* image. | YOLOX per frame. |
| **Object tracking** | Linking detections of the same object across frames into one identity or path. | IoU tracker for people; trajectory linker for the ball. |
| **Target selection** | Choosing which tracked person to analyse. | The "near" rule picked track 1; it still needs manual confirmation. |
| **Motion detection (frame differencing)** | Finding pixels that changed between consecutive frames. | Combined with a yellow-green colour mask to find ball-like moving blobs. |
| **HSV colour space** | Hue, saturation and value (brightness). It makes it easier to select "yellow-green" regardless of brightness. | Ball range H 30–60, S 60–255, V 140–255 (OpenCV units). |
| **Connected components** | Groups of touching pixels in a binary mask, each treated as one blob. | Blobs of 6–500 px area are kept as motion candidates. |
| **Raw detection / candidate** | Something a detector reported. It may or may not be the ball. | Stored in `ball_raw.json`. |
| **Trajectory linking** | Choosing one candidate per frame and connecting them into a path. | Greedy, with a 220 px per frame step gate. Stored in `ball_trajectory.json`. |
| **Segment** | A continuous piece of trajectory with no gap longer than the allowed limit. | 34 segments in ball02 (longest 69 frames). |
| **Interpolation** | Filling a gap by estimating values between known points. Here, a straight line. | Only gaps of ≤ 3 frames; such points are marked `interpolated` and were *not observed*. |
| **Step gate** | The maximum allowed movement between consecutive points, to stop the track jumping to a distant false positive. | 220 px per frame. |
| **False positive (FP)** | The detector reports something that isn't the target object. | Yellow shoes, the far player's shirt. |
| **False negative (FN)** | The detector misses the real object. | A blurred ball near the racket. |
| **Precision** | Of everything the detector reported, the fraction that was correct. | Not yet measured (needs labels). |
| **Recall** | Of all real balls, the fraction the detector found. | Not yet measured. |
| **Coverage** | How often a detector reports *anything*. This is not accuracy. | YOLOX 79.2% of frames; motion 83.1%. |
| **Localisation error** | Distance in pixels between the predicted and true position. | Planned metric; tolerance about 8 px. |
| **Ground truth** | Trusted reference labels, usually made by humans, used to measure accuracy. | None exist yet. |
| **Event detection** | Finding *when* something happens, such as a stroke or contact. | Only candidate hit intervals (rule-based), not confirmed events. |
| **Candidate hit interval** | A frame range [a, b] where the ball changes direction or disappears near the wrist. A proposal for review. | 17 in ball02; `contact_frame` is always `null`. |
| **Contact bracket** | A human-labelled pair of frames: last before and first after racket-ball contact. | Planned label type. |
| **Frame rate / fps** | Images per second. At 30 fps, frames are 33 ms apart. | Too coarse to capture millisecond-long contact. |
| **Motion blur** | Smearing of fast objects within one frame's exposure. | Makes the ball a faint streak near contact. |
| **Train/validation/test split** | Dividing labelled data into data to learn from, data to tune on, and data held back for the final, honest measurement. | Plan: split by clip or rally, never by frame. |
| **Overfitting** | A model or tuned thresholds that work on the data used to build them but not on new data. | A risk because thresholds were tuned by eye on this one clip. |
| **Data leakage** | Test information sneaking into training, for example neighbouring frames in both splits. This inflates scores. | Avoid it by clip-level splits. |
| **Inter-annotator agreement** | How consistently two people label the same thing (pixel distance, Cohen's kappa). | Planned on about 20% of frames. |
| **Cohen's kappa** | An agreement score for categories that corrects for chance agreement (1 = perfect, 0 = chance). | For the visibility labels. |
| **PCK** | "Percentage of correct keypoints": the share of predicted keypoints within a set distance of the label. | Proposed for checking wrists. |
| **SHA-256 / hash** | A fingerprint of a file. If one bit changes, the hash changes. | Proves which video and model produced each output, and that inputs weren't modified. |
| **Manifest** | A file listing what was produced, from which inputs, with checks. | `video_review/manifest.json`. |
| **QC (quality control)** | Automatic checks and flags on outputs. | `qc_report.json`: scoreboard overlap, low-confidence joints, usable segments. |
| **Usable segment** | A frame range with no blocking QC flag, at least 10 frames long. | 0–195, 239–710, 761–835. |
| **Broadcast graphic occlusion** | A TV overlay, such as the scoreboard, covering part of the player. | 69 frames; max 8.8% of the target box. |
| **H.264 / MPEG-4 Part 2 (mp4v)** | Video compression formats. H.264 plays almost everywhere; mp4v may not play in browsers. | Review videos use H.264 (Windows Media Foundation); the pose overlay uses mp4v. |
| **ffmpeg / ffprobe** | Standard command-line video tools. | Not installed locally, so some video metadata is `null`. |
| **Determinism** | Same inputs giving the same outputs. | ball01 and ball02 detections are identical on the 253 shared frames. |
| **AGPL** | A strong copyleft licence that can force you to release your code. | Avoided; for example, Ultralytics YOLO is not used. |
| **Apache-2.0 / MIT / BSD** | Permissive open-source licences. | The licences of the libraries and model code used. |

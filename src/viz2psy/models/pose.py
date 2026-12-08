"""Where people are in depth, which way they face, and how the closest pair is arranged.

Person detection (RT-DETR), 17 COCO body keypoints (ViTPose+) and metric depth
(Depth Anything V2 Small, indoor) give each person a position on the ground
plane, in metres from the camera, and a facing direction. The columns are
geometry on those two quantities, after the finding that 3D position and facing
carry social-interaction judgements that 2D keypoints do not (Qin & Isik, 2025).

People. RT-DETR boxes of class person at score >= ``PERSON_SCORE``, at least
``MIN_HEIGHT`` of the picture's height (a floor that does not move with
resolution), largest first; a box overlapping a larger one by IoU >
``DUPLICATE_IOU`` is the same person. Geometry uses the ``MAX_PEOPLE`` largest;
``pose_count`` counts them all.

Position. Depth is the median of the metric depth map at a person's visible
shoulders and hips (at all visible keypoints when none of those is). The
sideways coordinate needs a focal length, which a film frame does not carry:
``FOCAL`` x picture height is assumed, the camera the depth model was trained
on. Height is ignored.

Facing. A rigid upper body (nose, eyes, ears, shoulders, hips) is turned about
the vertical in ``YAW_STEP`` degree steps and matched to the visible keypoints
by weighted least squares; the best match is the facing direction. It needs
``MIN_FACING`` of those keypoints, at least one of them on the head, where the
sign of a profile is. It is the direction of the body and head together, not gaze.

Columns, with facing towards a point scored as a cosine (1 = straight at it,
-1 = straight away):

- ``pose_count``: people. 0 is a result, not missing data.
- ``pose_body_visible``: share of the 17 keypoints visible, mean over people
- ``pose_nearest_distance``: metres from the camera to the nearest person
- ``pose_facing_camera``: facing towards the camera, mean over people
- ``pose_pair_distance``: metres between the two closest people
- ``pose_pair_depth_gap``: the part of that distance along the line of sight
- ``pose_pair_facing``: how far those two face each other, mean of the two
- ``pose_facing_max``: over all pairs, the largest facing that both members reach

Distances are estimates: the depth model was trained on synthetic indoor
scenes and saturates at 20 m, and the focal length is assumed. Compare frames,
not metres with a tape measure. All three networks were trained on photographs
of people; read zeros on animated material as "not detected". Every checkpoint
is Apache-2.0.
"""

import numpy as np
from PIL import Image

from viz2psy.models.base import BaseModel

DETECTOR = ("PekingU/rtdetr_r50vd_coco_o365", "457857cec8ac28ddede40ecee9eed2beca321af8")
POSE = ("usyd-community/vitpose-plus-base", "92be54d7a29e42fad47b6e2ca01dd9e685a61e0d")
DEPTH = ("depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf", "8078d68a9c75a972131914f6afd0c1723be0da7f")

PERSON_SCORE = 0.5
MIN_HEIGHT = 0.1
DUPLICATE_IOU = 0.7
MAX_PEOPLE = 15
KEYPOINT_SCORE = 0.3
FOCAL = 1.155  # x picture height: 60 degrees across a 4:3 picture (Hypersim's camera)
YAW_STEP = 1
MIN_FACING = 3
PERSON_BATCH = 64

# COCO order: nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles (left before right).
TORSO = (5, 6, 11, 12)
HEAD = (0, 1, 2, 3, 4)
UPPER = HEAD + TORSO
# Upper body in metres: (towards the person's left, down, forward), origin between the ears.
BODY = np.array([
    [0.0, 0.03, 0.11], [0.032, -0.01, 0.085], [-0.032, -0.01, 0.085], [0.075, 0.0, 0.0], [-0.075, 0.0, 0.0],
    [0.18, 0.25, -0.02], [-0.18, 0.25, -0.02], [0.10, 0.75, -0.01], [-0.10, 0.75, -0.01],
])

FEATURE_NAMES = [
    "pose_count",
    "pose_body_visible",
    "pose_nearest_distance",
    "pose_facing_camera",
    "pose_pair_distance",
    "pose_pair_depth_gap",
    "pose_pair_facing",
    "pose_facing_max",
]

_PERSON = f"person detected (score >= {PERSON_SCORE}, at least {MIN_HEIGHT:.0%} of the picture's height)"
_FACING = f"facing defined ({MIN_FACING} visible upper-body keypoints, one on the head)"


class PoseModel(BaseModel):
    """Positions in depth, facing and pair arrangement of the people in an image."""

    name = "pose"
    checkpoint = "+".join(f"{hub}@{rev[:12]}" for hub, rev in (DETECTOR, POSE, DEPTH))
    nulls = {
        "pose_body_visible": {"means": "undefined", "when": f"no {_PERSON}"},
        "pose_nearest_distance": {"means": "undefined", "when": f"no {_PERSON} with a visible keypoint"},
        "pose_facing_camera": {"means": "undefined", "when": f"no {_PERSON} with {_FACING}"},
        "pose_pair_distance": {"means": "undefined", "when": f"fewer than two people: {_PERSON}, with a visible keypoint"},
        "pose_pair_depth_gap": {"means": "undefined", "when": f"fewer than two people: {_PERSON}, with a visible keypoint"},
        "pose_pair_facing": {"means": "undefined", "when": f"no closest pair, or either member lacks {_FACING}"},
        "pose_facing_max": {"means": "undefined", "when": f"no pair whose members both have {_FACING}"},
    }
    labels = {
        "default": {"interpretability": "nameable", "derivation": "trained-on-labels"},
        "columns": {
            "pose_count": {"Description": f"Number of people: RT-DETR boxes at score >= {PERSON_SCORE}, at least "
                                          f"{MIN_HEIGHT:.0%} of the picture's height"},
            "pose_body_visible": {"Description": "Share of the 17 COCO body keypoints that are visible, mean over people"},
            "pose_nearest_distance": {"Description": "Estimated distance from the camera to the nearest person, on the "
                                                     "ground plane", "Units": "m"},
            "pose_facing_camera": {"Description": "Facing towards the camera, mean over people (cosine: 1 = facing it, "
                                                  "-1 = back turned)"},
            "pose_pair_distance": {"Description": "Estimated ground-plane distance between the two closest people",
                                   "Units": "m"},
            "pose_pair_depth_gap": {"Description": "Difference in distance along the line of sight between the two "
                                                   "closest people", "Units": "m"},
            "pose_pair_facing": {"Description": "How far the two closest people face each other, mean of the two "
                                                "(cosine: 1 = face to face, -1 = back to back)"},
            "pose_facing_max": {"Description": "Largest facing (cosine) towards each other that both members of any "
                                               "pair reach"},
        },
    }

    @staticmethod
    def describe_preprocessing() -> dict:
        """The input transform, as recorded in the sidecar."""
        return {"detector": f"RT-DETR processor: squash to 640 x 640 px; person score >= {PERSON_SCORE}, height >= "
                            f"{MIN_HEIGHT} of the picture, duplicates at IoU > {DUPLICATE_IOU}",
                "pose": f"ViTPose processor: 192 x 256 px crop per person (COCO head); keypoint score >= "
                        f"{KEYPOINT_SCORE}; {MAX_PEOPLE} largest people",
                "depth": "Depth Anything V2 processor: aspect kept, short side ~518 px, multiple of 14; metric, indoor",
                "focal_over_height": FOCAL}

    def load(self) -> None:
        from transformers import (
            AutoImageProcessor,
            AutoModelForDepthEstimation,
            RTDetrForObjectDetection,
            VitPoseForPoseEstimation,
        )

        def pair(cls, source):
            hub, rev = source
            return (AutoImageProcessor.from_pretrained(hub, revision=rev),
                    cls.from_pretrained(hub, revision=rev).eval().to(self.device))

        self._detect = pair(RTDetrForObjectDetection, DETECTOR)
        self._pose = pair(VitPoseForPoseEstimation, POSE)
        self._depth = pair(AutoModelForDepthEstimation, DEPTH)
        self.model = self._pose[1]
        names = self._detect[1].config.id2label
        self._person = next(i for i, n in names.items() if n == "person")

    def predict(self, image: Image.Image) -> dict[str, float]:
        return self.predict_batch([image])[0]

    def predict_batch(self, images: list[Image.Image]) -> list[dict[str, float]]:
        rgb = [img.convert("RGB") for img in images]
        boxes = self.detect(rgb)
        rows = [pose_stats(0, [], [], 1, 1)] * len(rgb)
        some = [i for i, b in enumerate(boxes) if len(b)]
        if some:
            used = [boxes[i][:MAX_PEOPLE] for i in some]
            keypoints = self.keypoints([rgb[i] for i in some], used)
            for i, kp, depth in zip(some, keypoints, self.depth([rgb[i] for i in some])):
                w, h = rgb[i].size
                rows[i] = pose_stats(len(boxes[i]), kp, depth, w, h)
        return [dict(r) for r in rows]

    def detect(self, images: list[Image.Image]) -> list[np.ndarray]:
        """People per image, ``(n, 4)`` corner boxes in pixels, largest first."""
        import torch

        processor, model = self._detect
        with torch.inference_mode():
            out = model(**processor(images=images, return_tensors="pt").to(self.device))
        found = processor.post_process_object_detection(
            out, threshold=PERSON_SCORE, target_sizes=[(im.height, im.width) for im in images])
        return [select_people(f["boxes"][f["labels"] == self._person].float().cpu().numpy(), im.width, im.height)
                for f, im in zip(found, images)]

    def keypoints(self, images: list[Image.Image], boxes: list[np.ndarray]) -> list[np.ndarray]:
        """``(people, 17, 3)`` per image: x, y in pixels and the keypoint's score."""
        import torch

        processor, model = self._pose
        flat = []
        for image, b in zip(images, boxes):
            xywh = np.concatenate([b[:, :2], b[:, 2:] - b[:, :2]], axis=1)
            for a in range(0, len(b), PERSON_BATCH):
                part = [xywh[a:a + PERSON_BATCH].tolist()]
                x = processor(images=[image], boxes=part, return_tensors="pt")["pixel_values"].to(self.device)
                with torch.inference_mode():
                    out = model(x, dataset_index=torch.zeros(len(x), dtype=torch.long, device=x.device))
                flat.append([np.column_stack([p["keypoints"].float().cpu().numpy(), p["scores"].float().cpu().numpy()])
                             for p in processor.post_process_pose_estimation(out, boxes=part, threshold=None)[0]])
        return [np.stack(p) for p in flat]

    def depth(self, images: list[Image.Image]) -> list[np.ndarray]:
        """One metric depth map per image, at the network's resolution."""
        import torch

        processor, model = self._depth
        out = []
        for im in images:  # sizes differ between images
            with torch.inference_mode():
                d = model(**processor(images=im, return_tensors="pt").to(self.device)).predicted_depth
            out.append(d[0].float().cpu().numpy())
        return out


def select_people(boxes: np.ndarray, w: int, h: int) -> np.ndarray:
    """Clip to the picture, drop small boxes and duplicates, sort largest first."""
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4).copy()
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, w)
    b[:, [1, 3]] = b[:, [1, 3]].clip(0, h)
    size = b[:, 2:] - b[:, :2]
    b = b[(size[:, 1] >= MIN_HEIGHT * h) & (size[:, 0] > 0)]
    area = np.prod(b[:, 2:] - b[:, :2], axis=1)
    kept: list[np.ndarray] = []
    for box, a in sorted(zip(b, area), key=lambda p: -p[1]):
        for k in kept:
            inter = np.prod(np.clip(np.minimum(box[2:], k[2:]) - np.maximum(box[:2], k[:2]), 0, None))
            if inter > DUPLICATE_IOU * (a + np.prod(k[2:] - k[:2]) - inter):
                break
        else:
            kept.append(box)
    return np.array(kept).reshape(-1, 4)


def position(kp: np.ndarray, depth: np.ndarray, w: int, h: int) -> np.ndarray | None:
    """``(x, z)`` in metres on the ground plane (x rightward, z away from the camera), or None."""
    seen = (kp[:, 2] >= KEYPOINT_SCORE) & (kp[:, 0] >= 0) & (kp[:, 0] < w) & (kp[:, 1] >= 0) & (kp[:, 1] < h)
    torso = [i for i in TORSO if seen[i]]
    use = torso or np.flatnonzero(seen).tolist()
    if not use:
        return None
    dh, dw = depth.shape
    z = float(np.median(depth[(kp[use, 1] * dh / h).astype(int), (kp[use, 0] * dw / w).astype(int)]))
    return np.array([(kp[use, 0].mean() - w / 2) * z / (FOCAL * h), z])


def facing(kp: np.ndarray) -> np.ndarray | None:
    """Unit ``(x, z)`` direction the upper body faces relative to its own line of sight, or None.

    ``(0, -1)`` faces the viewer and ``(1, 0)`` faces the picture's right.
    """
    idx = [i for i, j in enumerate(UPPER) if kp[j, 2] >= KEYPOINT_SCORE]
    if len(idx) < MIN_FACING or not any(UPPER[i] in HEAD for i in idx):
        return None
    joints = [UPPER[i] for i in idx]
    weight = np.sqrt(kp[joints, 2] / kp[joints, 2].sum())
    body, seen = BODY[idx], kp[joints, :2]
    yaw = np.deg2rad(np.arange(0, 360, YAW_STEP))
    # Yaw 0 faces the viewer: the person's left is the picture's right.
    x = np.outer(np.cos(yaw), body[:, 0]) + np.outer(np.sin(yaw), body[:, 2])
    model = np.stack([x, np.broadcast_to(body[:, 1], x.shape)], axis=-1)  # (yaws, joints, 2)
    w2 = (weight ** 2)[:, None]
    model = (model - (model * w2).sum(axis=1, keepdims=True)) * weight[:, None]
    target = (seen - (seen * w2).sum(axis=0)) * weight[:, None]
    scale = np.clip((model * target).sum(axis=(1, 2)) / (model ** 2).sum(axis=(1, 2)), 0, None)
    error = ((target - scale[:, None, None] * model) ** 2).sum(axis=(1, 2))
    best = yaw[int(np.argmin(error))]
    return np.array([np.sin(best), -np.cos(best)])


def to_ground(direction: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Turn a direction seen along the line of sight to ``pos`` into camera axes."""
    c, s = pos[1] / np.hypot(*pos), pos[0] / np.hypot(*pos)
    return np.array([c * direction[0] + s * direction[1], -s * direction[0] + c * direction[1]])


def pose_stats(count: int, keypoints, depth, w: int, h: int) -> dict[str, float]:
    """The eight columns from ``(people, 17, 3)`` keypoints and a metric depth map. Pure numpy."""
    row = dict.fromkeys(FEATURE_NAMES, float("nan"))
    row["pose_count"] = float(count)
    if count == 0:
        return row
    keypoints = np.asarray(keypoints, dtype=np.float64)
    row["pose_body_visible"] = float((keypoints[..., 2] >= KEYPOINT_SCORE).mean())
    people = []
    for kp in keypoints:
        pos, rel = position(kp, depth, w, h), facing(kp)
        if pos is not None and np.hypot(*pos) > 0:
            people.append((pos, rel, None if rel is None else to_ground(rel, pos)))
    if people:
        row["pose_nearest_distance"] = float(min(np.hypot(*p) for p, _, _ in people))
    towards = [-rel[1] for _, rel, _ in people if rel is not None]
    if towards:
        row["pose_facing_camera"] = float(np.mean(towards))
    pairs = []
    for i in range(len(people)):
        for j in range(i + 1, len(people)):
            (pi, _, fi), (pj, _, fj) = people[i], people[j]
            gap = pj - pi
            d = float(np.hypot(*gap))
            both = None
            if fi is not None and fj is not None and d > 0:
                both = (float(fi @ gap / d), float(-(fj @ gap) / d))
            pairs.append((d, abs(float(gap[1])), both))
    if pairs:
        d, dz, both = min(pairs, key=lambda p: p[0])
        row["pose_pair_distance"], row["pose_pair_depth_gap"] = d, dz
        if both is not None:
            row["pose_pair_facing"] = float(np.mean(both))
        mutual = [min(p[2]) for p in pairs if p[2] is not None]
        if mutual:
            row["pose_facing_max"] = max(mutual)
    return row

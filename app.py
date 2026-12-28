"""SignSence — Render-ready Flask web app + optional local webcam mode.

Web server (Render / Gunicorn):
    gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 2 --timeout 120
Local web server:
    python app.py
Local OpenCV webcam mode:
    python app.py --webcam --mirror
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import statistics
import sys
import threading
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request


def _make_tflite_interpreter(model_path: str, num_threads: int = 2):
    """Prefer lightweight LiteRT interpreter (for Render 512MB RAM); fall back to TF Lite."""
    try:
        from ai_edge_litert.interpreter import Interpreter

        return Interpreter(model_path=model_path, num_threads=num_threads)
    except ImportError:
        import tensorflow as tf

        return tf.lite.Interpreter(model_path=model_path, num_threads=num_threads)

# MediaPipe hand landmark indices & feature helpers
_WRIST = 0
_FINGERTIPS = (4, 8, 12, 16, 20)
_MCP_JOINTS = (5, 9, 13, 17)
_ANGLE_TRIPLES = (
    (1, 2, 3), (2, 3, 4),       # Thumb
    (0, 5, 6), (5, 6, 8),       # Index
    (0, 9, 10), (9, 10, 12),    # Middle
    (0, 13, 14), (13, 14, 16),  # Ring
    (0, 17, 18), (17, 18, 20),  # Pinky
)
_ADJ_TIPS = ((4, 8), (8, 12), (12, 16), (16, 20), (4, 12), (4, 16), (4, 20))
_WRIST_DIST_IDX = list((*_FINGERTIPS, *_MCP_JOINTS))
_TIP_I = [pair[0] for pair in _ADJ_TIPS]
_TIP_J = [pair[1] for pair in _ADJ_TIPS]
_HAND_FEAT_DIM = 63 + 3 + 9 + 7 + 10 + 3  # 95 per hand
TOTAL_LANDMARK_FEAT_DIM = _HAND_FEAT_DIM * 2 + 7  # 197 total


def _cosine_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    v1 = a - b
    v2 = c - b
    denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    if denom < 1e-6:
        return 0.0
    return float(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))


def _single_hand_features(pts: np.ndarray, handed_code: int) -> tuple[np.ndarray, float]:
    if not np.any(pts):
        return np.zeros(_HAND_FEAT_DIM, dtype=np.float32), 0.0

    rel = pts - pts[_WRIST]
    scale = float(np.max(np.linalg.norm(rel, axis=1)))
    if scale < 1e-6:
        scale = 1.0
    norm = rel / scale

    coord_feats = norm.reshape(-1)
    hand_flags = np.array(
        [1.0, 1.0 if handed_code == 1 else 0.0, 1.0 if handed_code == 2 else 0.0],
        dtype=np.float32,
    )
    wrist_dists = np.linalg.norm(norm[_WRIST_DIST_IDX], axis=1).astype(np.float32)
    tip_dists = np.linalg.norm(norm[_TIP_I] - norm[_TIP_J], axis=1).astype(np.float32)
    angles = np.array(
        [_cosine_angle(norm[a], norm[b], norm[c]) for a, b, c in _ANGLE_TRIPLES],
        dtype=np.float32,
    )
    orient = norm[9]
    orient_norm = float(np.linalg.norm(orient))
    if orient_norm > 1e-6:
        orient = orient / orient_norm

    feats = np.concatenate([coord_feats, hand_flags, wrist_dists, tip_dists, angles, orient])
    return feats.astype(np.float32), scale


def extract_landmark_features(
    coords: np.ndarray,
    handed: np.ndarray,
    n_hands: int,
) -> np.ndarray:
    """Convert (2, 21, 3) landmarks and (2,) handedness codes into a 197-D feature vector."""
    f0, s0 = _single_hand_features(coords[0], int(handed[0]))
    f1, s1 = _single_hand_features(coords[1], int(handed[1]))

    cross = np.zeros(7, dtype=np.float32)
    cross[0] = float(n_hands) / 2.0
    if n_hands >= 2 and s0 > 0 and s1 > 0:
        mean_scale = 0.5 * (s0 + s1)
        wrist_delta = (coords[1, _WRIST] - coords[0, _WRIST]) / mean_scale
        cross[1:4] = wrist_delta
        cross[4] = float(np.linalg.norm(wrist_delta))
        cross[5] = float(np.linalg.norm(coords[1, 8] - coords[0, 8]) / mean_scale)
        cross[6] = float(np.linalg.norm(coords[1, 4] - coords[0, 4]) / mean_scale)

    return np.concatenate([f0, f1, cross]).astype(np.float32)


def mediapipe_result_to_arrays(
    hand_landmarks_list,
    handedness_list=None,
    frame_width: int = 1,
    frame_height: int = 1,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Convert MediaPipe HandLandmarker landmarks into aspect-corrected (coords, handed, n_hands)."""
    coords = np.zeros((2, 21, 3), dtype=np.float32)
    handed = np.zeros(2, dtype=np.int8)
    if not hand_landmarks_list:
        return coords, handed, 0

    aspect = float(frame_width) / float(frame_height) if frame_height > 0 else 1.0
    n_hands = min(len(hand_landmarks_list), 2)
    order = sorted(range(n_hands), key=lambda h: hand_landmarks_list[h][0].x)
    for slot, h_idx in enumerate(order):
        for lm_i, lm in enumerate(hand_landmarks_list[h_idx]):
            coords[slot, lm_i] = (lm.x * aspect, lm.y, lm.z * aspect)
        if handedness_list and h_idx < len(handedness_list) and handedness_list[h_idx]:
            cat = handedness_list[h_idx][0].category_name
            handed[slot] = 1 if cat == "Left" else 2
    return coords, handed, n_hands


def compute_hand_crop_box(
    hand_landmarks_list,
    frame_width: int,
    frame_height: int,
    pad_ratio: float = 0.45,
) -> tuple[int, int, int, int]:
    """Return a square (x1, y1, x2, y2) bounding box around all detected hands."""
    xs = [lm.x * frame_width for hand in hand_landmarks_list for lm in hand]
    ys = [lm.y * frame_height for hand in hand_landmarks_list for lm in hand]

    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)
    side = max(max_x - min_x, max_y - min_y, 64.0) * (1.0 + 2.0 * pad_ratio)
    half = 0.5 * side

    x1 = max(0, int(round(cx - half)))
    y1 = max(0, int(round(cy - half)))
    x2 = min(frame_width, int(round(cx + half)))
    y2 = min(frame_height, int(round(cy + half)))
    return x1, y1, x2, y2

ROOT_DIR = Path(__file__).resolve().parent
CNN_TFLITE_PATH = ROOT_DIR / "models" / "signsence_mobilenetv2.tflite"
CNN_MODEL_PATH = ROOT_DIR / "models" / "signsence_mobilenetv2.keras"
LANDMARK_TFLITE_PATH = ROOT_DIR / "models" / "signsence_landmarks.tflite"
LANDMARK_MODEL_PATH = ROOT_DIR / "models" / "signsence_landmarks.keras"
CLASS_NAMES_PATH = ROOT_DIR / "models" / "class_names.json"
DATASET_DIR = ROOT_DIR / "dataset"
HAND_LANDMARKER_PATH = ROOT_DIR / "models" / "hand_landmarker.task"
HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
IMAGE_SIZE = (224, 224)
# Hardcoded 1-hand vs 2-hand gesture sets:
# - When 2 hands are detected -> ONLY predict from TWO_HAND_GESTURES
# - When 1 hand is detected   -> ONLY predict from ONE_HAND_GESTURES
TWO_HAND_GESTURES = {
    "APPLAUSE - CLAPPING",
    "GRATITUDE - PRAYING HANDS",
    "GREET, FIGHT - FIST IN PALM",
    "HANDSHAKE",
    "HEART HANDS",
    "HELP - ASSIST",
    "HUG GESTURE",
    "JOY, SURPRISE - BOTH HANDS RAISED",
    "SHRUG - IDK - OPEN PALMS",
    "SLEEP - REST",
    "STOP - WAIT",
    "THANK YOU",
    "TIME OUT - T-SIGN",
}

# 2-hand gestures that are always clearly separated (never valid on 1-hand detections)
SEPARATED_TWO_HAND_GESTURES = {
    "HUG GESTURE",
    "JOY, SURPRISE - BOTH HANDS RAISED",
    "SHRUG - IDK - OPEN PALMS",
}
# Overlapping 2-hand gestures where MediaPipe often tracks only 1 hand when hands touch
OVERLAPPING_TWO_HAND_GESTURES = TWO_HAND_GESTURES - SEPARATED_TWO_HAND_GESTURES

ONE_HAND_GESTURES = {
    "AGREEMENT - PALM DOWN",
    "BECKON - COME HERE",
    "CALL ME",
    "DRINK - WATER",
    "EAT - FOOD",
    "EXCUSE ME - GENTLE STOP",
    "FIST - PROTEST & POWER",
    "GOOD LUCK - CROSSED FINGERS",
    "HI, HELLO! - WAVING",
    "I, ME - POINTING AT SELF",
    "LOVE YOU",
    "LOVE, HOPE - FINGER HEART",
    "NO - REFUSAL",
    "OK HAND",
    "PICKING UP",
    "PINCH - SMALL AMOUNT",
    "POINTING DIRECTIONAL",
    "POINTING DOWN",
    "POINTING FORWARD - YOU",
    "QUESTION - SINGLE FINGER UP",
    "QUIET - HUSH - SHH",
    "RAISED HAND - STOP",
    "RECEIVING - OPEN PALM UP",
    "ROCK ON",
    "SALUTE",
    "SORRY - APOLOGY",
    "STRENGTH - FLEX",
    "THINKING - PONDERING",
    "THUMBS DOWN",
    "THUMBS UP",
    "VICTORY",
    "WISH TO PROSPER - SPLIT FINGERS",
}


def load_class_names() -> list[str]:
    if CLASS_NAMES_PATH.is_file():
        class_names = json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))
        if class_names:
            return [str(name) for name in class_names]

    if DATASET_DIR.is_dir():
        class_names = sorted(path.name for path in DATASET_DIR.iterdir() if path.is_dir())
        if class_names:
            return class_names

    raise FileNotFoundError(
        f"Could not load class names from {CLASS_NAMES_PATH} or {DATASET_DIR}."
    )


def load_classifiers():
    class_names = load_class_names()

    cnn_tflite = None
    cnn_model = None
    if CNN_TFLITE_PATH.is_file():
        interp = _make_tflite_interpreter(str(CNN_TFLITE_PATH), num_threads=2)
        interp.allocate_tensors()
        in_shape = tuple(interp.get_input_details()[0]["shape"][1:])
        out_dim = int(interp.get_output_details()[0]["shape"][-1])
        if in_shape == (*IMAGE_SIZE, 3) and out_dim == len(class_names):
            cnn_tflite = interp

    if cnn_tflite is None:
        import tensorflow as tf

        if not CNN_MODEL_PATH.is_file():
            raise FileNotFoundError(f"CNN model file not found: {CNN_MODEL_PATH}")
        cnn_model = tf.keras.models.load_model(CNN_MODEL_PATH, compile=False)
        if tuple(cnn_model.input_shape[1:]) != (*IMAGE_SIZE, 3):
            raise ValueError(
                f"Expected CNN input shape (None, 224, 224, 3), got {cnn_model.input_shape}"
            )
        if cnn_model.output_shape[-1] != len(class_names):
            raise ValueError(
                f"CNN has {cnn_model.output_shape[-1]} outputs but found "
                f"{len(class_names)} classes. Retrain or update class_names.json."
            )

    landmark_backend = None
    if LANDMARK_TFLITE_PATH.is_file():
        lm_interp = _make_tflite_interpreter(str(LANDMARK_TFLITE_PATH), num_threads=2)
        lm_interp.allocate_tensors()
        lm_in = tuple(lm_interp.get_input_details()[0]["shape"][1:])
        lm_out = int(lm_interp.get_output_details()[0]["shape"][-1])
        if lm_in == (TOTAL_LANDMARK_FEAT_DIM,) and lm_out == len(class_names):
            landmark_backend = lm_interp

    if landmark_backend is None and LANDMARK_MODEL_PATH.is_file():
        import tensorflow as tf

        lm = tf.keras.models.load_model(LANDMARK_MODEL_PATH, compile=False)
        if (
            tuple(lm.input_shape[1:]) == (TOTAL_LANDMARK_FEAT_DIM,)
            and lm.output_shape[-1] == len(class_names)
        ):
            landmark_backend = lm

    return (cnn_tflite or cnn_model), landmark_backend, class_names


class HybridPredictor:
    """Combines hand-cropped MobileNetV2 and aspect-corrected Landmark MLP with adaptive fusion."""

    def __init__(
        self,
        cnn_backend,
        landmark_backend,
        class_names: list[str] | None = None,
        landmark_weight: float = 0.72,
    ):
        self.class_names = class_names or []
        self.two_hand_mask = np.array(
            [1.0 if name in TWO_HAND_GESTURES else 0.0 for name in self.class_names],
            dtype=np.float32,
        )
        # On 1-hand detection, allow 1-hand gestures + overlapping 2-hand gestures
        # (since touching hands often read as 1 hand in MediaPipe)
        self.one_hand_mask = np.array(
            [
                0.0 if name in SEPARATED_TWO_HAND_GESTURES else 1.0
                for name in self.class_names
            ],
            dtype=np.float32,
        )
        self.overlap_indices = {
            i for i, name in enumerate(self.class_names) if name in OVERLAPPING_TWO_HAND_GESTURES
        }
        self.landmark_weight = landmark_weight

        if hasattr(cnn_backend, "get_input_details"):
            self._cnn_tflite = cnn_backend
            self._cnn_in_idx = cnn_backend.get_input_details()[0]["index"]
            self._cnn_out_idx = cnn_backend.get_output_details()[0]["index"]
            self._infer_cnn = self._infer_cnn_tflite
        else:
            import tensorflow as tf

            self._cnn_tflite = None

            @tf.function(
                input_signature=[tf.TensorSpec(shape=(1, *IMAGE_SIZE, 3), dtype=tf.float32)],
                reduce_retracing=True,
            )
            def _infer_cnn_keras(x):
                return cnn_backend(x, training=False)

            self._infer_cnn = lambda arr: _infer_cnn_keras(tf.convert_to_tensor(arr)).numpy()[0]

        if landmark_backend is None:
            self._lm_tflite = None
            self._infer_lm = None
        elif hasattr(landmark_backend, "get_input_details"):
            self._lm_tflite = landmark_backend
            self._lm_in_idx = landmark_backend.get_input_details()[0]["index"]
            self._lm_out_idx = landmark_backend.get_output_details()[0]["index"]
            self._infer_lm = self._infer_lm_tflite
        else:
            import tensorflow as tf

            self._lm_tflite = None

            @tf.function(
                input_signature=[
                    tf.TensorSpec(shape=(1, TOTAL_LANDMARK_FEAT_DIM), dtype=tf.float32)
                ],
                reduce_retracing=True,
            )
            def _infer_lm_keras(x):
                return landmark_backend(x, training=False)

            self._infer_lm = lambda arr: _infer_lm_keras(tf.convert_to_tensor(arr)).numpy()[0]

    def _infer_cnn_tflite(self, arr: np.ndarray) -> np.ndarray:
        self._cnn_tflite.set_tensor(self._cnn_in_idx, arr)
        self._cnn_tflite.invoke()
        return self._cnn_tflite.get_tensor(self._cnn_out_idx)[0].copy()

    def _infer_lm_tflite(self, arr: np.ndarray) -> np.ndarray:
        self._lm_tflite.set_tensor(self._lm_in_idx, arr)
        self._lm_tflite.invoke()
        return self._lm_tflite.get_tensor(self._lm_out_idx)[0].copy()

    def _apply_hand_count_mask(self, probs: np.ndarray, n_hands: int) -> np.ndarray:
        """Restrict predictions strictly to 2-hand gestures when n_hands >= 2, else 1-hand gestures."""
        if len(probs) != len(self.class_names) or n_hands <= 0:
            return probs
        mask = self.two_hand_mask if n_hands >= 2 else self.one_hand_mask
        masked = probs * mask
        total = float(np.sum(masked))
        if total > 1e-12:
            return masked / total
        # Uniform fallback over the allowed subset if all masked probs were 0
        count = float(np.sum(mask))
        return mask / count if count > 0 else probs

    def fuse_probabilities(
        self,
        lm_probs: np.ndarray,
        cnn_probs: np.ndarray,
        n_hands: int,
    ) -> np.ndarray:
        """Confidence-weighted fusion masked by hand count (keeping overlapping 2-hand gestures reachable)."""
        lm_probs = self._apply_hand_count_mask(lm_probs, n_hands)
        cnn_probs = self._apply_hand_count_mask(cnn_probs, n_hands)

        lm_conf = float(np.max(lm_probs))
        cnn_conf = float(np.max(cnn_probs))
        cnn_top = int(np.argmax(cnn_probs))

        if n_hands >= 2:
            base_lm = 0.65
        elif cnn_top in self.overlap_indices and cnn_conf >= 0.45:
            # Touching 2-hand gesture where MediaPipe tracked only 1 hand -> lean on CNN
            base_lm = 0.30
        else:
            base_lm = self.landmark_weight

        w_lm = base_lm * max(lm_conf, 0.05)
        w_cnn = (1.0 - base_lm) * max(cnn_conf, 0.05)
        fused = (w_lm * lm_probs + w_cnn * cnn_probs) / (w_lm + w_cnn)
        return self._apply_hand_count_mask(fused, n_hands)

    def predict(
        self,
        rgb_frame: np.ndarray,
        hand_landmarks_list,
        handedness_list=None,
        pad_ratio: float = 0.55,
    ) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
        h, w = rgb_frame.shape[:2]
        has_hands = bool(hand_landmarks_list)

        if has_hands:
            n_det = len(hand_landmarks_list)
            eff_pad = 0.35 if n_det >= 2 else pad_ratio
            crop_box = compute_hand_crop_box(
                hand_landmarks_list, w, h, pad_ratio=eff_pad
            )
            x1, y1, x2, y2 = crop_box
            crop = rgb_frame[y1:y2, x1:x2]
            if crop.size == 0:
                crop = rgb_frame
        else:
            crop_box = None
            side = min(h, w)
            y1 = (h - side) // 2
            x1 = (w - side) // 2
            crop = rgb_frame[y1 : y1 + side, x1 : x1 + side]

        interp_mode = cv2.INTER_AREA if max(crop.shape[:2]) > IMAGE_SIZE[0] else cv2.INTER_LINEAR
        resized = cv2.resize(crop, IMAGE_SIZE, interpolation=interp_mode)
        cnn_input = np.expand_dims(resized.astype(np.float32) / 255.0, axis=0)
        cnn_probs = self._infer_cnn(cnn_input)

        if self._infer_lm is None or not has_hands:
            n_det = len(hand_landmarks_list) if has_hands else 0
            return self._apply_hand_count_mask(cnn_probs, n_det), crop_box

        coords, handed, n_hands = mediapipe_result_to_arrays(
            hand_landmarks_list, handedness_list, w, h
        )
        if n_hands == 0:
            return cnn_probs, crop_box

        feat = extract_landmark_features(coords, handed, n_hands)
        lm_input = np.expand_dims(feat, axis=0)
        lm_probs = self._infer_lm(lm_input)

        return self.fuse_probabilities(lm_probs, cnn_probs, n_hands), crop_box


def filter_valid_hands(
    result,
    min_score: float = 0.45,
    min_span: float = 0.04,
    dedup_dist: float = 0.03,
) -> tuple[list, list]:
    """Drop low-confidence, tiny/out-of-frame, or duplicate overlapping hand detections."""
    if not result or not result.hand_landmarks:
        return [], []

    raw_hands = result.hand_landmarks
    raw_handed = result.handedness or []

    candidates = []
    for i, lms in enumerate(raw_hands):
        handed = raw_handed[i] if i < len(raw_handed) else None
        score = float(handed[0].score) if handed else 1.0
        if score < min_score:
            continue

        xs = [pt.x for pt in lms]
        ys = [pt.y for pt in lms]
        span = max(max(xs) - min(xs), max(ys) - min(ys))
        if span < min_span:
            continue

        cx = statistics.fmean(xs)
        cy = statistics.fmean(ys)
        if not (-0.05 <= cx <= 1.05 and -0.05 <= cy <= 1.05):
            continue

        candidates.append((score, cx, cy, lms, handed))

    candidates.sort(key=lambda item: item[0], reverse=True)
    kept_hands = []
    kept_handed = []
    kept_centers = []
    for score, cx, cy, lms, handed in candidates:
        if any(math.hypot(cx - kx, cy - ky) < dedup_dist for kx, ky in kept_centers):
            continue
        kept_centers.append((cx, cy))
        kept_hands.append(lms)
        kept_handed.append(handed)

    return kept_hands, kept_handed


def ensure_hand_landmarker_model():
    if HAND_LANDMARKER_PATH.is_file():
        return

    HAND_LANDMARKER_PATH.parent.mkdir(parents=True, exist_ok=True)
    partial_path = HAND_LANDMARKER_PATH.with_suffix(".task.part")
    try:
        with urlopen(HAND_LANDMARKER_URL, timeout=60) as response:
            with partial_path.open("wb") as output_file:
                shutil.copyfileobj(response, output_file)
        if partial_path.stat().st_size == 0:
            raise OSError("The downloaded hand landmark model is empty")
        partial_path.replace(HAND_LANDMARKER_PATH)
    except (OSError, URLError) as error:
        partial_path.unlink(missing_ok=True)
        raise RuntimeError(
            "Could not download MediaPipe's hand landmark model. Check your "
            f"internet connection and try again. Details: {error}"
        ) from error


# ---------------------------------------------------------------------------
# Flask web app (Render / Gunicorn entry point: app:app)
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB upload limit

_STATE_LOCK = threading.Lock()
_INFER_LOCK = threading.Lock()
_PREDICTOR: HybridPredictor | None = None
_HANDS = None
_MP = None
_CLASS_NAMES: list[str] = []
_MODE_LABEL: str = "uninitialized"


def _get_runtime():
    global _PREDICTOR, _HANDS, _MP, _CLASS_NAMES, _MODE_LABEL
    if _PREDICTOR is not None and _HANDS is not None and _MP is not None:
        return _PREDICTOR, _HANDS, _MP, _CLASS_NAMES, _MODE_LABEL

    with _STATE_LOCK:
        if _PREDICTOR is not None and _HANDS is not None and _MP is not None:
            return _PREDICTOR, _HANDS, _MP, _CLASS_NAMES, _MODE_LABEL

        import mediapipe as mp
        from mediapipe.tasks.python import vision

        ensure_hand_landmarker_model()
        cnn_backend, landmark_backend, class_names = load_classifiers()
        predictor = HybridPredictor(
            cnn_backend, landmark_backend, class_names=class_names
        )
        options = vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(HAND_LANDMARKER_PATH)
            ),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=0.35,
            min_hand_presence_confidence=0.35,
        )
        hands = vision.HandLandmarker.create_from_options(options)

        _CLASS_NAMES = class_names
        _PREDICTOR = predictor
        _HANDS = hands
        _MP = mp
        _MODE_LABEL = "Hybrid (LM+CNN)" if landmark_backend is not None else "CNN (Hand-Crop)"
        return _PREDICTOR, _HANDS, _MP, _CLASS_NAMES, _MODE_LABEL


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/health")
def health():
    loaded = _PREDICTOR is not None
    return jsonify(
        {
            "status": "ok",
            "loaded": loaded,
            "mode": _MODE_LABEL if loaded else "lazy-not-loaded",
            "classes": len(_CLASS_NAMES),
        }
    )


def _get_classifiers_runtime():
    """Load only the TFLite/Keras classifiers (no MediaPipe needed for browser-landmark requests)."""
    global _PREDICTOR, _CLASS_NAMES, _MODE_LABEL
    if _PREDICTOR is not None:
        return _PREDICTOR, _CLASS_NAMES, _MODE_LABEL

    with _STATE_LOCK:
        if _PREDICTOR is not None:
            return _PREDICTOR, _CLASS_NAMES, _MODE_LABEL

        cnn_backend, landmark_backend, class_names = load_classifiers()
        predictor = HybridPredictor(
            cnn_backend, landmark_backend, class_names=class_names
        )
        _CLASS_NAMES = class_names
        _PREDICTOR = predictor
        _MODE_LABEL = "Hybrid (LM+CNN)" if landmark_backend is not None else "CNN (Hand-Crop)"
        return _PREDICTOR, _CLASS_NAMES, _MODE_LABEL


def _predict_from_browser_landmarks(meta: dict, crop_rgb: np.ndarray | None, threshold: float):
    """Run hybrid inference using landmarks already extracted in the browser (no MediaPipe on server)."""
    t0 = time.perf_counter()
    raw_hands = meta.get("landmarks") or []
    raw_handed = meta.get("handedness") or []
    frame_w = float(meta.get("frame_width") or 1.0)
    frame_h = float(meta.get("frame_height") or 1.0)

    predictor, class_names, mode_label = _get_classifiers_runtime()
    n_hands = min(len(raw_hands), 2)
    if n_hands == 0:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return jsonify(
            {
                "label": None,
                "confidence": 0.0,
                "uncertain": False,
                "hands_detected": 0,
                "mode": "No Hand Detected",
                "top3": [],
                "probs": [],
                "class_names": class_names,
                "landmarks": [],
                "crop_box": None,
                "latency_ms": round(latency_ms, 1),
            }
        )

    aspect = frame_w / frame_h if frame_h > 0 else 1.0
    coords = np.zeros((2, 21, 3), dtype=np.float32)
    handed = np.zeros(2, dtype=np.int8)
    order = sorted(range(n_hands), key=lambda h: float(raw_hands[h][0]["x"]))
    for slot, h_idx in enumerate(order):
        for lm_i, pt in enumerate(raw_hands[h_idx][:21]):
            coords[slot, lm_i] = (float(pt["x"]) * aspect, float(pt["y"]), float(pt.get("z", 0.0)) * aspect)
        if h_idx < len(raw_handed) and raw_handed[h_idx]:
            cat = str(raw_handed[h_idx])
            handed[slot] = 1 if cat == "Left" else 2

    feat = extract_landmark_features(coords, handed, n_hands)
    with _INFER_LOCK:
        lm_probs = predictor._infer_lm(np.expand_dims(feat, axis=0)) if predictor._infer_lm is not None else None
        cnn_probs = None
        if crop_rgb is not None and crop_rgb.size > 0:
            interp_mode = cv2.INTER_AREA if max(crop_rgb.shape[:2]) > IMAGE_SIZE[0] else cv2.INTER_LINEAR
            resized = cv2.resize(crop_rgb, IMAGE_SIZE, interpolation=interp_mode)
            cnn_input = np.expand_dims(resized.astype(np.float32) / 255.0, axis=0)
            cnn_probs = predictor._infer_cnn(cnn_input)

    if lm_probs is not None and cnn_probs is not None:
        probs = predictor.fuse_probabilities(lm_probs, cnn_probs, n_hands)
        active_mode = mode_label
    elif lm_probs is not None:
        probs = predictor._apply_hand_count_mask(lm_probs, n_hands)
        active_mode = "Landmarks"
    else:
        probs = predictor._apply_hand_count_mask(cnn_probs, n_hands)
        active_mode = "CNN (Hand-Crop)"

    latency_ms = (time.perf_counter() - t0) * 1000.0
    top_indices = np.argsort(probs)[::-1][:3]
    top3 = [
        {"label": class_names[int(i)], "confidence": float(probs[int(i)])}
        for i in top_indices
    ]
    best = top3[0]
    return jsonify(
        {
            "label": best["label"],
            "confidence": best["confidence"],
            "uncertain": best["confidence"] < threshold,
            "hands_detected": n_hands,
            "mode": f"{active_mode} ({'2-Hand Only' if n_hands >= 2 else '1-Hand Only'})",
            "top3": top3,
            "probs": [float(p) for p in probs],
            "class_names": class_names,
            "landmarks": raw_hands[:n_hands],
            "crop_box": meta.get("crop_box"),
            "latency_ms": round(latency_ms, 1),
        }
    )


@app.post("/api/predict")
def api_predict():
    try:
        threshold = float(request.args.get("threshold", 0.45))
    except (TypeError, ValueError):
        threshold = 0.45
    threshold = max(0.0, min(1.0, threshold))

    # Fast path: browser already extracted landmarks with MediaPipe JS (no server MediaPipe / libGLESv2 needed)
    meta_raw = request.form.get("meta")
    if request.is_json:
        meta = request.get_json(silent=True)
        if not isinstance(meta, dict):
            return jsonify({"error": "Invalid JSON body."}), 400
        try:
            return _predict_from_browser_landmarks(meta, None, threshold)
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500

    if meta_raw:
        try:
            meta = json.loads(meta_raw)
        except json.JSONDecodeError:
            return jsonify({"error": "Invalid JSON in 'meta' field."}), 400
        crop_rgb = None
        if "image" in request.files:
            raw = request.files["image"].read()
            if raw:
                bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                if bgr is not None:
                    crop_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        try:
            return _predict_from_browser_landmarks(meta, crop_rgb, threshold)
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500

    # Fallback path: raw image upload without browser landmarks (uses server MediaPipe when available)
    if "image" not in request.files:
        return jsonify({"error": "No valid image file provided under field 'image'."}), 400
    raw = request.files["image"].read()
    if not raw:
        return jsonify({"error": "Empty image upload."}), 400
    bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        return jsonify({"error": "Could not decode image."}), 400

    h, w = bgr.shape[:2]
    max_side = 640
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        bgr = cv2.resize(
            bgr,
            (int(round(w * scale)), int(round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
        h, w = bgr.shape[:2]

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    t0 = time.perf_counter()
    try:
        predictor, hands, mp_mod, class_names, mode_label = _get_runtime()
        with _INFER_LOCK:
            result = hands.detect(
                mp_mod.Image(image_format=mp_mod.ImageFormat.SRGB, data=rgb)
            )
            valid_hands, valid_handed = filter_valid_hands(result, min_score=0.45)
            n_hands = len(valid_hands)
            if n_hands == 0:
                probs = None
                crop_box = None
            else:
                probs, crop_box = predictor.predict(rgb, valid_hands, valid_handed)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

    latency_ms = (time.perf_counter() - t0) * 1000.0
    if n_hands == 0 or probs is None:
        return jsonify(
            {
                "label": None,
                "confidence": 0.0,
                "uncertain": False,
                "hands_detected": 0,
                "mode": "No Hand Detected",
                "top3": [],
                "probs": [],
                "class_names": class_names,
                "landmarks": [],
                "crop_box": None,
                "latency_ms": round(latency_ms, 1),
            }
        )

    top_indices = np.argsort(probs)[::-1][:3]
    top3 = [
        {"label": class_names[int(i)], "confidence": float(probs[int(i)])}
        for i in top_indices
    ]
    best = top3[0]

    landmarks_payload = [
        [{"x": float(pt.x), "y": float(pt.y)} for pt in hand]
        for hand in valid_hands
    ]
    norm_crop = None
    if crop_box is not None and w > 0 and h > 0:
        x1, y1, x2, y2 = crop_box
        norm_crop = {"x1": x1 / w, "y1": y1 / h, "x2": x2 / w, "y2": y2 / h}

    return jsonify(
        {
            "label": best["label"],
            "confidence": best["confidence"],
            "uncertain": best["confidence"] < threshold,
            "hands_detected": n_hands,
            "mode": f"{mode_label} ({'2-Hand Only' if n_hands >= 2 else '1-Hand Only'})",
            "top3": top3,
            "probs": [float(p) for p in probs],
            "class_names": class_names,
            "landmarks": landmarks_payload,
            "crop_box": norm_crop,
            "latency_ms": round(latency_ms, 1),
        }
    )


# ---------------------------------------------------------------------------
# Optional local desktop webcam mode (--webcam)
# ---------------------------------------------------------------------------
def draw_landmarks(img, hand_landmarks, crop_box=None):
    from mediapipe.tasks.python import vision

    h, w = img.shape[:2]
    connections = vision.HandLandmarksConnections.HAND_CONNECTIONS

    if crop_box is not None:
        x1, y1, x2, y2 = crop_box
        cv2.rectangle(img, (x1, y1), (x2, y2), (200, 180, 60), 1, cv2.LINE_AA)

    colors = [
        ((80, 220, 120), (40, 120, 255)),
        ((240, 200, 60), (255, 80, 180)),
    ]
    for h_idx, lms in enumerate(hand_landmarks):
        bone, joint = colors[h_idx % len(colors)]
        pts = [
            (int(np.clip(pt.x * w, 0, w - 1)), int(np.clip(pt.y * h, 0, h - 1)))
            for pt in lms
        ]
        for conn in connections:
            cv2.line(img, pts[conn.start], pts[conn.end], bone, 2, cv2.LINE_AA)
        for pt in pts:
            cv2.circle(img, pt, 4, joint, -1, cv2.LINE_AA)


def run_webcam(
    camera_index: int,
    confidence_threshold: float = 0.45,
    smooth_alpha: float = 0.45,
    mirror: bool = False,
):
    import mediapipe as mp
    from mediapipe.tasks.python import vision

    cnn_model, landmark_model, class_names = load_classifiers()
    predictor = HybridPredictor(cnn_model, landmark_model, class_names=class_names)
    ensure_hand_landmarker_model()

    mode_label = "Hybrid (LM+CNN)" if landmark_model is not None else "CNN (Hand-Crop)"
    print(f"SignSence ready | Mode: {mode_label} | Classes: {len(class_names)}")

    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(HAND_LANDMARKER_PATH)
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.35,
        min_hand_presence_confidence=0.35,
        min_tracking_confidence=0.35,
    )

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            f"Could not open camera {camera_index}. Check that it is connected "
            "and not in use by another application."
        )

    last_timestamp_ms = -1
    ema_probs = None
    last_hand_bucket = 0
    no_hand_frames = 0
    pTime = 0.0

    try:
        with vision.HandLandmarker.create_from_options(options) as hands:
            while True:
                success, img = cap.read()
                if not success:
                    raise RuntimeError("Could not read a frame from the camera")

                if mirror:
                    img = cv2.flip(img, 1)

                imgrgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                timestamp_ms = max(time.monotonic_ns() // 1_000_000, last_timestamp_ms + 1)
                last_timestamp_ms = timestamp_ms
                result = hands.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=imgrgb),
                    timestamp_ms,
                )
                valid_hands, valid_handed = filter_valid_hands(result, min_score=0.45)

                if valid_hands:
                    no_hand_frames = 0
                    bucket = 2 if len(valid_hands) >= 2 else 1
                    if bucket != last_hand_bucket:
                        ema_probs = None
                        last_hand_bucket = bucket

                    probs, crop_box = predictor.predict(imgrgb, valid_hands, valid_handed)
                    draw_landmarks(img, valid_hands, crop_box=crop_box)

                    ema_probs = (
                        probs
                        if ema_probs is None
                        else smooth_alpha * probs + (1.0 - smooth_alpha) * ema_probs
                    )
                    predicted_index = int(np.argmax(ema_probs))
                    conf = float(ema_probs[predicted_index])
                    if conf >= confidence_threshold:
                        prediction_text = f"{class_names[predicted_index]} ({conf:.1%})"
                        text_color = (245, 245, 245)
                    else:
                        prediction_text = f"Uncertain: {class_names[predicted_index]} ({conf:.1%})"
                        text_color = (170, 190, 210)
                else:
                    no_hand_frames += 1
                    if no_hand_frames >= 3:
                        ema_probs = None
                        last_hand_bucket = 0
                    prediction_text = "Show a hand to predict"
                    text_color = (200, 200, 200)

                cTime = time.time()
                fps = 1.0 / (cTime - pTime) if (cTime - pTime) > 0 else 0.0
                pTime = cTime

                cv2.rectangle(img, (0, 0), (img.shape[1], 56), (24, 30, 34), -1)
                cv2.putText(
                    img,
                    prediction_text,
                    (14, 37),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.78,
                    text_color,
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    img,
                    f"{len(valid_hands)}H | {int(fps)} FPS",
                    (img.shape[1] - 165, 36),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (160, 220, 180),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow("SignSence Gesture Recognition", img)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(
        description="SignSence web server (default) or local OpenCV webcam app (--webcam)."
    )
    parser.add_argument(
        "--webcam",
        action="store_true",
        help="Run the local OpenCV webcam window instead of the web server",
    )
    parser.add_argument("--camera", type=int, default=0, help="Camera device index")
    parser.add_argument("--threshold", type=float, default=0.45, help="Confidence threshold")
    parser.add_argument("--smooth", type=float, default=0.45, help="EMA smoothing factor")
    parser.add_argument("--mirror", action="store_true", help="Mirror local webcam feed")
    args = parser.parse_args()

    if args.webcam:
        try:
            run_webcam(
                args.camera,
                confidence_threshold=args.threshold,
                smooth_alpha=args.smooth,
                mirror=args.mirror,
            )
        except Exception as error:
            print(f"Error: {error}", file=sys.stderr)
            return 1
        return 0

    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    app.run(host=host, port=port, debug=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

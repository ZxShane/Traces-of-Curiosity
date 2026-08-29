#!/usr/bin/env python3
"""Lightweight OSNet appearance embeddings and local profile storage."""

import json
import os
import time
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np


class AppearanceEncoder:
    def __init__(self, model_path: str):
        self.model_path = os.path.expanduser(model_path)
        if not os.path.isfile(self.model_path):
            raise FileNotFoundError("ReID model not found: {}".format(self.model_path))
        self.net = cv2.dnn.readNetFromONNX(self.model_path)
        # The tiny OSNet uses OpenCV's default CPU graph, avoiding competition
        # with YOLO for GPU memory and working across the Jetson OpenCV variants.
        self.mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)

    def encode(self, bgr_crop: np.ndarray) -> np.ndarray:
        if bgr_crop is None or bgr_crop.size == 0:
            raise ValueError("empty person crop")
        rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (128, 256), interpolation=cv2.INTER_LINEAR)
        image = rgb.astype(np.float32) / 255.0
        image = (image - self.mean) / self.std
        blob = np.transpose(image, (2, 0, 1))[None, ...]
        self.net.setInput(blob)
        feature = self.net.forward().reshape(-1).astype(np.float32)
        norm = float(np.linalg.norm(feature))
        if norm < 1e-8:
            raise ValueError("ReID model returned a zero embedding")
        return feature / norm


def person_crop(image: np.ndarray, box: Tuple[float, float, float, float], inset: float = 0.03) -> np.ndarray:
    height, width = image.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    x1 = int(np.clip(x1 + inset * bw, 0, width - 1))
    x2 = int(np.clip(x2 - inset * bw, x1 + 1, width))
    y1 = int(np.clip(y1 + inset * bh, 0, height - 1))
    y2 = int(np.clip(y2 - inset * bh, y1 + 1, height))
    return image[y1:y2, x1:x2]


def profile_path(profiles_dir: str, name: str) -> Path:
    safe = "".join(ch for ch in name.strip() if ch.isalnum() or ch in "-_" )
    if not safe:
        raise ValueError("profile name must contain letters, numbers, '-' or '_'")
    return Path(os.path.expanduser(profiles_dir)) / (safe + ".npz")


def save_profile(profiles_dir: str, name: str, stage_features: Dict[str, np.ndarray]) -> Path:
    path = profile_path(profiles_dir, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    all_features = np.concatenate(list(stage_features.values()), axis=0).astype(np.float32)
    centroid = all_features.mean(axis=0)
    centroid /= max(float(np.linalg.norm(centroid)), 1e-8)
    metadata = {
        "name": name,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "stages": {key: int(value.shape[0]) for key, value in stage_features.items()},
        "embedding_dim": int(all_features.shape[1]),
    }
    np.savez_compressed(
        str(path), embeddings=all_features, centroid=centroid,
        metadata=np.asarray(json.dumps(metadata, ensure_ascii=False)),
    )
    return path


def load_profile(profiles_dir: str, name: str):
    path = profile_path(profiles_dir, name)
    with np.load(str(path), allow_pickle=False) as data:
        embeddings = data["embeddings"].astype(np.float32)
        centroid = data["centroid"].astype(np.float32)
        metadata = json.loads(str(data["metadata"].item()))
    return embeddings, centroid, metadata, path


def profile_similarity(feature: np.ndarray, embeddings: np.ndarray, centroid: np.ndarray) -> float:
    # A blend of the profile centroid and the best enrolled view handles front/back changes.
    centroid_score = float(np.dot(feature, centroid))
    prototype_scores = embeddings @ feature
    best_views = np.sort(prototype_scores)[-min(3, len(prototype_scores)):]
    return 0.55 * centroid_score + 0.45 * float(best_views.mean())

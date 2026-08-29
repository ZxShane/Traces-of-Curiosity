#!/usr/bin/env python3
"""Lightweight exhibit retrieval using embeddings from the existing YOLO model."""

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import yaml


def normalize(vector: np.ndarray) -> np.ndarray:
    value = np.asarray(vector, dtype="float32").reshape(-1)
    norm = float(np.linalg.norm(value))
    if norm <= 1e-8:
        raise ValueError("视觉模型返回了空特征")
    return value / norm


@dataclass(frozen=True)
class ExhibitCandidate:
    exhibit_id: str
    name: str
    zone_id: str
    similarity: float


@dataclass(frozen=True)
class ExhibitMatch:
    accepted: bool
    best: Optional[ExhibitCandidate]
    candidates: List[ExhibitCandidate]
    margin: float
    reason: str


class FeatureIndex:
    def __init__(
        self, exhibit_ids: Sequence[str], names: Sequence[str], zones: Sequence[str],
        embeddings: np.ndarray,
    ):
        matrix = np.asarray(embeddings, dtype="float32")
        if matrix.ndim != 2 or matrix.shape[0] != len(exhibit_ids):
            raise ValueError("展品特征库维度不正确")
        self.exhibit_ids = list(exhibit_ids)
        self.names = list(names)
        self.zones = list(zones)
        self.embeddings = np.stack([normalize(row) for row in matrix])

    def save(self, path: Path, metadata: Optional[Dict[str, Any]] = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            str(path),
            exhibit_ids=np.asarray(self.exhibit_ids),
            names=np.asarray(self.names),
            zones=np.asarray(self.zones),
            embeddings=self.embeddings,
            metadata_json=json.dumps(metadata or {}, ensure_ascii=False),
        )

    @classmethod
    def load(cls, path: Path) -> "FeatureIndex":
        with np.load(str(path), allow_pickle=False) as data:
            return cls(
                [str(item) for item in data["exhibit_ids"]],
                [str(item) for item in data["names"]],
                [str(item) for item in data["zones"]],
                np.asarray(data["embeddings"], dtype="float32"),
            )

    def match(
        self, features: Iterable[np.ndarray], zone_id: Optional[str], top_k: int,
        min_similarity: float, min_margin: float,
    ) -> ExhibitMatch:
        query = [normalize(item) for item in features]
        if not query:
            return ExhibitMatch(False, None, [], 0.0, "no_query_features")
        allowed = [
            index for index, zone in enumerate(self.zones)
            if not zone_id or not zone or zone == zone_id
        ]
        if not allowed:
            return ExhibitMatch(False, None, [], 0.0, "no_exhibits_in_zone")
        query_matrix = np.stack(query)
        scored: List[ExhibitCandidate] = []
        for index in allowed:
            score = float(np.max(query_matrix @ self.embeddings[index]))
            scored.append(ExhibitCandidate(
                self.exhibit_ids[index], self.names[index], self.zones[index], score
            ))
        scored.sort(key=lambda item: item.similarity, reverse=True)
        candidates = scored[:max(1, int(top_k))]
        best = candidates[0]
        second = candidates[1].similarity if len(candidates) > 1 else -1.0
        margin = best.similarity - second
        if best.similarity < min_similarity:
            return ExhibitMatch(False, best, candidates, margin, "similarity_too_low")
        if len(candidates) > 1 and margin < min_margin:
            return ExhibitMatch(False, best, candidates, margin, "match_ambiguous")
        return ExhibitMatch(True, best, candidates, margin, "accepted")


class YoloEmbedder:
    """Extract compact image features without loading another model family."""

    def __init__(self, model_path: str, image_size: int = 224, device: Any = None, half: bool = True):
        import torch
        from ultralytics import YOLO

        self.model_path = os.path.expanduser(model_path)
        self.model = YOLO(self.model_path)
        self.image_size = int(image_size)
        self.device = 0 if device is None and torch.cuda.is_available() else (device or "cpu")
        self.half = bool(half and torch.cuda.is_available())

    def encode(self, image: np.ndarray) -> np.ndarray:
        if hasattr(self.model, "embed"):
            output = self.model.embed(
                source=image, imgsz=self.image_size, device=self.device,
                half=self.half, verbose=False,
            )
        else:
            output = self.model.predict(
                source=image, imgsz=self.image_size, device=self.device,
                half=self.half, verbose=False, embed=[-2],
            )
        values = list(output)
        if not values:
            raise RuntimeError("YOLO 没有返回图像特征")
        value = values[0]
        if hasattr(value, "detach"):
            value = value.detach().float().cpu().numpy()
        return normalize(np.asarray(value, dtype="float32"))

    def encode_path(self, path: Path) -> np.ndarray:
        import cv2

        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("无法读取参考图片：{}".format(path))
        return self.encode(image)


def multi_crops(image: np.ndarray) -> List[np.ndarray]:
    height, width = image.shape[:2]
    if height < 32 or width < 32:
        return [image]
    crops = [image]
    boxes = (
        (0.10, 0.05, 0.90, 0.95),
        (0.00, 0.05, 0.67, 0.95),
        (0.33, 0.05, 1.00, 0.95),
        (0.20, 0.15, 0.80, 0.90),
    )
    for x1, y1, x2, y2 in boxes:
        crop = image[int(y1 * height):int(y2 * height), int(x1 * width):int(x2 * width)]
        if crop.size:
            crops.append(crop)
    return crops


class ExhibitRecognizer:
    def __init__(self, settings: Dict[str, Any]):
        self.settings = settings
        self.index = FeatureIndex.load(Path(os.path.expanduser(settings["index"])))
        self.encoder = YoloEmbedder(
            settings["model"], int(settings.get("image_size", 224)),
            half=bool(settings.get("half", True)),
        )

    def match_jpeg(self, jpeg: bytes, zone_id: Optional[str] = None) -> ExhibitMatch:
        import cv2

        image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("无法解码当前画面")
        features = [self.encoder.encode(crop) for crop in multi_crops(image)]
        return self.index.match(
            features, zone_id, int(self.settings.get("top_k", 3)),
            float(self.settings.get("min_similarity", 0.82)),
            float(self.settings.get("min_margin", 0.04)),
        )


def resolve_reference(config_path: Path, value: str) -> Path:
    path = Path(os.path.expanduser(value))
    return path if path.is_absolute() else config_path.parent / path


def build_index(config_path: Path) -> FeatureIndex:
    config_path = Path(config_path).resolve()
    with config_path.open("r", encoding="utf-8") as source:
        config = yaml.safe_load(source)
    settings = dict(config["exhibit_recognition"])
    encoder = YoloEmbedder(
        settings["model"], int(settings.get("image_size", 224)),
        half=bool(settings.get("half", True)),
    )
    exhibit_ids, names, zones, centroids = [], [], [], []
    for exhibit_id, exhibit in config.get("catalog", {}).get("exhibits", {}).items():
        paths = [resolve_reference(config_path, value) for value in exhibit.get("reference_images", [])]
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            raise ValueError("展品 {} 缺少参考图片：{}".format(exhibit_id, "，".join(missing)))
        if not paths:
            continue
        features = [encoder.encode_path(path) for path in paths]
        exhibit_ids.append(str(exhibit_id))
        names.append(str(exhibit.get("name", exhibit_id)))
        zones.append(str(exhibit.get("zone_id", "")))
        centroids.append(normalize(np.mean(np.stack(features), axis=0)))
    if not exhibit_ids:
        raise ValueError("museum_config.yaml 中没有带 reference_images 的展品")
    index = FeatureIndex(exhibit_ids, names, zones, np.stack(centroids))
    index.save(resolve_reference(config_path, settings["index"]), {
        "model": settings["model"], "image_size": settings.get("image_size", 224),
        "exhibit_count": len(exhibit_ids),
    })
    return index


def main() -> int:
    parser = argparse.ArgumentParser(description="展品轻量视觉特征工具")
    parser.add_argument("action", choices=("build", "match"))
    parser.add_argument("--config", default=str(Path(__file__).with_name("museum_config.yaml")))
    parser.add_argument("--image", help="match 时使用的本地图片")
    parser.add_argument("--zone")
    args = parser.parse_args()
    try:
        config_path = Path(args.config).expanduser()
        if args.action == "build":
            index = build_index(config_path)
            print("FEATURE_INDEX_OK exhibits={}".format(len(index.exhibit_ids)))
            return 0
        if not args.image:
            raise ValueError("match 需要 --image")
        with config_path.open("r", encoding="utf-8") as source:
            settings = yaml.safe_load(source)["exhibit_recognition"]
        index_path = Path(os.path.expanduser(settings["index"]))
        if not index_path.is_absolute():
            settings["index"] = str(config_path.resolve().parent / index_path)
        recognizer = ExhibitRecognizer(settings)
        jpeg = Path(args.image).expanduser().read_bytes()
        result = recognizer.match_jpeg(jpeg, args.zone)
        print(json.dumps({
            "accepted": result.accepted,
            "reason": result.reason,
            "margin": result.margin,
            "candidates": [candidate.__dict__ for candidate in result.candidates],
        }, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print("错误：{}".format(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

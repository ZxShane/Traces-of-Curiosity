#!/usr/bin/env python3
"""Edge interest gating, privacy-aware snapshots and asynchronous cloud review."""

import base64
import json
import os
import queue
import threading
import time
import urllib.error
import urllib.request
import uuid
import re
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


def _bounded_score(value: Any, default: float = 0.0) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return default


def load_env_file(path: Path) -> None:
    """Load KEY=VALUE settings without overwriting the process environment."""
    path = Path(path).expanduser()
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)


def endpoint_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/v1"):
        return base + "/chat/completions"
    return base + "/v1/chat/completions"


@dataclass
class InterestCandidate:
    subject: str
    exhibit_id: str
    score: float
    reasons: List[str]
    frame_index: int


class InterestGate:
    """Conservative edge gate; it never infers emotion or personality."""

    def __init__(self, config: Dict[str, Any]):
        self.threshold = _bounded_score(config.get("edge_threshold", 0.65), 0.65)
        self.cooldown = max(0.0, float(config.get("per_exhibit_cooldown_seconds", 90.0)))
        self.minimum_dwell = max(0.0, float(config.get("minimum_dwell_seconds", 8.0)))
        self._last_capture: Dict[str, float] = {}

    def evaluate(
        self, event: Dict[str, Any], dwell_seconds: float, target_recent: bool,
        now: Optional[float] = None,
    ) -> Optional[InterestCandidate]:
        if not target_recent or not bool(event.get("child_present", False)):
            return None
        exhibit_id = str(event.get("exhibit_id") or "").strip()
        subject = str(event.get("interest_subject") or "").strip()
        if not exhibit_id or not subject:
            return None

        facing = bool(event.get("child_facing_exhibit", False))
        if not facing or dwell_seconds < self.minimum_dwell:
            return None

        reasons = [str(item).strip() for item in event.get("interest_reasons", []) if str(item).strip()]
        model_score = _bounded_score(event.get("interest_score", 0.0))
        evidence_score = 0.0
        evidence_score += 0.45
        if reasons:
            evidence_score += min(0.30, 0.10 * len(reasons))
        score = max(model_score, min(1.0, evidence_score))
        if score < self.threshold:
            return None

        current = time.monotonic() if now is None else float(now)
        if current - self._last_capture.get(exhibit_id, float("-inf")) < self.cooldown:
            return None
        try:
            frame_index = int(event.get("interest_frame_index", -1))
        except (TypeError, ValueError):
            frame_index = -1
        return InterestCandidate(subject, exhibit_id, score, reasons, frame_index)

    def mark_captured(self, exhibit_id: str, now: Optional[float] = None) -> None:
        current = time.monotonic() if now is None else float(now)
        self._last_capture[str(exhibit_id)] = current

    def capture_allowed(self, exhibit_id: str, now: Optional[float] = None) -> bool:
        current = time.monotonic() if now is None else float(now)
        return current - self._last_capture.get(str(exhibit_id), float("-inf")) >= self.cooldown


class SpeechProsodyTracker:
    """Extract weak relative speech cues; never treats tone alone as interest."""

    def __init__(self):
        self.energy_dbfs: Optional[float] = None
        self.speech_rate: Optional[float] = None

    def analyze(self, samples: Any, sample_rate: int, transcript: str) -> Dict[str, Any]:
        import numpy as np

        audio = np.asarray(samples, dtype="float32").reshape(-1)
        duration = len(audio) / float(max(1, sample_rate))
        rms = float(np.sqrt(np.mean(np.square(audio)) + 1e-12)) if len(audio) else 0.0
        energy = max(-60.0, 20.0 * __import__("math").log10(max(rms, 1e-6)))
        spoken_chars = len(re.sub(r"[\s，。！？、,.!?：:；;]", "", transcript))
        rate = spoken_chars / max(0.25, duration)
        energy_delta = 0.0 if self.energy_dbfs is None else energy - self.energy_dbfs
        rate_ratio = 1.0 if not self.speech_rate else rate / max(0.1, self.speech_rate)
        cues: List[str] = []
        if self.energy_dbfs is not None and energy_delta >= 4.0:
            cues.append("音量较个人近期基线升高")
        if self.speech_rate is not None and rate_ratio >= 1.25:
            cues.append("语速较个人近期基线加快")
        bonus = min(0.10, 0.04 * len(cues))
        alpha = 0.2
        self.energy_dbfs = energy if self.energy_dbfs is None else (1 - alpha) * self.energy_dbfs + alpha * energy
        self.speech_rate = rate if self.speech_rate is None else (1 - alpha) * self.speech_rate + alpha * rate
        return {
            "duration_seconds": round(duration, 3), "energy_dbfs": round(energy, 2),
            "energy_delta_db": round(energy_delta, 2), "speech_rate_cps": round(rate, 2),
            "speech_rate_ratio": round(rate_ratio, 2), "tone_cues": cues,
            "tone_bonus": round(bonus, 3),
        }


class DialogueInterestGate:
    """Fuse explicit language, repeated curiosity and weak prosody evidence."""

    EXPLICIT = re.compile(r"(我.{0,3}(喜欢|感兴趣)|太酷|真酷|好有趣|好好玩|好厉害|还想看|再看一会|想了解|再讲讲)")
    CURIOUS = re.compile(r"(为什么|怎么做到|怎么工作|什么原理|里面是什么|还能|还有什么|能不能再讲|可以再讲)")

    def __init__(self, config: Dict[str, Any]):
        self.threshold = _bounded_score(config.get("dialogue_threshold", 0.70), 0.70)
        self.allow_unverified_explicit = bool(config.get("allow_unverified_explicit", True))
        self.window_seconds = max(10.0, float(config.get("question_window_seconds", 180.0)))
        self.questions: Dict[str, deque] = defaultdict(deque)

    def evaluate(
        self, signal: Dict[str, Any], exhibit_id: Optional[str], exhibit_name: str,
        now: Optional[float] = None,
    ) -> Optional[InterestCandidate]:
        transcript = str(signal.get("transcript") or "").strip()
        if not transcript:
            return None
        current = time.monotonic() if now is None else float(now)
        key = str(exhibit_id or "dialogue_interest")
        reasons: List[str] = []
        explicit = bool(self.EXPLICIT.search(transcript))
        curious = bool(self.CURIOUS.search(transcript))
        score = 0.0
        if explicit:
            score = 0.85
            reasons.append("孩子明确表达喜欢或希望继续了解")
        elif curious:
            score = 0.62
            reasons.append("孩子主动追问原理或更多细节")
        elif "?" in transcript or "？" in transcript:
            score = 0.45
            reasons.append("孩子提出相关问题")
        if score <= 0.0:
            return None

        history = self.questions[key]
        while history and current - history[0] > self.window_seconds:
            history.popleft()
        history.append(current)
        if len(history) >= 2:
            score += min(0.20, 0.10 * (len(history) - 1))
            reasons.append("短时间内连续追问同一展品")

        prosody = dict(signal.get("prosody") or {})
        tone_bonus = min(0.10, _bounded_score(prosody.get("tone_bonus", 0.0)))
        if tone_bonus:
            score += tone_bonus
            reasons.extend(str(item) for item in prosody.get("tone_cues", []) if str(item))

        speaker_verified = bool(signal.get("speaker_verified", False))
        if not speaker_verified and not (explicit and self.allow_unverified_explicit):
            score = min(score, self.threshold - 0.01)
            reasons.append("说话人尚未通过目标声纹验证")
        score = min(1.0, score)
        if score < self.threshold:
            return None
        subject = exhibit_name.strip() or str(signal.get("subject_hint") or "").strip() or transcript[:30]
        return InterestCandidate(subject, key, score, reasons, -1)


class InterestPhotoStore:
    def __init__(self, directory: Path):
        self.directory = Path(directory).expanduser()

    def save(self, jpeg: bytes, captured_at: Optional[datetime] = None) -> Path:
        if not jpeg:
            raise ValueError("兴趣照片为空")
        captured_at = captured_at or datetime.now(timezone.utc)
        day = captured_at.strftime("%Y-%m-%d")
        target_dir = self.directory / day
        target_dir.mkdir(parents=True, exist_ok=True)
        name = "interest_{}_{}.jpg".format(
            captured_at.strftime("%Y%m%dT%H%M%S_%fZ"), uuid.uuid4().hex[:8]
        )
        final_path = target_dir / name
        temporary = target_dir / ("." + name + ".part")
        with temporary.open("xb") as destination:
            destination.write(jpeg)
            destination.flush()
            os.fsync(destination.fileno())
        temporary.replace(final_path)
        return final_path


@dataclass
class CloudReviewTask:
    moment_id: str
    images: Any
    context: Dict[str, Any]

    def normalized_images(self) -> List[bytes]:
        if isinstance(self.images, (bytes, bytearray)):
            return [bytes(self.images)]
        return [bytes(value) for value in self.images if value]


@dataclass
class CloudReviewResult:
    moment_id: str
    status: str
    confirmed: bool
    confidence: float
    subject: str
    reason: str
    caption: str
    frame_index: int = -1
    interest_intent: str = "none"
    strong_evidence_count: int = 0


def validate_semantic_interest(
    parsed: Dict[str, Any], confirmation_threshold: float,
) -> tuple:
    """Enforce semantic evidence requirements outside the model prompt."""
    intent = str(parsed.get("interest_intent") or "none").strip().lower()
    try:
        evidence_count = max(0, int(parsed.get("strong_evidence_count", 0)))
    except (TypeError, ValueError):
        evidence_count = 0
    supporting = parsed.get("supporting_evidence", [])
    if isinstance(supporting, list):
        evidence_count = max(evidence_count, len([
            item for item in supporting if str(item).strip()
        ]))
    confidence = _bounded_score(parsed.get("confidence", 0.0))
    minimum = 1 if intent == "explicit_preference" else 2
    allowed = {"explicit_preference", "sustained_curiosity", "repeated_engagement"}
    confirmed = (
        bool(parsed.get("confirmed", False)) and confidence >= confirmation_threshold
        and intent in allowed and evidence_count >= minimum
    )
    return confirmed, confidence, intent, evidence_count


def cloud_review_prompt(context: Dict[str, Any]) -> str:
    return """你是儿童参观兴趣事件的复核器。请综合照片、明确语言、连续提问和端侧行为证据判断。
图片按时间顺序编号为0到N-1，来自同一个约30秒窗口。孩子明确说喜欢、想继续看或针对同一对象
连续追问时，即使图片里暂时看不到孩子，也可以确认兴趣。
语气、音量和语速只能作为弱辅助证据，不能单独确认。不能通过面部表情猜测内心、性格或敏感属性。

必须先做语义意图分类：
- explicit_preference：明确说喜欢、感兴趣或想继续看；一条明确表达可作为强证据。
- sustained_curiosity：围绕同一对象持续追问；至少需要两条独立证据，例如两次相关追问，或追问加持续观察。
- repeated_engagement：离开后返回、重复互动；至少需要两条独立证据。
- information_request：单次普通知识问题，例如“这是什么”“它有多高”，不能确认兴趣。
- navigation_or_help：厕所、出口、喝水、求助或安全问题，不能确认兴趣。
- clarification：要求重复、没听清或澄清机器人回答，不能确认兴趣。
- social_or_unrelated：社交闲聊或无关话题，不能确认兴趣。

一次提问、一次路过、一次看向、单独的语气变化或仅有历史偏好都不足以确认当前兴趣。
检索记忆必须与当前对象和当前行为语义相关，不能因为数据库里存在某个偏好就自动确认。
只输出JSON：
strong_evidence_count必须等于supporting_evidence中互相独立的证据条数；例如当前相关追问加30秒前
同一对象的相关追问是2条，不能合并成1条。
只输出：
{{"confirmed":false,"confidence":0.0,"interest_intent":"information_request",
"strong_evidence_count":0,"supporting_evidence":[],"counter_evidence":[],
"subject":"","reason":"简短证据说明","caption":"客观描述最佳留存帧，不猜测情绪",
"best_frame_index":-1}}
端侧上下文：{}""".format(json.dumps(context, ensure_ascii=False))


def request_cloud_review(config: Dict[str, Any], task: CloudReviewTask) -> CloudReviewResult:
    env_file = str(config.get("env_file", "")).strip()
    if env_file:
        load_env_file(Path(env_file))
    url = str(config.get("url", "")).strip()
    model = str(config.get("model", "")).strip()
    key_env = str(config.get("api_key_env", "MUSEUM_CLOUD_API_KEY")).strip()
    api_key = os.environ.get(key_env, "").strip()
    if not url or not model or not api_key:
        raise RuntimeError("云端兴趣复核缺少 url、model 或环境变量 {}".format(key_env))
    images = task.normalized_images()
    if not images:
        raise RuntimeError("云端兴趣复核没有可用图片")
    content: List[Dict[str, Any]] = [
        {"type": "text", "text": cloud_review_prompt(task.context)}
    ]
    for index, image in enumerate(images):
        content.extend([
            {"type": "text", "text": "关键帧 {}".format(index)},
            {"type": "image_url", "image_url": {
                "url": "data:image/jpeg;base64," + base64.b64encode(image).decode("ascii")
            }},
        ])
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": int(config.get("max_tokens", 300)),
        "temperature": 0.0,
        "stream": False,
    }
    request = urllib.request.Request(
        endpoint_url(url),
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Content-Type": "application/json", "Accept": "application/json",
            "Authorization": "Bearer " + api_key,
            "User-Agent": "xiaopai-vlm-client/1.0",
        },
        method="POST",
    )
    try:
        timeout = float(config.get("timeout_seconds", 30.0))
        if bool(config.get("use_proxy", False)):
            response_context = urllib.request.urlopen(request, timeout=timeout)
        else:
            # Explicit direct connection: ignore http_proxy/https_proxy/all_proxy
            # inherited from the shell or VPN tooling.
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            response_context = opener.open(request, timeout=timeout)
        with response_context as response:
            body = json.loads(response.read().decode("utf-8"))
        text = str(body["choices"][0]["message"]["content"])
        start, end = text.find("{"), text.rfind("}")
        parsed = json.loads(text[start:end + 1])
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            "云端兴趣复核失败 HTTP {}：{}".format(exc.code, detail[:500])
        ) from exc
    except (urllib.error.URLError, KeyError, IndexError, ValueError) as exc:
        raise RuntimeError("云端兴趣复核失败：{}".format(exc)) from exc
    confirmed, confidence, interest_intent, evidence_count = validate_semantic_interest(
        parsed, _bounded_score(config.get("confirmation_threshold", 0.7), 0.7)
    )
    try:
        frame_index = int(parsed.get("best_frame_index", -1))
    except (TypeError, ValueError):
        frame_index = -1
    if frame_index < 0 or frame_index >= len(images):
        frame_index = len(images) - 1
    return CloudReviewResult(
        task.moment_id, "confirmed" if confirmed else "rejected", confirmed, confidence,
        str(parsed.get("subject") or task.context.get("subject") or "").strip(),
        str(parsed.get("reason") or "").strip(), str(parsed.get("caption") or "").strip(),
        frame_index, interest_intent, evidence_count,
    )


class CloudInterestReviewer:
    """One background worker; ROS and SQLite remain on the main thread."""

    def __init__(
        self, config: Dict[str, Any],
        transport: Callable[[Dict[str, Any], CloudReviewTask], CloudReviewResult] = request_cloud_review,
    ):
        self.config = dict(config)
        self.enabled = bool(self.config.get("enabled", False))
        self.transport = transport
        self.tasks: "queue.Queue[Optional[CloudReviewTask]]" = queue.Queue(maxsize=8)
        self.results: "queue.Queue[CloudReviewResult]" = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        if self.enabled:
            self._thread = threading.Thread(target=self._run, name="cloud-interest-review", daemon=True)
            self._thread.start()

    def submit(self, task: CloudReviewTask) -> bool:
        if not self.enabled:
            return False
        try:
            self.tasks.put_nowait(task)
            return True
        except queue.Full:
            return False

    def drain(self) -> List[CloudReviewResult]:
        values: List[CloudReviewResult] = []
        while True:
            try:
                values.append(self.results.get_nowait())
            except queue.Empty:
                return values

    def _run(self) -> None:
        while True:
            task = self.tasks.get()
            if task is None:
                return
            try:
                result = self.transport(self.config, task)
            except Exception as exc:
                result = CloudReviewResult(
                    task.moment_id, "error", False, 0.0,
                    str(task.context.get("subject") or ""), str(exc), "", -1,
                )
            self.results.put(result)

    def close(self) -> None:
        if self._thread is None:
            return
        try:
            self.tasks.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=2.0)

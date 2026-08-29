#!/usr/bin/env python3
"""Build an evidence-grounded parent report from Episode Memory rows."""

import json
import os
import queue
import re
import threading
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional


CHINA_TZ = timezone(timedelta(hours=8))


def _parse_time(value: Any, fallback: Optional[datetime] = None) -> datetime:
    text = str(value or "").strip().replace("Z", "+00:00")
    try:
        result = datetime.fromisoformat(text)
    except ValueError:
        return fallback or datetime.now(timezone.utc)
    if result.tzinfo is None:
        result = result.replace(tzinfo=timezone.utc)
    return result.astimezone(timezone.utc)


def _unique(values: Iterable[str], limit: int = 8) -> List[str]:
    result = []
    seen = set()
    for raw in values:
        value = str(raw or "").strip()
        key = re.sub(r"\s+", "", value).lower()
        if not value or key in seen:
            continue
        seen.add(key)
        result.append(value)
        if len(result) >= limit:
            break
    return result


def _exhibit_name(exhibit_id: Any, catalog: Dict[str, Any]) -> str:
    key = str(exhibit_id or "").strip()
    if not key:
        return ""
    exhibit = dict(catalog.get("exhibits", {}).get(key, {}))
    return str(exhibit.get("name") or key).strip()


def _child_question(transcript: Any) -> str:
    text = str(transcript or "").strip()
    if not text:
        return ""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    child_lines = [
        re.sub(r"^(孩子|用户|小朋友)\s*[：:]\s*", "", line).strip()
        for line in lines
        if re.match(r"^(孩子|用户|小朋友)\s*[：:]", line)
    ]
    candidates = child_lines or lines
    for line in candidates:
        if "？" in line or "?" in line:
            return line[:160]
    return ""


def build_cognitive_report(
    memory: Dict[str, Any], catalog: Optional[Dict[str, Any]] = None,
    generated_at: Optional[datetime] = None,
) -> Dict[str, Any]:
    catalog = dict(catalog or {})
    visit = dict(memory.get("visit") or {})
    events = [dict(item) for item in memory.get("events", [])]
    progress = [dict(item) for item in memory.get("progress", [])]
    preferences = [dict(item) for item in memory.get("preferences", [])]
    moments = [
        dict(item) for item in memory.get("interest_moments", [])
        if str(item.get("cloud_status") or "") == "confirmed"
    ]
    now = generated_at or datetime.now(timezone.utc)
    started = _parse_time(visit.get("started_at"), now)
    ended = _parse_time(visit.get("ended_at"), now) if visit.get("ended_at") else now
    duration_minutes = max(0, int(round((ended - started).total_seconds() / 60.0)))

    preference_themes = [str(item.get("statement") or "") for item in preferences]
    moment_themes = [
        str(item.get("cloud_subject") or item.get("subject") or "") for item in moments
    ]
    progress_themes = [_exhibit_name(item.get("exhibit_id"), catalog) for item in progress]
    themes = _unique(preference_themes + moment_themes + progress_themes, limit=6)

    question = ""
    question_at = ""
    question_exhibit = ""
    question_count = 0
    for event in events:
        found = _child_question(event.get("speech_transcript"))
        if found:
            question_count += 1
            question = found
            question_at = _parse_time(event.get("started_at"), now).astimezone(CHINA_TZ).strftime("%H:%M")
            question_exhibit = _exhibit_name(event.get("exhibit_id"), catalog)

    route = _unique(
        [_exhibit_name(item.get("exhibit_id"), catalog) for item in events]
        + [_exhibit_name(item.get("exhibit_id"), catalog) for item in progress],
        limit=8,
    )
    total_questions = max(question_count, sum(max(0, int(item.get("question_count", 0))) for item in progress))
    longest_dwell = max([float(item.get("dwell_seconds", 0.0)) for item in progress] + [0.0])

    observations = []
    if total_questions:
        observations.append({
            "title": "用提问把观察推进到原因",
            "detail": "本次参观记录到 {} 次提问或追问，说明孩子不只停留在‘看见’，还会继续询问结构、原因或变化。".format(total_questions),
            "evidence": "来自对话记录与展品问答进度",
        })
    if len(route) >= 2:
        observations.append({
            "title": "会在不同对象之间建立联系",
            "detail": "孩子的探索路线连接了{}，呈现出从单个细节向相似对象扩展的观察方式。".format("、".join(route[:4])),
            "evidence": "来自展区识别与参观路线",
        })
    if moments:
        observations.append({
            "title": "兴趣由多种证据共同确认",
            "detail": "系统确认了 {} 个高置信兴趣时刻，主题包括{}；它们经过画面、交流和连续行为联合复核。".format(
                len(moments), "、".join(_unique(moment_themes, limit=4)) or "现场展品"
            ),
            "evidence": "来自多模态兴趣复核与智能抓拍",
        })
    if preferences:
        observations.append({
            "title": "已经形成可继续发展的偏好线索",
            "detail": "当前较稳定的偏好线索是：{}。这些结论只保留有事件证据支持的内容。".format(
                "、".join(_unique(preference_themes, limit=4))
            ),
            "evidence": "来自 Episode Memory 的跨事件归纳",
        })
    if not observations:
        observations.append({
            "title": "认知地图正在形成",
            "detail": "当前证据仍较少。随着孩子继续观察、提问和选择路线，报告会自动补充，并避免把一次普通提问误判为稳定兴趣。",
            "evidence": "等待更多连续事件",
        })
    observations = observations[:4]

    zones = _unique([str(item.get("zone_id") or "") for item in events], limit=20)
    summary = "本次参观已记录 {} 个事件、{} 个确认兴趣时刻和 {} 次提问，认知地图依据真实交流、路线与持续行为生成。".format(
        len(events), len(moments), total_questions
    )
    visit_id = str(visit.get("visit_id") or "visit_unknown")
    return {
        "schema_version": 1,
        "visit_id": visit_id,
        "report_id": "HOQIJ-I / {}".format(visit_id[-6:].upper()),
        "generated_at": now.astimezone(timezone.utc).isoformat(),
        "visit_date": started.astimezone(CHINA_TZ).strftime("%Y.%m.%d"),
        "duration_minutes": duration_minutes,
        "summary": summary,
        "themes": themes,
        "core_question": question,
        "core_question_context": "{}{}".format(
            question_at,
            "，在{}前".format(question_exhibit) if question_exhibit else "",
        ).strip("，"),
        "observations": observations,
        "route": route,
        "stats": {
            "event_count": len(events),
            "confirmed_interest_count": len(moments),
            "question_count": total_questions,
            "exhibit_count": len(route),
            "zone_count": len(zones),
            "longest_dwell_seconds": round(longest_dwell, 1),
        },
    }


def compact_report_json(report: Dict[str, Any]) -> str:
    return json.dumps(report, ensure_ascii=False, separators=(",", ":"))


def _load_env(path: Any) -> None:
    env_path = Path(str(path or "")).expanduser()
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)


def _endpoint(base_url: str) -> str:
    base = base_url.rstrip("/")
    return base + "/chat/completions" if base.endswith("/v1") else base + "/v1/chat/completions"


def _evidence_items(memory: Dict[str, Any], catalog: Dict[str, Any]) -> List[Dict[str, Any]]:
    items = []
    for event in memory.get("events", [])[-60:]:
        event = dict(event)
        text = "{} {}".format(event.get("caption") or "", event.get("speech_transcript") or "").strip()
        if text:
            items.append({
                "evidence_id": str(event.get("event_id") or ""), "type": "event",
                "time": str(event.get("started_at") or ""),
                "exhibit": _exhibit_name(event.get("exhibit_id"), catalog),
                "text": text[:900],
            })
    for moment in memory.get("interest_moments", []):
        moment = dict(moment)
        if str(moment.get("cloud_status") or "") != "confirmed":
            continue
        items.append({
            "evidence_id": "interest:" + str(moment.get("moment_id") or ""),
            "type": "confirmed_interest", "time": str(moment.get("captured_at") or ""),
            "exhibit": _exhibit_name(moment.get("exhibit_id"), catalog),
            "text": "{}；{}；{}".format(
                moment.get("cloud_subject") or moment.get("subject") or "",
                moment.get("cloud_caption") or "", moment.get("cloud_reason") or "",
            )[:900],
        })
    for preference in memory.get("preferences", []):
        preference = dict(preference)
        items.append({
            "evidence_id": "preference:" + str(preference.get("preference_id") or ""),
            "type": "supported_preference", "time": str(preference.get("updated_at") or ""),
            "exhibit": "", "text": str(preference.get("statement") or "")[:500],
        })
    for progress in memory.get("progress", []):
        progress = dict(progress)
        exhibit_id = str(progress.get("exhibit_id") or "")
        items.append({
            "evidence_id": "progress:" + exhibit_id, "type": "visit_progress",
            "time": str(progress.get("updated_at") or ""),
            "exhibit": _exhibit_name(exhibit_id, catalog),
            "text": "停留{}秒，提问{}次，讲解进度{}".format(
                progress.get("dwell_seconds", 0), progress.get("question_count", 0),
                progress.get("narration_step", 0),
            ),
        })
    return [item for item in items if item["evidence_id"]]


def _report_prompt(base: Dict[str, Any], evidence: List[Dict[str, Any]]) -> str:
    return """你是儿童博物馆参观认知报告分析器。请基于提供的证据，归纳孩子如何观察、提问、比较和形成兴趣。
不得诊断性格、能力、心理状态、敏感属性；不得把一次普通提问写成稳定偏好；不得添加证据中没有的展品、话语或行为。
每个主题和洞察都必须引用至少一个 evidence_id。若证据不足，宁可少写。
输出一个 JSON 对象：
{{"summary":"150字以内的总体总结","themes":[{{"label":"短主题","evidence_ids":["..."]}}],
"observations":[{{"title":"洞察标题","detail":"有证据、适合家长阅读的说明","evidence_ids":["..."]}}],
"parent_suggestions":["回家后可以继续聊的问题或活动，最多3条"]}}
本地事实底稿：{}
证据：{}""".format(
        json.dumps(base, ensure_ascii=False), json.dumps(evidence, ensure_ascii=False)
    )


@dataclass
class CognitiveReportTask:
    visit_id: str
    memory: Dict[str, Any]
    catalog: Dict[str, Any]


@dataclass
class CognitiveReportResult:
    visit_id: str
    report: Dict[str, Any]
    status: str
    error: str = ""


def request_model_report(config: Dict[str, Any], task: CognitiveReportTask) -> CognitiveReportResult:
    base = build_cognitive_report(task.memory, task.catalog)
    _load_env(config.get("env_file", ""))
    url = str(config.get("url") or "").strip()
    model = str(config.get("model") or "").strip()
    key_name = str(config.get("api_key_env") or "OPENAI_NEXT_API_KEY").strip()
    api_key = os.environ.get(key_name, "").strip()
    if not url or not model or not api_key:
        return CognitiveReportResult(task.visit_id, base, "fallback", "模型配置不完整")
    evidence = _evidence_items(task.memory, task.catalog)
    if not evidence:
        return CognitiveReportResult(task.visit_id, base, "insufficient_evidence")
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": _report_prompt(base, evidence)}],
        "max_tokens": int(config.get("max_tokens", 900)),
        "temperature": float(config.get("temperature", 0.1)),
        "stream": False,
    }
    request = urllib.request.Request(
        _endpoint(url), data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json",
                 "Authorization": "Bearer " + api_key,
                 "User-Agent": "xiaopai-cognitive-report/1.0"}, method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=float(config.get("timeout_seconds", 90))) as response:
            body = json.loads(response.read().decode("utf-8"))
        text = str(body["choices"][0]["message"]["content"])
        start, end = text.find("{"), text.rfind("}")
        parsed = json.loads(text[start:end + 1])
    except (urllib.error.URLError, urllib.error.HTTPError, KeyError, IndexError, ValueError, json.JSONDecodeError) as exc:
        return CognitiveReportResult(task.visit_id, base, "fallback", str(exc)[:500])

    allowed = {item["evidence_id"] for item in evidence}
    source_by_id = {item["evidence_id"]: item for item in evidence}
    themes = []
    for item in parsed.get("themes", []) if isinstance(parsed.get("themes"), list) else []:
        if not isinstance(item, dict):
            continue
        ids = [str(value) for value in item.get("evidence_ids", []) if str(value) in allowed]
        label = str(item.get("label") or "").strip()[:40]
        if label and ids:
            themes.append(label)
    if themes:
        base["themes"] = _unique(themes, limit=6)

    observations = []
    for item in parsed.get("observations", []) if isinstance(parsed.get("observations"), list) else []:
        if not isinstance(item, dict):
            continue
        ids = _unique([str(value) for value in item.get("evidence_ids", []) if str(value) in allowed], 6)
        title = str(item.get("title") or "").strip()[:80]
        detail = str(item.get("detail") or "").strip()[:500]
        if title and detail and ids:
            kinds = _unique([source_by_id[value]["type"] for value in ids], 4)
            observations.append({
                "title": title, "detail": detail,
                "evidence": "模型引用：" + "、".join(kinds), "evidence_ids": ids,
            })
    if observations:
        base["observations"] = observations[:4]
    summary = str(parsed.get("summary") or "").strip()[:500]
    if summary and observations:
        base["summary"] = summary
    suggestions = _unique([
        str(value).strip()[:160] for value in parsed.get("parent_suggestions", [])
    ], 3) if isinstance(parsed.get("parent_suggestions"), list) else []
    base["parent_suggestions"] = suggestions
    base["analysis_source"] = "cloud_model_with_evidence_guard"
    return CognitiveReportResult(task.visit_id, base, "model_confirmed")


class CloudCognitiveReportGenerator:
    """Low-frequency background model call; never blocks the robot main loop."""

    def __init__(
        self, config: Dict[str, Any],
        transport: Callable[[Dict[str, Any], CognitiveReportTask], CognitiveReportResult] = request_model_report,
    ):
        self.config = dict(config)
        self.enabled = bool(self.config.get("enabled", False))
        self.transport = transport
        self.tasks = queue.Queue(maxsize=1)
        self.results = queue.Queue()
        self._thread = None
        if self.enabled:
            self._thread = threading.Thread(target=self._run, name="cognitive-report-model", daemon=True)
            self._thread.start()

    def submit(self, task: CognitiveReportTask) -> bool:
        if not self.enabled:
            return False
        try:
            self.tasks.put_nowait(task)
            return True
        except queue.Full:
            return False

    def drain(self) -> List[CognitiveReportResult]:
        values = []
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
                report = build_cognitive_report(task.memory, task.catalog)
                result = CognitiveReportResult(task.visit_id, report, "fallback", str(exc)[:500])
            self.results.put(result)

    def close(self) -> None:
        if self._thread is None:
            return
        try:
            self.tasks.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=2.0)

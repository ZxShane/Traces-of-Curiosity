#!/usr/bin/env python3
"""Small OpenAI-compatible client for the local multimodal Qwen server."""

import base64
import json
import re
import urllib.error
import urllib.request
from typing import Any, Dict, Iterable, List


def image_part(jpeg: bytes) -> Dict[str, Any]:
    encoded = base64.b64encode(jpeg).decode("ascii")
    return {
        "type": "image_url",
        "image_url": {"url": "data:image/jpeg;base64," + encoded},
    }


def build_payload(
    prompt: str, images: Iterable[bytes], model: str = "qwen3.5-2b",
    max_tokens: int = 320, temperature: float = 0.1,
) -> Dict[str, Any]:
    content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
    content.extend(image_part(image) for image in images)
    return {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def request_json(url: str, payload: Dict[str, Any], timeout: float = 90.0) -> Dict[str, Any]:
    request = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError("本地 Qwen 请求失败 HTTP {}: {}".format(exc.code, detail[:500])) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError("无法连接本地 Qwen: {}".format(exc.reason)) from exc


def response_text(response: Dict[str, Any]) -> str:
    try:
        content = response["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("本地 Qwen 返回格式异常") from exc
    return str(content).strip()


def parse_json_object(text: str) -> Dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end < start:
        raise ValueError("模型没有返回 JSON 对象")
    value = json.loads(cleaned[start:end + 1])
    if not isinstance(value, dict):
        raise ValueError("模型结果不是 JSON 对象")
    return value

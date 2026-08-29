#!/usr/bin/env python3
"""Non-blocking, direct uploader for confirmed parent-portal interest moments."""

import base64
import json
import os
import queue
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional


def load_env_file(path: Path) -> None:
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


@dataclass
class ParentPortalMoment:
    moment_id: str
    photo_path: Path
    metadata: Dict[str, Any]


@dataclass
class ParentPortalReport:
    visit_id: str
    report: Dict[str, Any]


class ParentPortalUploader:
    """Uploads confirmed moments on a worker thread without using proxy variables."""

    def __init__(self, config: Dict[str, Any], logger=None):
        self.enabled = bool(config.get("enabled", False))
        self.url = str(config.get("url", "")).rstrip("/")
        self.timeout = max(2.0, float(config.get("timeout_seconds", 20.0)))
        self.logger = logger
        load_env_file(Path(str(config.get("env_file", "~/.env"))))
        token_name = str(config.get("upload_token_env", "PARENT_PORTAL_UPLOAD_TOKEN"))
        self.token = os.environ.get(token_name, "").strip()
        token_file = str(config.get("upload_token_file", "")).strip()
        if not self.token and token_file:
            path = Path(token_file).expanduser()
            if path.is_file():
                self.token = path.read_text(encoding="utf-8").strip()
        if not self.url or not self.token:
            self.enabled = False
        self._queue = queue.Queue(maxsize=32)
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._thread = None
        if self.enabled:
            self._thread = threading.Thread(
                target=self._run, name="parent-portal-upload", daemon=True
            )
            self._thread.start()

    def submit(self, moment: ParentPortalMoment) -> bool:
        if not self.enabled:
            return False
        try:
            self._queue.put_nowait(moment)
            return True
        except queue.Full:
            self._log("warn", "Parent portal upload queue is full")
            return False

    def submit_report(self, report: ParentPortalReport) -> bool:
        if not self.enabled:
            return False
        try:
            self._queue.put_nowait(report)
            return True
        except queue.Full:
            self._log("warn", "Parent portal upload queue is full")
            return False

    def _log(self, level: str, message: str, *args) -> None:
        if self.logger is None:
            return
        method = getattr(self.logger, "log" + level, None)
        if method:
            method(message, *args)

    def _upload(self, moment: ParentPortalMoment) -> None:
        photo = moment.photo_path.expanduser().read_bytes()
        payload = dict(moment.metadata)
        payload["moment_id"] = moment.moment_id
        payload["photo_base64"] = base64.b64encode(photo).decode("ascii")
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        request = urllib.request.Request(
            self.url,
            data=body,
            method="POST",
            headers={
                "Authorization": "Bearer " + self.token,
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )
        with self._opener.open(request, timeout=self.timeout) as response:
            if response.status not in (200, 201):
                raise RuntimeError("parent portal returned HTTP {}".format(response.status))

    def _upload_report(self, report: ParentPortalReport) -> None:
        endpoint = self.url[:-len("/moments")] + "/reports" \
            if self.url.endswith("/moments") else self.url.rstrip("/") + "/reports"
        body = json.dumps(
            {"visit_id": report.visit_id, "report": report.report},
            ensure_ascii=False, separators=(",", ":"),
        ).encode("utf-8")
        request = urllib.request.Request(
            endpoint, data=body, method="POST",
            headers={
                "Authorization": "Bearer " + self.token,
                "Content-Type": "application/json", "Accept": "application/json",
            },
        )
        with self._opener.open(request, timeout=self.timeout) as response:
            if response.status not in (200, 201):
                raise RuntimeError("parent portal returned HTTP {}".format(response.status))

    def _run(self) -> None:
        while True:
            moment = self._queue.get()
            if moment is None:
                self._queue.task_done()
                return
            try:
                last_error = None
                for attempt in range(3):
                    try:
                        if isinstance(moment, ParentPortalReport):
                            self._upload_report(moment)
                        else:
                            self._upload(moment)
                        last_error = None
                        break
                    except (OSError, ValueError, RuntimeError, urllib.error.URLError) as exc:
                        last_error = exc
                        if attempt < 2:
                            time.sleep(1.5 * (attempt + 1))
                if last_error is not None:
                    item_id = moment.visit_id if isinstance(moment, ParentPortalReport) else moment.moment_id
                    self._log(
                        "warn", "Parent portal upload failed for %s after retries: %s",
                        item_id, last_error,
                    )
                else:
                    item_id = moment.visit_id if isinstance(moment, ParentPortalReport) else moment.moment_id
                    self._log("info", "Parent portal received item %s", item_id)
            finally:
                self._queue.task_done()

    def close(self) -> None:
        if self._thread is None:
            return
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            return
        self._thread.join(timeout=min(5.0, self.timeout))

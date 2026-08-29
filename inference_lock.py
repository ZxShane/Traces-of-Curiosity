#!/usr/bin/env python3
"""Cross-process lock for the single-slot local Qwen server."""

import fcntl
import os
import uuid
from pathlib import Path
from typing import Optional


INTERACTIVE_PATH = "/tmp/xiaopai_qwen35.interactive"


def _live_interactive(path: Path) -> bool:
    try:
        value = path.read_text(encoding="utf-8").strip().split(":", 1)
        pid = int(value[0])
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        try:
            path.unlink()
        except OSError:
            pass
        return False
    except (OSError, ValueError):
        return False


class InteractivePriority:
    """Tell background inference to yield for an active voice conversation."""

    def __init__(self, path: str = INTERACTIVE_PATH):
        self.path = Path(path)
        self.token = "%d:%s" % (os.getpid(), uuid.uuid4().hex)
        self.active = False

    def activate(self) -> None:
        if self.active:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(self.path.name + ".%d.tmp" % os.getpid())
        temporary.write_text(self.token + "\n", encoding="utf-8")
        os.replace(str(temporary), str(self.path))
        self.active = True

    def deactivate(self) -> None:
        if not self.active:
            return
        try:
            if self.path.read_text(encoding="utf-8").strip() == self.token:
                self.path.unlink()
        except OSError:
            pass
        self.active = False

    def __enter__(self) -> "InteractivePriority":
        self.activate()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.deactivate()


class InferenceLease:
    def __init__(
        self, path: str = "/tmp/xiaopai_qwen35.lock", blocking: bool = True,
        interactive_path: str = INTERACTIVE_PATH,
    ):
        self.path = Path(path)
        self.blocking = blocking
        self.interactive_path = Path(interactive_path)
        self._handle: Optional[object] = None

    def acquire(self) -> bool:
        if not self.blocking and _live_interactive(self.interactive_path):
            return False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = self.path.open("a+")
        flags = fcntl.LOCK_EX
        if not self.blocking:
            flags |= fcntl.LOCK_NB
        try:
            fcntl.flock(handle.fileno(), flags)
        except BlockingIOError:
            handle.close()
            return False
        self._handle = handle
        return True

    def release(self) -> None:
        if self._handle is None:
            return
        fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
        self._handle.close()
        self._handle = None

    def __enter__(self) -> "InferenceLease":
        if not self.acquire():
            raise RuntimeError("端侧 Qwen 正在处理更高优先级任务")
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.release()

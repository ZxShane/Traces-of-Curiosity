#!/usr/bin/env python3
"""Start and supervise the two local inference servers used by XiaoPai."""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List

APP_DIR = Path(__file__).resolve().parent
SHUYU_DIR = Path(os.environ.get("XIAOPAI_SHUYU_DIR", "~/Desktop/shuyu")).expanduser()
RUN_DIR = APP_DIR / "run"
LOG_DIR = APP_DIR / "logs"


def service_specs() -> Dict[str, Dict[str, object]]:
    crisp = SHUYU_DIR / "runtime" / "crispasr" / "build" / "bin" / "crispasr"
    llama = SHUYU_DIR / "runtime" / "llama.cpp" / "build" / "bin" / "llama-server"
    asr_model = SHUYU_DIR / "models" / "asr" / "qwen3-asr-0.6b-q4_k.gguf"
    llm_model = SHUYU_DIR / "models" / "llm" / "Qwen3.5-2B-Q4_K_M.gguf"
    mmproj = SHUYU_DIR / "models" / "llm" / "mmproj-BF16.gguf"
    return {
        "asr": {
            "port": 18181,
            "requires": [crisp, asr_model],
            "command": [
                str(crisp), "--server", "--backend", "qwen3", "-m", str(asr_model),
                "--host", "127.0.0.1", "--port", "18181", "-t", "8",
            ],
        },
        "llm": {
            "port": 18180,
            "requires": [llama, llm_model, mmproj],
            "command": [
                str(llama), "-m", str(llm_model), "--mmproj", str(mmproj),
                "--host", "127.0.0.1", "--port", "18180", "-c", "16384",
                "-t", "8", "-ngl", "99",
                "-np", "1", "--jinja",
            ],
        },
    }


def pid_path(name: str) -> Path:
    return RUN_DIR / (name + ".pid")


def read_pid(name: str) -> int:
    try:
        return int(pid_path(name).read_text(encoding="utf-8").strip())
    except Exception:
        return 0


def process_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        try:
            state = Path("/proc/%d/stat" % pid).read_text(encoding="utf-8").split()[2]
            return state != "Z"
        except Exception:
            return True
    except OSError:
        return False


def process_matches(pid: int, spec: Dict[str, object]) -> bool:
    if not process_alive(pid):
        return False
    try:
        command_line = Path("/proc/%d/cmdline" % pid).read_bytes().replace(b"\x00", b" ").decode(
            "utf-8", errors="replace"
        )
        return str(spec["command"][0]) in command_line
    except Exception:
        return False


def healthy(port: int, timeout: float = 0.5) -> bool:
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=timeout) as response:
            return 200 <= response.status < 300
    except Exception:
        return False


def start_one(name: str, spec: Dict[str, object]) -> str:
    pid = read_pid(name)
    if healthy(int(spec["port"]), timeout=0.8):
        return "%s 已健康运行（PID %d）" % (name.upper(), pid)
    if process_matches(pid, spec):
        stop_one(name, spec)
    elif pid:
        pid_path(name).unlink(missing_ok=True)
    missing = [str(path) for path in spec["requires"] if not Path(path).is_file()]
    if missing:
        return "%s 暂未启动，缺少：%s" % (name.upper(), "，".join(missing))

    env = os.environ.copy()
    env["GGML_CUDA_ENABLE_UNIFIED_MEMORY"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = "0"
    log_file = (LOG_DIR / (name + "-server.log")).open("ab", buffering=0)
    proc = subprocess.Popen(
        list(spec["command"]),
        cwd=str(SHUYU_DIR),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    pid_path(name).write_text(str(proc.pid) + "\n", encoding="utf-8")
    return "%s 正在启动（PID %d）" % (name.upper(), proc.pid)


def start_all() -> int:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    for name, spec in service_specs().items():
        print(start_one(name, spec))
    deadline = time.monotonic() + 90.0
    specs = service_specs()
    while time.monotonic() < deadline:
        if all(healthy(int(spec["port"]), timeout=0.8) for spec in specs.values()):
            print("ASR / LLM 均已健康就绪")
            return 0
        if any(
            not healthy(int(spec["port"]), timeout=0.2)
            and not process_matches(read_pid(name), spec)
            for name, spec in specs.items()
        ):
            break
        time.sleep(0.5)
    failed = [name.upper() for name, spec in specs.items()
              if not healthy(int(spec["port"]), timeout=0.8)]
    print("启动失败或超时：%s；请查看 voice_vision_chat/logs/*-server.log" % " / ".join(failed))
    return 1


def stop_one(name: str, spec: Dict[str, object]) -> str:
    pid = read_pid(name)
    if not process_matches(pid, spec):
        pid_path(name).unlink(missing_ok=True)
        return "%s 未运行" % name.upper()
    try:
        os.killpg(pid, signal.SIGTERM)
    except OSError:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    deadline = time.monotonic() + 5.0
    while process_alive(pid) and time.monotonic() < deadline:
        time.sleep(0.1)
    if process_alive(pid):
        try:
            os.killpg(pid, signal.SIGKILL)
        except OSError:
            pass
    pid_path(name).unlink(missing_ok=True)
    return "%s 已停止" % name.upper()


def stop_all() -> int:
    specs = service_specs()
    for name in reversed(list(specs.keys())):
        print(stop_one(name, specs[name]))
    return 0


def status() -> int:
    rows: List[Dict[str, object]] = []
    for name, spec in service_specs().items():
        pid = read_pid(name)
        missing = [str(path) for path in spec["requires"] if not Path(path).is_file()]
        rows.append({
            "name": name,
            "pid": pid,
            "process": process_matches(pid, spec),
            "healthy": healthy(int(spec["port"])),
            "missing": missing,
        })
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    return 0 if all(row["healthy"] for row in rows) else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("start", "stop", "restart", "status"))
    args = parser.parse_args()
    if args.action == "start":
        return start_all()
    if args.action == "stop":
        return stop_all()
    if args.action == "restart":
        stop_all()
        return start_all()
    return status()


if __name__ == "__main__":
    sys.exit(main())

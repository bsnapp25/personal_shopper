##Creates the log for every run

"""Logging alongside every stage.

One JSON object per run is appended to logs/runs.jsonl with: run id, command,
backend/model, input size, each stage that ran (status + latency + details),
model token counts, tool calls, total latency and the output summary.
A short human-readable trace is printed to stderr while the run happens.
"""
from __future__ import annotations
import json
import sys
import time
import traceback
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from . import config

##Used for terminal output to check status
class _Stage:
    def __init__(self, entry: dict):
        self.entry = entry
        self.details = entry["details"]

    def set_status(self, status: str):
        self.entry["status_override"] = status

##Start run
class RunLogger:
    def __init__(self, command: str, backend: str, model: str, path: Path = config.LOG_PATH,
                 echo: bool = True, guards: bool = True, fault: Optional[str] = None):
        self.path = Path(path)
        self.echo = echo
        self._t0 = time.perf_counter()
        self.record = {
            "run_id": uuid.uuid4().hex[:8],
            "timestamp": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
            "command": command, "backend": backend, "model": model,
            "guards": guards, "fault": fault,
            "input": {}, "stages": [], "status": "running",
        }
        self._say(f"run {self.record['run_id']}  command={command}  backend={backend}"
                  + (f"  fault={fault}" if fault else "") + ("" if guards else "  GUARDS=OFF"))

    def _say(self, msg: str): #Prints to the terminal
        if self.echo:
            print(msg, file=sys.stderr)

    def set_input(self, **fields):
        fields["size_chars"] = sum(len(str(v)) for v in fields.values() if v is not None)
        self.record["input"] = fields

    @contextmanager
    def stage(self, name: str, **details):
        entry = {"name": name, "status": "running", "details": dict(details)}
        self.record["stages"].append(entry)
        handle = _Stage(entry)
        t = time.perf_counter()
        try:
            yield handle
            entry["status"] = entry.pop("status_override", "ok")
        except Exception as e:
            entry.pop("status_override", None)
            entry["status"] = "error"
            entry["details"]["error"] = f"{type(e).__name__}: {e}"
            raise
        finally:
            entry["latency_ms"] = round((time.perf_counter() - t) * 1000, 2)
            mark = {"ok": "ok ", "error": "ERR", "degraded": "DEG", "skipped": "-- "}.get(entry["status"], "?  ")
            self._say(f"  [{mark}] {name:<26} {entry['latency_ms']:>9.1f} ms")

    def skip(self, name: str, reason: str):
        self.record["stages"].append({"name": name, "status": "skipped", "latency_ms": 0.0,
                                      "details": {"reason": reason}})
        self._say(f"  [-- ] {name:<26} skipped ({reason})")

    def set_output(self, output):
        self.record["output"] = output

    def finish(self, status: str = "ok", error: Optional[BaseException] = None) -> dict:
        self.record["status"] = status
        self.record["total_latency_ms"] = round((time.perf_counter() - self._t0) * 1000, 1)
        self.record["stages_ran"] = [s["name"] for s in self.record["stages"] if s["status"] != "skipped"]
        if error is not None:
            self.record["error"] = f"{type(error).__name__}: {error}"
            if status == "crash":
                self.record["traceback"] = traceback.format_exception(error)[-6:]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(self.record, default=str) + "\n")
        self._say(f"  status={status}  total={self.record['total_latency_ms']} ms  log={self.path}")
        return self.record

##prints the last log lines again in the terminal
def read_runs(path: Path = config.LOG_PATH, last: int = 5) -> list[dict]:
    if not Path(path).exists():
        return []
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(l) for l in lines[-last:] if l.strip()]

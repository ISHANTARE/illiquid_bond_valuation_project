"""Background jobs for the UI: long-running bondval commands run one at a time as subprocesses.

Only fixed command lines built by the API are ever run (no shell, no user-supplied program), output
goes to a log file, and the UI polls ``status`` for progress.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path


class JobBusy(RuntimeError):
    pass


@dataclass
class Job:
    id: str
    kind: str
    argv: list[str]
    log: Path
    output: str | None = None  # where the job writes its result (shown by the UI when done)
    started: float = field(default_factory=time.time)
    finished: float | None = None
    returncode: int | None = None
    proc: subprocess.Popen | None = field(default=None, repr=False)

    @property
    def state(self) -> str:
        if self.returncode is None:
            return "running"
        return "done" if self.returncode == 0 else "failed"

    def to_dict(self, tail_lines: int = 40) -> dict:
        try:
            lines = self.log.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            lines = []
        end = self.finished or time.time()
        return {"id": self.id, "kind": self.kind, "state": self.state, "returncode": self.returncode, "output": self.output,
                "started": datetime.fromtimestamp(self.started).isoformat(timespec="seconds"), "seconds": round(end - self.started, 1),
                "command": " ".join(self.argv[1:] if self.argv and self.argv[0] == sys.executable else self.argv), "log_tail": lines[-tail_lines:]}


class JobRunner:
    def __init__(self, log_dir: Path, cwd: Path | None = None) -> None:
        self.log_dir = Path(log_dir)
        self.cwd = Path(cwd) if cwd else Path.cwd()
        self.jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def running(self) -> Job | None:
        return next((j for j in self.jobs.values() if j.state == "running"), None)

    def start(self, kind: str, argv: list[str], output: str | None = None, on_done=None) -> Job:
        with self._lock:
            busy = self.running()
            if busy is not None:
                raise JobBusy(f"a {busy.kind} job is still running")
            self.log_dir.mkdir(parents=True, exist_ok=True)
            jid = f"{kind}-{datetime.now():%Y%m%d-%H%M%S}-{len(self.jobs)}"
            job = Job(jid, kind, list(argv), self.log_dir / f"{jid}.log", output)
            env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg"}
            fh = open(job.log, "w", encoding="utf-8")
            job.proc = subprocess.Popen(argv, cwd=self.cwd, stdout=fh, stderr=subprocess.STDOUT, env=env)
            self.jobs[jid] = job

        def wait() -> None:
            rc = job.proc.wait()
            fh.close()
            job.finished, job.returncode = time.time(), rc
            if rc == 0 and on_done is not None:
                try:
                    on_done(job)
                except Exception as exc:  # report, don't crash the server
                    with open(job.log, "a", encoding="utf-8") as f:
                        f.write(f"\nafter-job step failed: {exc}\n")

        threading.Thread(target=wait, daemon=True).start()
        return job

    def get(self, jid: str) -> Job | None:
        return self.jobs.get(jid)

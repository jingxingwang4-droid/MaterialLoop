"""WSL-side supervisor for one job explicitly launched from the Studio."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def main():
    folder = Path(sys.argv[1])
    stop = folder / "cancel"
    command = [sys.executable, "scripts/run.py", "--config", sys.argv[2], "--stage", sys.argv[3]]
    process = subprocess.Popen(command, start_new_session=True)
    stopping = None
    while process.poll() is None:
        if stop.exists():
            if stopping is None:
                stopping = time.monotonic()
                try:os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:pass
            elif time.monotonic() - stopping > 8:
                try:os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:pass
        time.sleep(0.4)
    state = "cancelled" if stopping is not None else "completed" if process.returncode == 0 else "failed"
    temp = folder / "outcome.tmp"
    temp.write_text(json.dumps({"status": state, "exit": process.returncode}), encoding="utf-8")
    temp.replace(folder / "outcome.json")
    return process.returncode


if __name__ == "__main__":
    sys.exit(main())

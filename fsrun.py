"""Running FreeSurfer binaries, and reading what they write."""

from __future__ import annotations

import collections
import hashlib
import os
import queue
import signal
import subprocess
import tempfile
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from koil import ThreadCancelledError, check_cancelled, shielded

TAIL_LINES = 40


class FreeSurferError(RuntimeError):
    pass


def freesurfer_home() -> Path:
    home = os.environ.get("FREESURFER_HOME")
    if not home or not Path(home).is_dir():
        raise FreeSurferError(
            "FREESURFER_HOME is not set to a FreeSurfer installation; run this app in its image"
        )
    return Path(home)


# The license as a file, once per text: FreeSurfer's binaries read it from FS_LICENSE.
_LICENSES = Path(tempfile.mkdtemp(prefix="fs-license-"))


def require_freesurfer(license_text: str) -> Path:
    """FREESURFER_HOME, with FS_LICENSE pointing at `license_text` written to a private file."""
    home = freesurfer_home()
    if not license_text.strip():
        raise FreeSurferError("The freesurfer_license setting is empty: set it to the text of your license.txt")
    path = _LICENSES / f"{hashlib.sha256(license_text.encode()).hexdigest()[:16]}.txt"
    if not path.exists():
        path.write_text(license_text if license_text.endswith("\n") else license_text + "\n")
        path.chmod(0o600)
    os.environ["FS_LICENSE"] = str(path)
    return home


def run_fs(args: Sequence[str | os.PathLike], task: Any, threads: int = 1, cwd: Path | None = None) -> None:
    """Run one binary, streaming its output to the task; killed with its group on cancel."""
    argv = [str(a) for a in args]
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = env["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = str(max(1, threads))
    task.log(" ".join(argv))
    tail: collections.deque[str] = collections.deque(maxlen=TAIL_LINES)
    process = subprocess.Popen(
        argv,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
    )
    # Read on a side thread: a silent binary (SynthSeg) must still be cancellable.
    lines: queue.Queue[str | None] = queue.Queue()
    reader = threading.Thread(target=_pump, args=(process, lines), daemon=True)
    reader.start()
    try:
        while True:
            check_cancelled()
            try:
                line = lines.get(timeout=0.5)
            except queue.Empty:
                continue
            if line is None:
                break
            tail.append(line)
            task.log(line)
        process.wait()
    except (ThreadCancelledError, KeyboardInterrupt):
        with shielded():
            _kill(process)
        raise
    if process.returncode != 0:
        raise FreeSurferError(
            f"{Path(argv[0]).name} exited with {process.returncode}:\n" + "\n".join(tail)
        )


def _pump(process: subprocess.Popen, lines: queue.Queue[str | None]) -> None:
    assert process.stdout is not None
    for line in process.stdout:
        if line := line.rstrip():
            lines.put(line)
    lines.put(None)


def _kill(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=10)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


# ---------------------------------------------------------------------------
# LTA
# ---------------------------------------------------------------------------

LINEAR_VOX_TO_VOX = 0
LINEAR_RAS_TO_RAS = 1


def parse_lta(text: str) -> tuple[int, np.ndarray]:
    """An LTA's type and its first 4x4."""
    lines = [line.split("#", 1)[0].strip() for line in text.splitlines()]
    kind = None
    for index, line in enumerate(lines):
        if line.startswith("type") and "=" in line:
            kind = int(line.split("=", 1)[1].split()[0])
        if line.split() == ["1", "4", "4"]:
            rows = [list(map(float, lines[index + 1 + r].split())) for r in range(4)]
            if kind is None:
                raise ValueError("The LTA names no type before its matrix")
            return kind, np.asarray(rows)
    raise ValueError("No 4x4 matrix in the LTA")


def ras_to_ras(text: str, moving_affine: np.ndarray, fixed_affine: np.ndarray) -> np.ndarray:
    """The LTA as moving RAS -> fixed RAS, whichever type it was written as."""
    kind, matrix = parse_lta(text)
    if kind == LINEAR_RAS_TO_RAS:
        return matrix
    if kind == LINEAR_VOX_TO_VOX:
        return fixed_affine @ matrix @ np.linalg.inv(moving_affine)
    raise ValueError(f"LTA type {kind} is neither RAS2RAS (1) nor VOX2VOX (0)")

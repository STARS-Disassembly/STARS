"""Keyframe native pairs for Experiment B approach collection.

`KeyframePolicy` decides per camera frame whether it is a keyframe; `KeyframeWriter`
encodes the kept native wrist/base pairs on one daemon thread and counts failures
instead of raising them into the recorder.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import queue
import threading
from pathlib import Path

import numpy as np
from PIL import Image

KEYFRAME_FORMATS = ("png", "jpeg95")
_EXT = {"png": "png", "jpeg95": "jpg"}
_STOP = object()


def encode_native(native: np.ndarray, path: Path, fmt: str) -> str:
    """Write one native frame (channels as given) and return the sha256 of the file."""
    if native.shape != (720, 1280, 3) or native.dtype != np.uint8:
        raise ValueError(f"native frame must be uint8 (720, 1280, 3), got {native.dtype} {native.shape}")
    buf = io.BytesIO()
    if fmt == "png":
        Image.fromarray(native).save(buf, format="PNG", compress_level=1)
    else:
        Image.fromarray(native).save(buf, format="JPEG", quality=95, subsampling=0)
    data = buf.getvalue()
    Path(path).write_bytes(data)
    return hashlib.sha256(data).hexdigest()


class KeyframePolicy:
    def __init__(self, per_hold: int, every_s: float):
        self.per_hold = per_hold
        self.every_s = every_s

    def start_segment(self, kind: str, seconds: float | None, t0: float) -> None:
        self.kind = kind
        self.instants = [t0 + seconds * (k + 0.5) / self.per_hold for k in range(self.per_hold)] if kind == "hold" else []
        self.last_kept = None

    def is_keyframe(self, wrist_ts: float) -> bool:
        if self.kind == "hold":
            fired = False
            while self.instants and wrist_ts >= self.instants[0]:
                self.instants.pop(0)
                fired = True
            return fired
        if self.last_kept is None or wrist_ts - self.last_kept >= self.every_s:
            self.last_kept = wrist_ts
            return True
        return False


class KeyframeWriter:
    def __init__(self, fmt: str, staging_dir: Path, *, queue_max: int = 64):
        self.fmt = fmt
        self.staging_dir = Path(staging_dir)
        self.queue = queue.Queue(maxsize=queue_max)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.written = 0
        self.files: list[dict] = []
        self.caller_failures: list[str] = []   # appended only by the recorder/run-loop thread
        self.encoder_failures: list[str] = []  # appended only by the encoder thread

    @property
    def failed(self) -> int:
        return len(self.caller_failures) + len(self.encoder_failures)

    def start(self) -> None:
        with contextlib.suppress(OSError):  # an unwritable target is counted per pair by the encoder
            self.staging_dir.mkdir(parents=True, exist_ok=True)
        self.thread.start()

    def submit(self, index: int, wrist_ts: float, wrist_native, base_native, state: dict) -> None:
        try:
            self.queue.put_nowait((index, wrist_ts, wrist_native, base_native, state))
        except queue.Full:
            self.caller_failures.append(f"frame {index}: keyframe queue full")

    def finish(self, timeout_s: float = 30.0) -> dict:
        self.queue.put(_STOP)
        self.thread.join(timeout_s)
        if self.thread.is_alive():
            self.caller_failures.append(f"keyframe writer did not finish within {timeout_s} s")
        return {"written": self.written, "failed": self.failed,
                "failures": self.caller_failures + self.encoder_failures, "files": self.files}

    def move_into(self, episode_dir: Path) -> Path:
        return self.staging_dir.rename(Path(episode_dir) / "native")

    def _run(self) -> None:
        while (item := self.queue.get()) is not _STOP:
            index, wrist_ts, wrist, base, state = item
            try:
                wrist_file = f"frame_{index:04d}_wrist.{_EXT[self.fmt]}"
                base_file = f"frame_{index:04d}_base.{_EXT[self.fmt]}"
                wrist_sha = encode_native(wrist, self.staging_dir / wrist_file, self.fmt)
                base_sha = encode_native(base, self.staging_dir / base_file, self.fmt)
            except Exception as exc:
                self.encoder_failures.append(f"frame {index}: {type(exc).__name__}: {exc}")
                continue
            self.written += 1
            self.files.append({"index": index, "wrist_file": wrist_file, "base_file": base_file,
                               "wrist_sha256": wrist_sha, "base_sha256": base_sha,
                               "wrist_timestamp": wrist_ts, "state": state})

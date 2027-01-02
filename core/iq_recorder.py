"""core/iq_recorder.py — Raw IQ WAV recording (with SigMF metadata) and offline playback.

IQ files are saved as standard 2-channel 16-bit PCM WAV (I = left, Q = right),
the universal interchange format readable by SDR++, SDR#, GQRX, and HDSDR.
A companion ``.sigmf-meta`` JSON sidecar records the exact centre frequency,
sample rate, and UTC timestamp so AccessDR (and SigMF-aware tools) can restore
the full frequency scale on playback.
"""

from __future__ import annotations

import datetime
import json
import logging
import os
import queue
import re
import threading
import time
import wave
from typing import Callable, Optional

import numpy as np

from core.sdr_backends import SDRBackend

logger = logging.getLogger(__name__)

# Matches SDR#/SDR++/AccessDR filenames such as "..._98100000Hz_240000sps.wav" or "..._145500kHz.wav"
_FILENAME_FREQ_RE = re.compile(r"[_-](\d+(?:\.\d+)?)\s*(hz|khz|mhz|ghz)(?![A-Za-z0-9])", re.IGNORECASE)


def make_iq_filename(center_freq_hz: int, sample_rate: int) -> str:
    """Build a standard SDR-interchangeable IQ filename."""
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"AccessDR_IQ_{stamp}_{int(center_freq_hz)}Hz_{int(sample_rate)}sps.wav"


def _sigmf_meta_path(wav_path: str) -> str:
    base, _ext = os.path.splitext(wav_path)
    return base + ".sigmf-meta"


def _write_sigmf_meta(
    wav_path: str,
    center_freq_hz: int,
    sample_rate: int,
) -> None:
    meta = {
        "global": {
            "core:datatype": "ci16_le",
            "core:sample_rate": int(sample_rate),
            "core:version": "1.2.0",
            "core:recorder": "AccessDR",
            "core:description": f"AccessDR IQ capture at {center_freq_hz} Hz",
        },
        "captures": [
            {
                "core:sample_start": 0,
                "core:frequency": int(center_freq_hz),
                "core:datetime": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            }
        ],
        "annotations": [],
    }
    try:
        with open(_sigmf_meta_path(wav_path), "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)
    except OSError as exc:
        logger.warning("Could not write SigMF metadata for %s: %s", wav_path, exc)


def probe_iq_wav(path: str) -> dict:
    """Inspect an IQ WAV file and return sample_rate, center_freq_hz, frames, duration_s."""
    with wave.open(path, "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        nframes = wf.getnframes()

    if channels != 2:
        raise ValueError(f"IQ WAV must have 2 channels (I/Q), got {channels}")
    if sampwidth not in (1, 2):
        raise ValueError(f"Unsupported IQ WAV sample width: {sampwidth * 8}-bit")

    center_freq_hz: Optional[int] = None
    meta_path = _sigmf_meta_path(path)
    if os.path.isfile(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as fh:
                meta = json.load(fh)
            captures = meta.get("captures") if isinstance(meta, dict) else None
            if isinstance(captures, list) and captures and isinstance(captures[0], dict):
                freq = captures[0].get("core:frequency")
                if isinstance(freq, (int, float)) and freq > 0:
                    center_freq_hz = int(round(freq))
            glob = meta.get("global") if isinstance(meta, dict) else None
            if isinstance(glob, dict):
                sr = glob.get("core:sample_rate")
                if isinstance(sr, (int, float)) and sr > 0:
                    sample_rate = int(round(sr))
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass

    if center_freq_hz is None:
        m = _FILENAME_FREQ_RE.search(os.path.basename(path))
        if m:
            val = float(m.group(1))
            unit = m.group(2).lower()
            mult = {"hz": 1, "khz": 1_000, "mhz": 1_000_000, "ghz": 1_000_000_000}[unit]
            center_freq_hz = int(round(val * mult))

    return {
        "path": path,
        "sample_rate": int(sample_rate),
        "center_freq_hz": center_freq_hz,
        "frames": int(nframes),
        "sampwidth": int(sampwidth),
        "duration_s": nframes / float(max(sample_rate, 1)),
    }


class IQRecorder:
    """Non-blocking background IQ WAV recorder with SigMF sidecar metadata."""

    def __init__(self, max_queue_chunks: int = 32) -> None:
        self._queue: queue.Queue = queue.Queue(maxsize=max_queue_chunks)
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._wf: Optional[wave.Wave_write] = None
        self._path: str = ""
        self._sample_rate: int = 0
        self._center_freq_hz: int = 0
        self._samples_written: int = 0
        self._dropped_chunks: int = 0
        self._lock = threading.Lock()

    @property
    def is_recording(self) -> bool:
        return self._running

    @property
    def path(self) -> str:
        return self._path

    @property
    def dropped_chunks(self) -> int:
        return self._dropped_chunks

    @property
    def duration_seconds(self) -> float:
        if self._sample_rate <= 0:
            return 0.0
        return self._samples_written / float(self._sample_rate)

    def start(self, path: str, sample_rate: int, center_freq_hz: int) -> bool:
        """Open *path* for 16-bit stereo IQ WAV recording and start writer thread."""
        with self._lock:
            if self._running:
                return False
            parent = os.path.dirname(os.path.abspath(path))
            os.makedirs(parent, exist_ok=True)
            try:
                wf = wave.open(path, "wb")
                wf.setnchannels(2)
                wf.setsampwidth(2)  # int16 I/Q
                wf.setframerate(int(sample_rate))
            except OSError as exc:
                logger.error("Could not open IQ file %s: %s", path, exc)
                return False

            self._wf = wf
            self._path = path
            self._sample_rate = int(sample_rate)
            self._center_freq_hz = int(center_freq_hz)
            self._samples_written = 0
            self._dropped_chunks = 0
            self._running = True
            _write_sigmf_meta(path, self._center_freq_hz, self._sample_rate)

            self._thread = threading.Thread(
                target=self._writer_loop, daemon=True, name="IQRecorder"
            )
            self._thread.start()
            return True

    def write(self, iq: np.ndarray) -> None:
        """Queue one complex64 IQ chunk (non-blocking; drops on disk overrun)."""
        if not self._running or len(iq) == 0:
            return
        try:
            self._queue.put_nowait(iq.copy())
        except queue.Full:
            self._dropped_chunks += 1

    def stop(self) -> str:
        """Drain remaining IQ chunks and close the WAV file. Return recorded path."""
        with self._lock:
            if not self._running:
                return self._path
            self._running = False
            thread = self._thread
            self._thread = None

        if thread is not None:
            thread.join(timeout=3.0)

        with self._lock:
            if self._wf is not None:
                try:
                    self._wf.close()
                except Exception:  # noqa: BLE001
                    pass
                self._wf = None
            return self._path

    def _writer_loop(self) -> None:
        deadline: Optional[float] = None
        while True:
            if not self._running and deadline is None:
                deadline = time.monotonic() + 2.0
            try:
                iq = self._queue.get(timeout=0.05)
            except queue.Empty:
                if not self._running:
                    break
                continue
            self._write_chunk(iq)
            if not self._running and deadline is not None and time.monotonic() >= deadline:
                break

    def _write_chunk(self, iq: np.ndarray) -> None:
        wf = self._wf
        if wf is None:
            return
        interleaved = np.empty(len(iq) * 2, dtype=np.int16)
        interleaved[0::2] = np.clip(iq.real, -1.0, 1.0) * 32767.0
        interleaved[1::2] = np.clip(iq.imag, -1.0, 1.0) * 32767.0
        try:
            wf.writeframes(interleaved.tobytes())
            self._samples_written += len(iq)
        except OSError as exc:
            logger.error("IQ write failed: %s", exc)
            self._running = False


class IQFileBackend(SDRBackend):
    """SDRBackend that streams a recorded stereo IQ WAV file in real time (looping)."""

    def __init__(self, path: str, *, loop: bool = True, realtime: bool = True) -> None:
        self._path = path
        self._loop = bool(loop)
        self._realtime = bool(realtime)
        self._wf: Optional[wave.Wave_read] = None
        self._sample_rate: int = 2_400_000
        self._sampwidth: int = 2
        self._center_freq_hz: Optional[int] = None

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def center_freq_hz(self) -> Optional[int]:
        return self._center_freq_hz

    def open(self, device_index: int, config: dict) -> bool:
        try:
            info = probe_iq_wav(self._path)
            self._sample_rate = info["sample_rate"]
            self._sampwidth = info["sampwidth"]
            self._center_freq_hz = info["center_freq_hz"]
            self._wf = wave.open(self._path, "rb")
            return True
        except Exception as exc:  # noqa: BLE001
            logger.error("Could not open IQ WAV %s: %s", self._path, exc)
            return False

    def close(self) -> None:
        if self._wf is not None:
            try:
                self._wf.close()
            except Exception:  # noqa: BLE001
                pass
            self._wf = None

    def stream_loop(
        self,
        chunk_size: int,
        running: Callable[[], bool],
        on_samples: Optional[Callable[[np.ndarray], None]],
        on_error: Optional[Callable[[str], None]],
    ) -> None:
        wf = self._wf
        if wf is None:
            return
        chunk_period = chunk_size / float(max(self._sample_rate, 1))
        next_t = time.monotonic()

        while running():
            raw = wf.readframes(chunk_size)
            if not raw:
                if self._loop:
                    wf.rewind()
                    continue
                break

            if self._sampwidth == 2:
                arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            else:
                arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 127.5) / 127.5

            if len(arr) < 2:
                continue
            iq = (arr[0::2] + 1j * arr[1::2]).astype(np.complex64)
            if on_samples is not None:
                on_samples(iq)

            if self._realtime:
                next_t += chunk_period
                delay = next_t - time.monotonic()
                if delay > 0:
                    time.sleep(min(delay, 0.25))
                elif delay < -0.5:
                    next_t = time.monotonic()

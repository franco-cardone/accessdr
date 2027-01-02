"""core/dsp/audio_fx.py — Real-time audio DSP effects (Notch filter, Spectral DNR, Audio AGC).

Pure NumPy/SciPy (no wx).  Designed to run per-chunk at 48 kHz inside
:class:`core.dsp.pipeline.DSPPipeline` on both mono ``(N,)`` and stereo
``(N, 2)`` float32 audio streams with zero chunk-boundary clicks.
"""

from __future__ import annotations

import builtins
import threading
from typing import Optional

import numpy as np
from scipy import signal

N_ = getattr(builtins, "N_", lambda s: s)

NOTCH_MODES: tuple[str, ...] = ("off", "auto", "manual")
NOTCH_MODE_CHOICES: list[tuple[str, str]] = [
    ("off",    N_("Off")),
    ("auto",   N_("Auto")),
    ("manual", N_("Manual")),
]

AGC_MODES: tuple[str, ...] = ("off", "fast", "medium", "slow")
AGC_MODE_CHOICES: list[tuple[str, str]] = [
    ("off",    N_("Off")),
    ("fast",   N_("Fast")),
    ("medium", N_("Medium")),
    ("slow",   N_("Slow")),
]


class AudioNotchFilter:
    """Manual or automatic narrowband IIR notch filter for removing tonal carriers."""

    def __init__(
        self,
        sample_rate: int = 48_000,
        mode: str = "off",
        freq_hz: float = 1_000.0,
        q: float = 20.0,
    ) -> None:
        self._sr = int(sample_rate)
        self._mode = mode if mode in NOTCH_MODES else "off"
        self._manual_freq = float(np.clip(freq_hz, 80.0, self._sr * 0.45))
        self._q = max(2.0, float(q))
        self._active_freq: Optional[float] = None
        self._b: Optional[np.ndarray] = None
        self._a: Optional[np.ndarray] = None
        self._zi_mono: Optional[np.ndarray] = None
        self._zi_stereo: Optional[list[np.ndarray]] = None
        self._lock = threading.Lock()
        if self._mode == "manual":
            self._build_notch(self._manual_freq)

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def freq_hz(self) -> float:
        return self._manual_freq

    @property
    def detected_freq_hz(self) -> Optional[float]:
        return self._active_freq

    def configure(
        self,
        mode: Optional[str] = None,
        freq_hz: Optional[float] = None,
        q: Optional[float] = None,
    ) -> None:
        with self._lock:
            if mode is not None and mode in NOTCH_MODES:
                self._mode = mode
            if freq_hz is not None:
                self._manual_freq = float(np.clip(freq_hz, 80.0, self._sr * 0.45))
            if q is not None:
                self._q = max(2.0, float(q))
            if self._mode == "off":
                self._active_freq = None
                self._b = self._a = None
                self._zi_mono = None
                self._zi_stereo = None
            elif self._mode == "manual":
                self._build_notch(self._manual_freq)
            else:
                # Auto mode will detect on next process() call
                pass

    def reset(self) -> None:
        with self._lock:
            self._zi_mono = None
            self._zi_stereo = None
            if self._mode == "auto":
                self._active_freq = None
                self._b = self._a = None

    def _build_notch(self, freq_hz: float) -> None:
        nyq = self._sr / 2.0
        clamped = float(np.clip(freq_hz, 80.0, nyq * 0.92))
        if self._active_freq is not None and abs(clamped - self._active_freq) < 2.0 and self._b is not None:
            return
        b, a = signal.iirnotch(clamped, self._q, fs=self._sr)
        self._b = b.astype(np.float64)
        self._a = a.astype(np.float64)
        self._active_freq = clamped
        # Preserve continuity by re-initializing zero state on new frequency
        self._zi_mono = None
        self._zi_stereo = None

    def _detect_tone(self, mono: np.ndarray) -> Optional[float]:
        """Detect a prominent narrowband tonal interferer in 200–4000 Hz."""
        n = len(mono)
        if n < 256:
            return None
        # Use up to 2048 samples for crisp ~23 Hz resolution at 48 kHz
        n_fft = 2048 if n >= 2048 else (1024 if n >= 1024 else 512)
        seg = mono[:n_fft] * np.hanning(n_fft)
        mag = np.abs(np.fft.rfft(seg))
        freqs = np.fft.rfftfreq(n_fft, 1.0 / self._sr)
        mask = (freqs >= 200.0) & (freqs <= min(4000.0, self._sr * 0.45))
        if not np.any(mask):
            return None
        band_mag = mag[mask]
        band_freqs = freqs[mask]
        peak_idx = int(np.argmax(band_mag))
        peak_val = float(band_mag[peak_idx])
        median_val = float(np.median(band_mag)) + 1e-12
        # Require peak >= 14 dB (~5x amplitude) above band median AND narrowband
        if peak_val / median_val < 5.0:
            return None
        # Check narrowness vs neighbors 3 bins away to avoid notching voiced speech formants
        lo = max(0, peak_idx - 4)
        hi = min(len(band_mag), peak_idx + 5)
        shoulders = np.concatenate([band_mag[lo:max(lo, peak_idx - 1)], band_mag[min(hi, peak_idx + 2):hi]])
        if len(shoulders) > 0 and peak_val < 3.0 * (float(np.median(shoulders)) + 1e-12):
            return None
        # Parabolic interpolation around peak bin for accurate frequency
        f_est = float(band_freqs[peak_idx])
        if 0 < peak_idx < len(band_mag) - 1:
            alpha = float(band_mag[peak_idx - 1])
            beta = float(band_mag[peak_idx])
            gamma = float(band_mag[peak_idx + 1])
            denom = alpha - 2.0 * beta + gamma
            if abs(denom) > 1e-12:
                delta = 0.5 * (alpha - gamma) / denom
                df = float(band_freqs[1] - band_freqs[0])
                f_est += float(np.clip(delta, -0.5, 0.5)) * df
        return f_est

    def process(self, audio: np.ndarray) -> np.ndarray:
        if len(audio) == 0:
            return audio
        with self._lock:
            mode = self._mode
            if mode == "off":
                return audio
            if mode == "auto":
                mono = audio.mean(axis=1) if audio.ndim == 2 else audio
                tone = self._detect_tone(mono)
                if tone is not None:
                    if self._active_freq is None or abs(tone - self._active_freq) > 15.0:
                        self._build_notch(tone)
                else:
                    self._active_freq = None
                    self._b = self._a = None
                    self._zi_mono = None
                    self._zi_stereo = None
                    return audio
            elif self._b is None:
                self._build_notch(self._manual_freq)

            b, a = self._b, self._a
            if b is None or a is None:
                return audio

            if audio.ndim == 1:
                if self._zi_mono is None:
                    self._zi_mono = signal.lfilter_zi(b, a) * float(audio[0])
                out, self._zi_mono = signal.lfilter(b, a, audio.astype(np.float64), zi=self._zi_mono)
                return out.astype(np.float32)

            # Stereo (N, 2)
            if self._zi_stereo is None:
                self._zi_stereo = [
                    signal.lfilter_zi(b, a) * float(audio[0, ch]) for ch in range(audio.shape[1])
                ]
            cols = []
            for ch in range(audio.shape[1]):
                y, self._zi_stereo[ch] = signal.lfilter(
                    b, a, audio[:, ch].astype(np.float64), zi=self._zi_stereo[ch]
                )
                cols.append(y.astype(np.float32))
            return np.column_stack(cols)


class SpectralDNR:
    """Overlap-add Wiener spectral digital noise reduction (mono & stereo)."""

    def __init__(
        self,
        enabled: bool = False,
        strength: float = 0.6,
        frame_size: int = 512,
    ) -> None:
        self._enabled = bool(enabled)
        self._strength = float(np.clip(strength, 0.0, 1.0))
        self._n = int(frame_size)
        self._hop = self._n // 2
        self._win = np.sqrt(np.hanning(self._n)).astype(np.float32)
        self._lock = threading.Lock()
        self._reset_state()

    def _reset_state(self) -> None:
        self._in_buf: Optional[np.ndarray] = None
        self._ola_buf: Optional[np.ndarray] = None
        self._noise_psd: Optional[np.ndarray] = None
        self._prev_gain: Optional[np.ndarray] = None
        self._channels: int = 0

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def strength(self) -> float:
        return self._strength

    def configure(
        self,
        enabled: Optional[bool] = None,
        strength: Optional[float] = None,
    ) -> None:
        with self._lock:
            if enabled is not None:
                was = self._enabled
                self._enabled = bool(enabled)
                if self._enabled and not was:
                    self._reset_state()
            if strength is not None:
                self._strength = float(np.clip(strength, 0.0, 1.0))

    def reset(self) -> None:
        with self._lock:
            self._reset_state()

    def process(self, audio: np.ndarray) -> np.ndarray:
        if len(audio) == 0:
            return audio
        with self._lock:
            if not self._enabled or self._strength <= 0.0:
                return audio

            was_1d = audio.ndim == 1
            x = audio[:, np.newaxis] if was_1d else audio
            ch = x.shape[1]
            if self._channels != ch or self._in_buf is None or self._ola_buf is None:
                self._channels = ch
                self._in_buf = np.zeros((self._hop, ch), dtype=np.float32)
                self._ola_buf = np.zeros((self._hop, ch), dtype=np.float32)
                self._noise_psd = None
                self._prev_gain = None

            buf = np.vstack([self._in_buf, x.astype(np.float32, copy=False)])
            out_frames = []

            # Strength maps to oversubtraction alpha [0.5..3.0] and gain floor [0.45..0.05]
            alpha = 0.5 + 2.5 * self._strength
            gain_floor = 0.45 - 0.40 * self._strength

            pos = 0
            n = self._n
            hop = self._hop
            win = self._win[:, np.newaxis]

            while pos + n <= len(buf):
                frame = buf[pos : pos + n] * win
                spec = np.fft.rfft(frame, axis=0)
                psd = np.mean(spec.real ** 2 + spec.imag ** 2, axis=1)

                if self._noise_psd is None:
                    self._noise_psd = psd.copy()
                else:
                    # Fast downward tracking (noise drops quickly), very slow upward
                    # tracking so sustained speech/music doesn't corrupt the noise floor.
                    down = psd < self._noise_psd
                    self._noise_psd = np.where(
                        down,
                        0.85 * self._noise_psd + 0.15 * psd,
                        0.992 * self._noise_psd + 0.008 * psd,
                    )

                post_snr = np.maximum(psd / (self._noise_psd + 1e-12) - 1.0, 0.0)
                raw_gain = post_snr / (post_snr + alpha)
                gain = np.clip(raw_gain, gain_floor, 1.0)

                if self._prev_gain is None:
                    self._prev_gain = gain
                else:
                    # Temporal smoothing prevents musical-noise artifacts
                    gain = 0.65 * self._prev_gain + 0.35 * gain
                    self._prev_gain = gain

                cleaned = np.fft.irfft(spec * gain[:, np.newaxis], n=n, axis=0).astype(np.float32) * win
                out_hop = self._ola_buf + cleaned[:hop]
                out_frames.append(out_hop)
                self._ola_buf = cleaned[hop:].copy()
                pos += hop

            self._in_buf = buf[pos:].copy()
            if not out_frames:
                return np.zeros_like(audio, dtype=np.float32)

            result = np.vstack(out_frames)
            return result[:, 0] if was_1d else result


class AudioAGC:
    """Configurable audio Automatic Gain Control (Off / Fast / Medium / Slow)."""

    _PARAMS: dict[str, tuple[float, float, float]] = {
        # mode: (attack_s, release_s, hang_s)
        "fast":   (0.005, 0.10, 0.05),
        "medium": (0.010, 0.40, 0.18),
        "slow":   (0.015, 1.40, 0.45),
    }

    def __init__(
        self,
        sample_rate: int = 48_000,
        mode: str = "off",
        target_rms: float = 0.25,
        max_gain_db: float = 24.0,
    ) -> None:
        self._sr = int(sample_rate)
        self._mode = mode if mode in AGC_MODES else "off"
        self._target = float(target_rms)
        self._max_gain = float(10.0 ** (max_gain_db / 20.0))
        self._min_gain = 0.05
        self._gain = 1.0
        self._hang_remaining = 0.0
        self._lock = threading.Lock()

    @property
    def mode(self) -> str:
        return self._mode

    def configure(self, mode: Optional[str] = None) -> None:
        with self._lock:
            if mode is not None and mode in AGC_MODES:
                self._mode = mode
                if self._mode == "off":
                    self._gain = 1.0
                    self._hang_remaining = 0.0

    def reset(self) -> None:
        with self._lock:
            self._gain = 1.0
            self._hang_remaining = 0.0

    def process(self, audio: np.ndarray) -> np.ndarray:
        if len(audio) == 0:
            return audio
        with self._lock:
            mode = self._mode
            if mode == "off":
                return audio
            attack_s, release_s, hang_s = self._PARAMS[mode]

            # Process in ~5 ms sub-blocks for smooth, click-free envelope tracking
            sub_len = max(64, int(self._sr * 0.005))
            n = len(audio)
            out = np.empty_like(audio, dtype=np.float32)

            pos = 0
            while pos < n:
                end = min(n, pos + sub_len)
                seg = audio[pos:end]
                dt = (end - pos) / float(self._sr)
                rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))

                if rms < 1e-5:
                    # Near silence — hold gain gently without ramping to max noise
                    desired = self._gain
                else:
                    desired = float(np.clip(self._target / rms, self._min_gain, self._max_gain))

                prev_gain = self._gain
                if desired < self._gain:
                    # Signal increased — fast attack
                    coeff = 1.0 - float(np.exp(-dt / max(attack_s, 1e-4)))
                    self._gain += coeff * (desired - self._gain)
                    self._hang_remaining = hang_s
                else:
                    # Signal dropped — hold during hang, then smooth release
                    if self._hang_remaining > 0.0:
                        self._hang_remaining = max(0.0, self._hang_remaining - dt)
                    else:
                        coeff = 1.0 - float(np.exp(-dt / max(release_s, 1e-4)))
                        self._gain += coeff * (desired - self._gain)

                # Linear ramp across the sub-block to avoid step clicks
                ramp = np.linspace(prev_gain, self._gain, end - pos, dtype=np.float32)
                if audio.ndim == 2:
                    scaled = seg * ramp[:, np.newaxis]
                else:
                    scaled = seg * ramp
                # Soft-clip ceiling at 0.95 so sudden spikes never distort harshly
                out[pos:end] = np.tanh(scaled / 0.95) * 0.95
                pos = end

            return out


class AudioFXChain:
    """Combined Notch → Spectral DNR → Audio AGC chain for DSPPipeline."""

    def __init__(
        self,
        sample_rate: int = 48_000,
        dnr_enabled: bool = False,
        dnr_strength: float = 0.6,
        notch_mode: str = "off",
        notch_freq_hz: float = 1_000.0,
        agc_mode: str = "off",
    ) -> None:
        self.notch = AudioNotchFilter(
            sample_rate=sample_rate, mode=notch_mode, freq_hz=notch_freq_hz
        )
        self.dnr = SpectralDNR(enabled=dnr_enabled, strength=dnr_strength)
        self.agc = AudioAGC(sample_rate=sample_rate, mode=agc_mode)

    def configure(
        self,
        *,
        dnr_enabled: Optional[bool] = None,
        dnr_strength: Optional[float] = None,
        notch_mode: Optional[str] = None,
        notch_freq_hz: Optional[float] = None,
        agc_mode: Optional[str] = None,
    ) -> None:
        self.notch.configure(mode=notch_mode, freq_hz=notch_freq_hz)
        self.dnr.configure(enabled=dnr_enabled, strength=dnr_strength)
        self.agc.configure(mode=agc_mode)

    def reset(self) -> None:
        self.notch.reset()
        self.dnr.reset()
        self.agc.reset()

    def process(self, audio: np.ndarray) -> np.ndarray:
        if len(audio) == 0:
            return audio
        audio = self.notch.process(audio)
        audio = self.dnr.process(audio)
        audio = self.agc.process(audio)
        return audio

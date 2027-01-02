"""ui/radio_controller.py — Radio lifecycle management.

Coordinates SDR device, DSP pipeline, and audio output start/stop/pause.
Owns the SDRDevice and DSPPipeline; takes AudioOutput and NoiseBlanker
as dependencies.
"""

from __future__ import annotations

import logging
from typing import Callable, Optional

from config.modes import AUDIO_RATE
from core.audio import AudioOutput
from core.dsp.audio_fx import AudioFXChain
from core.dsp.noise_blanker import NoiseBlanker
from core.dsp.pipeline import DSPPipeline, PipelineCallbacks
from core.sdr_device import SDRDevice

logger = logging.getLogger(__name__)


class RadioController:
    """Manages SDR device, DSP pipeline, and radio start/stop/pause."""

    def __init__(
        self,
        settings,
        audio: AudioOutput,
        noise_blanker: NoiseBlanker,
    ) -> None:
        self._settings = settings
        self._audio = audio
        self._noise_blanker = noise_blanker
        self._audio_fx = AudioFXChain(
            sample_rate=AUDIO_RATE,
            dnr_enabled=getattr(settings, "dnr_enabled", False),
            dnr_strength=getattr(settings, "dnr_strength", 0.6),
            notch_mode=getattr(settings, "notch_mode", "off"),
            notch_freq_hz=getattr(settings, "notch_freq_hz", 1_000),
            agc_mode=getattr(settings, "audio_agc_mode", "off"),
        )
        self._sdr = SDRDevice(chunk_size=settings.sdr_buffer_size, settings=settings)
        self._pipeline: Optional[DSPPipeline] = None
        self._running = False

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def running(self) -> bool:
        return self._running

    @property
    def pipeline(self) -> Optional[DSPPipeline]:
        return self._pipeline

    @property
    def audio_fx(self) -> AudioFXChain:
        return self._audio_fx

    def apply_audio_fx(self) -> None:
        """Push current settings for DNR, Notch, and Audio AGC into the live FX chain."""
        s = self._settings
        self._audio_fx.configure(
            dnr_enabled=getattr(s, "dnr_enabled", False),
            dnr_strength=getattr(s, "dnr_strength", 0.6),
            notch_mode=getattr(s, "notch_mode", "off"),
            notch_freq_hz=getattr(s, "notch_freq_hz", 1_000),
            agc_mode=getattr(s, "audio_agc_mode", "off"),
        )

    @property
    def chunk_size(self) -> int:
        return self._sdr.chunk_size

    @chunk_size.setter
    def chunk_size(self, value: int) -> None:
        self._sdr.chunk_size = value

    @property
    def sdr(self) -> SDRDevice:
        return self._sdr

    def set_error_callback(self, cb: Callable[[str], None]) -> None:
        self._sdr.on_error = cb

    def get_valid_gains(self) -> list:
        return self._sdr.get_valid_gains()

    # ------------------------------------------------------------------
    # Radio lifecycle
    # ------------------------------------------------------------------

    def start(self, callbacks: PipelineCallbacks) -> bool:
        """Open SDR, build pipeline, start capture and audio.

        Returns True on success, False if SDR couldn't be opened.
        """
        # Sync initial hardware config before open() so the backend starts
        # with the user's real settings on the first pass (avoids redundant
        # commands on rtl_tcp and honours device_index).
        s = self._settings
        self._sdr.chunk_size = s.sdr_buffer_size
        self._sdr.direct_sampling = s.direct_sampling
        self._sdr.centre_freq = self._hw_freq(s.frequency)
        self._sdr.sample_rate = s.sample_rate
        self._sdr.gain = s.gain
        self._sdr.ppm = s.ppm
        self._sdr.agc_mode = s.agc_mode
        self._sdr.offset_tuning = s.offset_tuning
        self._sdr.tuner_bandwidth = s.tuner_bandwidth
        self._sdr.tuner_dithering = s.tuner_dithering
        self._sdr.bias_tee = s.bias_tee
        self._sdr.bias_tee_gpio = s.bias_tee_gpio

        if not self._sdr.open(s.device_index):
            return False

        self._audio.audio_underruns = 0
        self._audio.audio_overruns = 0
        self._noise_blanker.threshold = s.noise_blanker_threshold
        self._noise_blanker.enabled = s.noise_blanker_enabled
        self.apply_audio_fx()
        self._audio_fx.reset()

        mode = s.mode
        wfm_kw = self.wfm_kwargs() if mode == "WFM" else {}
        nfm_kw = self.nfm_kwargs() if mode == "NFM" else {}
        # Wire auto squelch callbacks into pipeline callbacks
        callbacks.noise_db_setter = (
            lambda db: setattr(self._audio, "noise_db", db))
        callbacks.auto_squelch_threshold_setter = (
            lambda db: setattr(self._audio, "auto_squelch_threshold", db))

        self._pipeline = DSPPipeline(
            sample_rate=s.sample_rate,
            chunk_size=self._sdr.chunk_size,
            mode=mode,
            noise_blanker=self._noise_blanker,
            audio_write=self._audio.write,
            signal_db_setter=lambda db: setattr(self._audio, "signal_db", db),
            audio_underruns_getter=lambda: self._audio.audio_underruns,
            audio_overruns_getter=lambda: self._audio.audio_overruns,
            fft_size=s.fft_size,
            wfm_kwargs=wfm_kw,
            nfm_kwargs=nfm_kw,
            callbacks=callbacks,
            audio_fx=self._audio_fx,
        )

        # Sync squelch state
        self._audio.squelch_enabled = s.squelch_enabled
        self._audio.current_mode = mode
        self._pipeline.set_squelch_sensitivity(s.squelch_sensitivity)

        # Configure SDR hardware. Direct sampling first: it changes the
        # signal path, so the frequency below must be set in the right mode.
        self._sdr.set_direct_sampling(s.direct_sampling)
        self._sdr.set_frequency(self._hw_freq(s.frequency))
        self._sdr.set_sample_rate(s.sample_rate)
        self._sdr.set_gain(s.gain)
        self._sdr.set_ppm(s.ppm)
        self._sdr.set_agc_mode(s.agc_mode)
        self._sdr.set_offset_tuning(s.offset_tuning)
        self._sdr.set_tuner_bandwidth(s.tuner_bandwidth)
        self._sdr.set_dithering(s.tuner_dithering)
        self._sdr.bias_tee_gpio = s.bias_tee_gpio
        self._sdr.set_bias_tee(s.bias_tee)

        self._sdr.on_samples = self._pipeline.process
        self._sdr.start()
        self._audio.start()

        self._iq_playback_path: Optional[str] = None
        self._running = True
        return True

    def start_iq_playback(self, path: str, callbacks: PipelineCallbacks) -> Optional[dict]:
        """Play back a recorded stereo IQ WAV file through the live DSP pipeline.

        Returns metadata dict ``{"sample_rate": ..., "center_freq_hz": ...}``
        on success, or ``None`` if the file cannot be opened.
        """
        from core.iq_recorder import IQFileBackend

        if self._running:
            self.stop()

        backend = IQFileBackend(path, loop=True, realtime=True)
        s = self._settings
        self._sdr.chunk_size = s.sdr_buffer_size
        if not self._sdr.open_backend(backend):
            return None

        sr = backend.sample_rate
        self._sdr.sample_rate = sr
        self._audio.audio_underruns = 0
        self._audio.audio_overruns = 0
        self._noise_blanker.threshold = s.noise_blanker_threshold
        self._noise_blanker.enabled = s.noise_blanker_enabled
        self.apply_audio_fx()
        self._audio_fx.reset()

        mode = s.mode
        wfm_kw = self.wfm_kwargs() if mode == "WFM" else {}
        nfm_kw = self.nfm_kwargs() if mode == "NFM" else {}
        callbacks.noise_db_setter = (
            lambda db: setattr(self._audio, "noise_db", db))
        callbacks.auto_squelch_threshold_setter = (
            lambda db: setattr(self._audio, "auto_squelch_threshold", db))

        self._pipeline = DSPPipeline(
            sample_rate=sr,
            chunk_size=self._sdr.chunk_size,
            mode=mode,
            noise_blanker=self._noise_blanker,
            audio_write=self._audio.write,
            signal_db_setter=lambda db: setattr(self._audio, "signal_db", db),
            audio_underruns_getter=lambda: self._audio.audio_underruns,
            audio_overruns_getter=lambda: self._audio.audio_overruns,
            fft_size=s.fft_size,
            wfm_kwargs=wfm_kw,
            nfm_kwargs=nfm_kw,
            callbacks=callbacks,
            audio_fx=self._audio_fx,
        )

        self._audio.squelch_enabled = s.squelch_enabled
        self._audio.current_mode = mode
        self._pipeline.set_squelch_sensitivity(s.squelch_sensitivity)

        self._sdr.on_samples = self._pipeline.process
        self._sdr.start()
        self._audio.start()

        self._iq_playback_path = path
        self._running = True
        return {
            "sample_rate": sr,
            "center_freq_hz": backend.center_freq_hz,
        }

    @property
    def iq_playback_path(self) -> Optional[str]:
        return getattr(self, "_iq_playback_path", None)

    def stop(self) -> None:
        """Stop capture, close SDR, stop audio, destroy pipeline."""
        self._running = False
        self._iq_playback_path = None
        if self._pipeline is not None:
            self._pipeline.iq_tap = None
        self._sdr.stop()
        self._sdr.on_samples = None
        self._sdr.close()
        self._audio.stop()
        self._pipeline = None

    # ------------------------------------------------------------------
    # Hardware / pipeline control
    # ------------------------------------------------------------------

    def _hw_freq(self, freq_hz: int) -> int:
        """Map a real (display) frequency to the hardware LO frequency.

        With an upconverter, the dongle tunes ``freq + upconverter_offset``
        while the rest of the app keeps the real HF frequency.
        """
        return freq_hz + self._settings.upconverter_offset

    def set_frequency(self, freq_hz: int) -> None:
        """Tune SDR (via upconverter offset) and notify pipeline of retune."""
        self._sdr.set_frequency(self._hw_freq(freq_hz))
        if self._pipeline is not None:
            self._pipeline.notify_retune()
        # Force squelch gate closed so it must re-open based on the new
        # frequency's metrics.  Prevents stale open state during scanning.
        if hasattr(self._audio, "_sq_open"):
            self._audio._sq_open = False
            self._audio._sq_hang_remaining = 0

    def set_mode(
        self,
        mode: str,
        wfm_kwargs: Optional[dict] = None,
        nfm_kwargs: Optional[dict] = None,
    ) -> None:
        """Change demod mode on pipeline and set tuner BW to auto."""
        if self._pipeline is not None:
            self._pipeline.set_mode(mode, wfm_kwargs or {}, nfm_kwargs or {})
        self._audio.current_mode = mode
        if self._running:
            self._sdr.set_tuner_bandwidth(0)

    def apply_rf_settings(self) -> bool:
        """Apply RF settings to SDR hardware.

        Returns True if a full restart is required (buffer size, sample rate,
        or direct sampling changed — each alters the capture/DSP pipeline).
        """
        s = self._settings
        need_restart = self._running and (
            self._sdr.chunk_size != s.sdr_buffer_size
            or self._sdr.sample_rate != s.sample_rate
            or self._sdr.direct_sampling != s.direct_sampling
        )
        self._sdr.chunk_size = s.sdr_buffer_size
        if not need_restart and self._running:
            self._sdr.set_gain(s.gain)
            self._sdr.set_ppm(s.ppm)
            self._sdr.set_sample_rate(s.sample_rate)
            self._sdr.set_agc_mode(s.agc_mode)
            self._sdr.set_offset_tuning(s.offset_tuning)
            self._sdr.set_tuner_bandwidth(s.tuner_bandwidth)
            self._sdr.set_dithering(s.tuner_dithering)
            self._sdr.bias_tee_gpio = s.bias_tee_gpio
            self._sdr.set_bias_tee(s.bias_tee)
            # Re-tune so a changed upconverter offset takes effect now.
            self._sdr.set_frequency(self._hw_freq(s.frequency))
        return need_restart

    @property
    def applied_tuner_bandwidth(self) -> int:
        """Actual IF bandwidth (Hz) the tuner applied for the last request."""
        return self._sdr.applied_tuner_bandwidth

    def rebuild_wfm(self) -> None:
        """Rebuild WFM demodulator from current settings."""
        if self._running and self._settings.mode == "WFM" and self._pipeline:
            self._pipeline.rebuild_demodulator(wfm_kwargs=self.wfm_kwargs())

    def rebuild_nfm(self) -> None:
        """Rebuild NFM demodulator from current settings."""
        if self._running and self._settings.mode == "NFM" and self._pipeline:
            self._pipeline.rebuild_demodulator(nfm_kwargs=self.nfm_kwargs())

    def wfm_kwargs(self) -> dict:
        """Build WFM demodulator kwargs from current settings."""
        return dict(
            deemphasis=self._settings.wfm_deemphasis,
            region=getattr(self._settings, "region", "auto"),
            stereo_mode=self._settings.wfm_stereo_mode,
            hiblend_enabled=self._settings.wfm_hiblend_enabled,
            rds_enabled=self._settings.wfm_rds_enabled,
        )

    def nfm_kwargs(self) -> dict:
        """Build NFM demodulator kwargs from current settings."""
        return dict(
            deviation=self._settings.nfm_deviation,
            ctcss_notch=self._settings.nfm_ctcss_notch,
        )

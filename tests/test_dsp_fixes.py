"""tests/test_dsp_fixes.py — Regression tests for DSP, scanner, and formatting fixes."""
from __future__ import annotations

import numpy as np
import pytest

from core.dsp.ctcss import CTCSSDetector
from core.dsp.demodulator import (
    AMDemodulator,
    CWDemodulator,
    NFMDemodulator,
    SSBDemodulator,
    WFMDemodulator,
)
from core.dsp.filters import StatefulDecimator
from core.dsp.spectrum import SpectrumAnalyser
from core.scanner import Scanner
from ui.formatting import parse_freq


class TestSSBSidebandRejection:
    """Verify SSBDemodulator selects the requested sideband and rejects the image."""

    @staticmethod
    def _tone_iq(freq_hz: float, sr: int = 240_000, n: int = 48_000) -> np.ndarray:
        t = np.arange(n, dtype=np.float64) / sr
        return np.exp(1j * 2.0 * np.pi * freq_hz * t).astype(np.complex64)

    def test_usb_passes_positive_rejects_negative(self) -> None:
        demod_pos = SSBDemodulator(240_000, 48_000, upper=True)
        demod_neg = SSBDemodulator(240_000, 48_000, upper=True)

        out_pos = demod_pos.process(self._tone_iq(+1000.0))
        out_neg = demod_neg.process(self._tone_iq(-1000.0))

        # Ignore filter settling transients at the start and end
        rms_pos = float(np.sqrt(np.mean(out_pos[500:-500] ** 2)))
        rms_neg = float(np.sqrt(np.mean(out_neg[500:-500] ** 2)))
        assert rms_pos > 0.1
        rejection_db = 20.0 * np.log10(rms_pos / max(rms_neg, 1e-12))
        assert rejection_db > 30.0, f"USB rejection too low: {rejection_db:.1f} dB"

    def test_lsb_passes_negative_rejects_positive(self) -> None:
        demod_neg = SSBDemodulator(240_000, 48_000, upper=False)
        demod_pos = SSBDemodulator(240_000, 48_000, upper=False)

        out_neg = demod_neg.process(self._tone_iq(-1000.0))
        out_pos = demod_pos.process(self._tone_iq(+1000.0))

        rms_neg = float(np.sqrt(np.mean(out_neg[500:-500] ** 2)))
        rms_pos = float(np.sqrt(np.mean(out_pos[500:-500] ** 2)))
        assert rms_neg > 0.1
        rejection_db = 20.0 * np.log10(rms_neg / max(rms_pos, 1e-12))
        assert rejection_db > 30.0, f"LSB rejection too low: {rejection_db:.1f} dB"


class TestNFMCtcssNotch:
    """Verify CTCSS detector thresholds and NFM notch drop-and-resume safety."""

    def test_ctcss_detects_real_tone_and_rejects_noise(self) -> None:
        det = CTCSSDetector(sample_rate=48_000)
        rng = np.random.default_rng(42)
        t = np.arange(48_000, dtype=np.float64) / 48_000

        # Pure white noise must NOT false-trigger any CTCSS tone
        noise = (rng.standard_normal(48_000) * 0.5).astype(np.float32)
        det.process(noise)
        assert det.detected_tone is None

        # Clear 100.0 Hz tone mixed with moderate noise must lock onto 100.0 Hz
        det = CTCSSDetector(sample_rate=48_000)
        sig = (0.3 * np.sin(2.0 * np.pi * 100.0 * t) + 0.05 * rng.standard_normal(48_000)).astype(np.float32)
        det.process(sig)
        assert det.detected_tone == 100.0

    def test_nfm_notch_drop_and_resume_does_not_crash(self) -> None:
        demod = NFMDemodulator(240_000, 48_000, ctcss_notch=True)
        # Synthesize NFM carrier modulated with a 100.0 Hz CTCSS sub-audible tone
        sr = 240_000
        n = 60_000
        t = np.arange(n, dtype=np.float64) / sr
        phase = (500.0 / 100.0) * (-np.cos(2.0 * np.pi * 100.0 * t))
        iq_tone = np.exp(1j * phase).astype(np.complex64)
        iq_unmod = np.ones(n, dtype=np.complex64)

        # Feed tone -> drop tone -> re-introduce same tone (previously crashed with ValueError)
        for _ in range(3):
            out = demod.process(iq_tone)
            assert len(out) > 0
        for _ in range(3):
            out = demod.process(iq_unmod)
            assert len(out) > 0
        for _ in range(3):
            out = demod.process(iq_tone)
            assert len(out) > 0


class TestPhaseContinuityAndEmptyChunks:
    """Verify chunk-boundary phase continuity and empty-chunk safety across demodulators."""

    @pytest.mark.parametrize(
        "factory",
        [
            lambda: WFMDemodulator(240_000, 48_000, rds_enabled=False),
            lambda: NFMDemodulator(240_000, 48_000),
            lambda: AMDemodulator(240_000, 48_000),
            lambda: SSBDemodulator(240_000, 48_000, upper=True),
            lambda: CWDemodulator(240_000, 48_000),
        ],
    )
    def test_empty_chunk_safe(self, factory) -> None:
        demod = factory()
        out = demod.process(np.empty(0, dtype=np.complex64))
        assert len(out) == 0

    def test_fm_chunk_boundary_no_spike(self) -> None:
        # Constant +5 kHz offset carrier should yield constant DC output with no boundary glitch
        sr = 240_000
        t = np.arange(48_000, dtype=np.float64) / sr
        iq = np.exp(1j * 2.0 * np.pi * 5_000.0 * t).astype(np.complex64)

        demod = NFMDemodulator(sr, 48_000, ctcss_notch=False)
        chunks = [demod.process(iq[i : i + 4_800]) for i in range(0, len(iq), 4_800)]
        joined = np.concatenate(chunks)[2000:]
        # Peak-to-peak variation across chunk boundaries should be tiny
        assert float(np.max(joined) - np.min(joined)) < 0.05

    def test_decimator_factor_one_passthrough(self) -> None:
        dec = StatefulDecimator(factor=1, input_rate=48_000)
        x = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        np.testing.assert_array_equal(dec.process(x), x)


class TestSpectrumAndScannerAndFormatting:
    def test_spectrum_first_frame_has_no_zero_dbfs_spike(self) -> None:
        analyser = SpectrumAnalyser(fft_size=1024, avg_count=5)
        rng = np.random.default_rng(7)
        quiet_iq = ((rng.standard_normal(2048) + 1j * rng.standard_normal(2048)) * 1e-3).astype(np.complex64)
        spec1 = analyser.process(quiet_iq)
        spec2 = analyser.process(quiet_iq)
        # First frame must seed the EMA directly (identical to feeding the same frame again)
        np.testing.assert_allclose(spec1, spec2, atol=1e-4)

    def test_scanner_skip_prevents_logging_skipped_frequency(self, monkeypatch) -> None:
        monkeypatch.setattr("core.scanner.DWELL_SECONDS", 0.0)
        monkeypatch.setattr("core.scanner.time.sleep", lambda _s: None)
        found = []
        tuned = []

        def tune(freq: int) -> None:
            tuned.append(freq)
            if freq == 145_000_000:
                scanner.skip()

        scanner = Scanner(
            set_frequency_cb=tune,
            get_signal_db_cb=lambda: -20.0,
            get_squelch_open_cb=lambda: True,
        )
        scanner.on_signal_found = found.append
        scanner.start_list([145_000_000, 145_500_000], ["SkipMe", "KeepMe"])
        if scanner._thread is not None:
            scanner._thread.join(timeout=2.0)

        assert [r.freq_hz for r in found] == [145_500_000]
        assert not scanner.is_running
        assert not scanner.holding

    def test_parse_freq_comma_and_rounding(self) -> None:
        assert parse_freq("98,1 MHz") == 98_100_000
        assert parse_freq("98,1", default_unit="mhz") == 98_100_000
        assert parse_freq("1024.1 kHz") == 1_024_100
        assert parse_freq("145.35 MHz") == 145_350_000

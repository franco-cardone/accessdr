"""Tests for Phase 2 modern RX DSP FX, Dual VFO/Split/Repeater, IQ record/play, and Hamlib rigctld."""

from __future__ import annotations

import json
import os
import socket
import time

import numpy as np
import pytest

from config.settings import Settings
from core.dsp.audio_fx import AudioAGC, AudioFXChain, AudioNotchFilter, SpectralDNR
from core.iq_recorder import IQFileBackend, IQRecorder, make_iq_filename, probe_iq_wav
from core.rigctld import RigctldCallbacks, RigctldServer
from core.vfo_state import VfoController, VfoSlot


# ======================================================================
# 1. Audio DSP FX: Notch, Spectral DNR, Audio AGC, AudioFXChain
# ======================================================================

class TestAudioNotchFilter:
    def test_manual_notch_attenuates_target_tone(self):
        sr = 48_000
        t = np.arange(sr // 2, dtype=np.float32) / sr  # 0.5 s
        tone = (0.5 * np.sin(2.0 * np.pi * 1_000.0 * t)).astype(np.float32)

        notch = AudioNotchFilter(sample_rate=sr, mode="manual", freq_hz=1_000.0, q=20.0)
        # Process in chunks to verify stateful continuity across boundaries
        chunks = [notch.process(tone[i:i + 2048]) for i in range(0, len(tone), 2048)]
        out = np.concatenate(chunks)

        # Compare steady-state tail (second half)
        in_rms = float(np.sqrt(np.mean(tone[len(tone) // 2:] ** 2)))
        out_rms = float(np.sqrt(np.mean(out[len(out) // 2:] ** 2)))
        attenuation_db = 20.0 * np.log10(max(out_rms, 1e-9) / max(in_rms, 1e-9))
        assert attenuation_db < -15.0

    def test_auto_notch_detects_and_suppresses_carrier(self):
        sr = 48_000
        rng = np.random.default_rng(42)
        n = sr  # 1 second
        t = np.arange(n, dtype=np.float32) / sr
        carrier = 0.4 * np.sin(2.0 * np.pi * 1_500.0 * t)
        noise = 0.03 * rng.standard_normal(n)
        sig = (carrier + noise).astype(np.float32)

        notch = AudioNotchFilter(sample_rate=sr, mode="auto")
        chunks = [notch.process(sig[i:i + 2048]) for i in range(0, n, 2048)]
        out = np.concatenate(chunks)

        assert notch.detected_freq_hz is not None
        assert abs(notch.detected_freq_hz - 1_500.0) < 60.0

        tail_in = float(np.sqrt(np.mean(sig[-8192:] ** 2)))
        tail_out = float(np.sqrt(np.mean(out[-8192:] ** 2)))
        assert tail_out < tail_in * 0.35

    def test_manual_notch_stereo_preserves_shape(self):
        sr = 48_000
        t = np.arange(4096, dtype=np.float32) / sr
        mono = (0.4 * np.sin(2.0 * np.pi * 1_000.0 * t)).astype(np.float32)
        stereo = np.column_stack([mono, mono])
        notch = AudioNotchFilter(sample_rate=sr, mode="manual", freq_hz=1_000.0)
        out = notch.process(stereo)
        assert out.shape == stereo.shape
        assert out.dtype == np.float32


class TestSpectralDNR:
    def test_dnr_reduces_stationary_noise(self):
        rng = np.random.default_rng(123)
        noise = (0.15 * rng.standard_normal(24_000)).astype(np.float32)
        dnr = SpectralDNR(enabled=True, strength=0.8)
        chunks = [dnr.process(noise[i:i + 1024]) for i in range(0, len(noise), 1024)]
        out = np.concatenate(chunks)

        in_rms = float(np.sqrt(np.mean(noise[8192:] ** 2)))
        out_rms = float(np.sqrt(np.mean(out[8192:] ** 2)))
        assert out_rms < in_rms * 0.55

    def test_dnr_stereo_and_bypass(self):
        rng = np.random.default_rng(7)
        stereo = (0.1 * rng.standard_normal((2048, 2))).astype(np.float32)

        dnr_off = SpectralDNR(enabled=False, strength=0.7)
        np.testing.assert_array_equal(dnr_off.process(stereo), stereo)

        dnr_on = SpectralDNR(enabled=True, strength=0.6)
        out = dnr_on.process(stereo)
        assert out.shape == stereo.shape
        assert out.dtype == np.float32


class TestAudioAGC:
    def test_agc_boosts_quiet_signal_and_limits_loud_signal(self):
        sr = 48_000
        t = np.arange(sr // 2, dtype=np.float32) / sr

        quiet = (0.02 * np.sin(2.0 * np.pi * 800.0 * t)).astype(np.float32)
        agc_q = AudioAGC(sample_rate=sr, mode="fast")
        out_q = np.concatenate([agc_q.process(quiet[i:i + 1024]) for i in range(0, len(quiet), 1024)])
        q_in_rms = float(np.sqrt(np.mean(quiet[-8192:] ** 2)))
        q_out_rms = float(np.sqrt(np.mean(out_q[-8192:] ** 2)))
        assert q_out_rms > q_in_rms * 3.0

        loud = (0.9 * np.sin(2.0 * np.pi * 800.0 * t)).astype(np.float32)
        agc_l = AudioAGC(sample_rate=sr, mode="fast")
        out_l = np.concatenate([agc_l.process(loud[i:i + 1024]) for i in range(0, len(loud), 1024)])
        l_in_rms = float(np.sqrt(np.mean(loud[-8192:] ** 2)))
        l_out_rms = float(np.sqrt(np.mean(out_l[-8192:] ** 2)))
        assert l_out_rms < l_in_rms * 0.65
        assert float(np.max(np.abs(out_l))) <= 1.0

    def test_audio_fx_chain_configure_and_process(self):
        chain = AudioFXChain(sample_rate=48_000)
        x = np.linspace(-0.2, 0.2, 2048, dtype=np.float32)
        # All off -> pass-through
        np.testing.assert_array_equal(chain.process(x), x)

        chain.configure(
            dnr_enabled=True,
            dnr_strength=0.5,
            notch_mode="manual",
            notch_freq_hz=1200,
            agc_mode="medium",
        )
        y = chain.process(x)
        assert y.shape == x.shape
        assert y.dtype == np.float32


# ======================================================================
# 2. Dual VFO A/B, Split, Repeater Shift & Reverse
# ======================================================================

class TestVfoController:
    def test_swap_and_copy_vfo(self):
        vc = VfoController(
            vfo_a=VfoSlot(145_500_000, "NFM", 12_500),
            vfo_b=VfoSlot(7_100_000, "LSB", 2_700),
            active="A",
        )
        assert vc.active == "A"
        assert vc.rx_frequency() == 145_500_000

        slot_b = vc.swap()
        assert vc.active == "B"
        assert slot_b.frequency == 7_100_000
        assert slot_b.mode == "LSB"

        copied = vc.copy_active_to_inactive()
        assert copied.frequency == 7_100_000
        assert copied.mode == "LSB"
        assert vc.vfo_a.frequency == 7_100_000

    def test_repeater_shift_and_reverse_preserves_slot(self):
        vc = VfoController(
            vfo_a=VfoSlot(146_940_000, "NFM", 12_500),
            vfo_b=VfoSlot(145_500_000, "NFM", 12_500),
            repeater_shift="minus",
            repeater_offset_hz=600_000,
        )
        assert vc.rx_frequency() == 146_940_000
        assert vc.tx_frequency() == 146_340_000

        assert vc.toggle_reverse() is True
        assert vc.rx_frequency() == 146_340_000
        assert vc.tx_frequency() == 146_940_000
        # Stored VFO A frequency must remain untouched during Reverse
        assert vc.vfo_a.frequency == 146_940_000

        assert vc.toggle_reverse() is False
        assert vc.rx_frequency() == 146_940_000

        assert vc.cycle_repeater_shift() == "plus"
        assert vc.tx_frequency() == 147_540_000

        assert vc.cycle_repeater_shift() == "simplex"
        assert vc.tx_frequency() == 146_940_000
        assert vc.toggle_reverse() is False

    def test_split_and_settings_round_trip(self):
        s = Settings()
        s.frequency = 14_074_000
        s.mode = "USB"
        s.bandwidth = 2_700
        s.vfo_b_frequency = 14_080_000
        s.vfo_b_mode = "USB"
        s.vfo_b_bandwidth = 2_700
        s.vfo_split = True
        s.repeater_shift = "simplex"
        s.repeater_offset_hz = 600_000

        vc = VfoController.from_settings(s)
        assert vc.split is True
        assert vc.rx_frequency() == 14_074_000
        assert vc.tx_frequency() == 14_080_000

        vc.swap()
        assert vc.active == "B"
        assert vc.rx_frequency() == 14_080_000
        assert vc.tx_frequency() == 14_074_000

        s2 = Settings()
        vc.sync_to_settings(s2)
        assert s2.active_vfo == "B"
        assert s2.frequency == 14_080_000
        assert s2.vfo_b_frequency == 14_074_000
        assert s2.vfo_split is True

        vc2 = VfoController.from_settings(s2)
        assert vc2.active == "B"
        assert vc2.rx_frequency() == 14_080_000
        assert vc2.tx_frequency() == 14_074_000


# ======================================================================
# 3. Raw IQ WAV Recording + SigMF Metadata + Offline IQ Playback
# ======================================================================

class TestIQRecorderAndPlayback:
    def test_record_probe_and_playback_round_trip(self, tmp_path):
        sr = 240_000
        cf = 145_500_000
        fname = make_iq_filename(cf, sr)
        wav_path = str(tmp_path / fname)

        t = np.arange(8192, dtype=np.float32) / sr
        iq_in = (0.5 * np.exp(1j * 2.0 * np.pi * 12_000.0 * t)).astype(np.complex64)

        rec = IQRecorder()
        assert rec.start(wav_path, sample_rate=sr, center_freq_hz=cf) is True
        assert rec.is_recording is True
        rec.write(iq_in[:4096])
        rec.write(iq_in[4096:])
        out_path = rec.stop()
        assert out_path == wav_path
        assert rec.is_recording is False
        assert rec.dropped_chunks == 0

        # Verify SigMF sidecar metadata exists and matches
        meta_path = os.path.splitext(wav_path)[0] + ".sigmf-meta"
        assert os.path.isfile(meta_path)
        with open(meta_path, "r", encoding="utf-8") as fh:
            meta = json.load(fh)
        assert meta["global"]["core:sample_rate"] == sr
        assert meta["captures"][0]["core:frequency"] == cf

        # Probe with SigMF metadata
        info = probe_iq_wav(wav_path)
        assert info["sample_rate"] == sr
        assert info["center_freq_hz"] == cf
        assert info["frames"] == 8192

        # Probe fallback from filename when .sigmf-meta is absent
        os.remove(meta_path)
        info_fallback = probe_iq_wav(wav_path)
        assert info_fallback["center_freq_hz"] == cf

        # Stream back via IQFileBackend (non-looping, non-realtime)
        backend = IQFileBackend(wav_path, loop=False, realtime=False)
        assert backend.open(0, {}) is True
        assert backend.sample_rate == sr
        assert backend.center_freq_hz == cf

        received = []
        backend.stream_loop(
            chunk_size=4096,
            running=lambda: True,
            on_samples=received.append,
            on_error=None,
        )
        backend.close()
        iq_out = np.concatenate(received)
        assert len(iq_out) == len(iq_in)
        # 16-bit quantization error is tiny (< 1e-3)
        np.testing.assert_allclose(iq_out.real, iq_in.real, atol=2e-3)
        np.testing.assert_allclose(iq_out.imag, iq_in.imag, atol=2e-3)


# ======================================================================
# 4. Hamlib rigctld TCP CAT Server
# ======================================================================

class TestRigctldServer:
    def _make_server(self):
        state = {
            "freq": 145_500_000,
            "mode": "NFM",
            "bw": 12_500,
            "vfo": "VFOA",
            "split": False,
            "tx_freq": 145_500_000,
            "strength": -42.0,
        }

        def set_freq(hz: int):
            state["freq"] = hz

        def set_mode(m: str, bw: int):
            state["mode"] = m
            if bw > 0:
                state["bw"] = bw

        def set_vfo(v: str):
            state["vfo"] = v

        def set_split(en: bool, _tx: str):
            state["split"] = en

        def set_split_freq(hz: int):
            state["tx_freq"] = hz
            state["split"] = True

        cb = RigctldCallbacks(
            get_freq=lambda: state["freq"],
            set_freq=set_freq,
            get_mode=lambda: (state["mode"], state["bw"]),
            set_mode=set_mode,
            get_vfo=lambda: state["vfo"],
            set_vfo=set_vfo,
            get_split=lambda: (state["split"], "VFOB"),
            set_split=set_split,
            get_split_freq=lambda: state["tx_freq"],
            set_split_freq=set_split_freq,
            get_strength_db=lambda: state["strength"],
        )
        return RigctldServer(cb, host="127.0.0.1", port=0), state

    def test_protocol_commands(self):
        srv, state = self._make_server()

        assert srv.handle_command("f") == ("145500000\n", False)
        assert srv.handle_command("F 7074000") == ("RPRT 0\n", False)
        assert state["freq"] == 7_074_000

        assert srv.handle_command("m") == ("FM\n12500\n", False)
        assert srv.handle_command("M PKTUSB 2700") == ("RPRT 0\n", False)
        assert state["mode"] == "USB"
        assert state["bw"] == 2700
        assert srv.handle_command("m") == ("USB\n2700\n", False)

        assert srv.handle_command("v") == ("VFOA\n", False)
        assert srv.handle_command("V VFOB") == ("RPRT 0\n", False)
        assert srv.handle_command("v") == ("VFOB\n", False)

        assert srv.handle_command("s") == ("0\nVFOB\n", False)
        assert srv.handle_command("S 1 VFOB") == ("RPRT 0\n", False)
        assert srv.handle_command("s") == ("1\nVFOB\n", False)

        assert srv.handle_command("I 146340000") == ("RPRT 0\n", False)
        assert srv.handle_command("i") == ("146340000\n", False)

        # PTT RX-only safety
        assert srv.handle_command("t") == ("0\n", False)
        assert srv.handle_command("T 0") == ("RPRT 0\n", False)
        assert srv.handle_command("T 1") == ("RPRT -11\n", False)

        # Signal strength (relative to -30 dBFS nominal S9 -> -42 + 30 = -12)
        assert srv.handle_command("l STRENGTH") == ("-12\n", False)

        # Extended response mode (+) and handshake commands
        ext_reply, close = srv.handle_command("+f")
        assert not close
        assert "7074000\nRPRT 0\n" in ext_reply
        assert srv.handle_command("\\chk_vfo") == ("0\n", False)
        dump, close = srv.handle_command("\\dump_state")
        assert not close
        assert dump.startswith("0\n2\n")

        # Quit
        assert srv.handle_command("q") == ("", True)

        # Invalid commands / args
        assert srv.handle_command("F -5")[0] == "RPRT -1\n"
        assert srv.handle_command("M UNKNOWNMODE")[0] == "RPRT -1\n"
        assert srv.handle_command("ZZUNKNOWN")[0] == "RPRT -4\n"

    def test_live_tcp_socket_round_trip(self):
        srv, state = self._make_server()
        assert srv.start() is True
        assert srv.is_running is True
        assert srv.port > 0

        try:
            with socket.create_connection(("127.0.0.1", srv.port), timeout=2.0) as sock:
                sock.sendall(b"f\nF 14074000\nf\nm\nq\n")
                chunks = []
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    try:
                        data = sock.recv(4096)
                        if not data:
                            break
                        chunks.append(data)
                    except socket.timeout:
                        break
                response = b"".join(chunks).decode("utf-8")
            assert "145500000\nRPRT 0\n14074000\nFM\n12500\n" == response
            assert state["freq"] == 14_074_000
        finally:
            srv.stop()
            assert srv.is_running is False

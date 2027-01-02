"""config/modes.py — Demodulation mode, bandwidth, and tuning step constants."""

from __future__ import annotations

import builtins

N_ = getattr(builtins, "N_", lambda s: s)

MODES = ["WFM", "NFM", "AM", "USB", "LSB", "CW", "DSB"]

MODE_KEYS = {
    "W": "WFM", "N": "NFM", "A": "AM",
    "U": "USB", "L": "LSB", "C": "CW", "D": "DSB",
}

STEPS = [
    1, 10, 50, 100, 250, 500,
    1_000, 2_500, 5_000, 6_250, 8_333, 9_000, 10_000, 12_500, 15_000, 20_000,
    25_000, 50_000, 100_000, 200_000, 250_000, 500_000,
    1_000_000, 2_500_000, 5_000_000, 10_000_000,
]

STEP_LABELS = [
    N_("1 Hz"), N_("10 Hz"), N_("50 Hz"), N_("100 Hz"), N_("250 Hz"), N_("500 Hz"),
    N_("1 kHz"), N_("2.5 kHz"), N_("5 kHz"), N_("6.25 kHz"), N_("8.33 kHz"),
    N_("9 kHz"), N_("10 kHz"), N_("12.5 kHz"), N_("15 kHz"), N_("20 kHz"),
    N_("25 kHz"), N_("50 kHz"), N_("100 kHz"), N_("200 kHz"), N_("250 kHz"), N_("500 kHz"),
    N_("1 MHz"), N_("2.5 MHz"), N_("5 MHz"), N_("10 MHz"),
]

BW_OPTIONS = {
    "WFM":  [(200_000, "200 kHz"), (180_000, "180 kHz"), (150_000, "150 kHz")],
    "NFM":  [(12_500, "12.5 kHz"), (25_000, "25 kHz")],
    "AM":   [(6_000, "6 kHz"), (10_000, "10 kHz")],
    "USB":  [(2_700, "2.7 kHz"), (3_000, "3 kHz")],
    "LSB":  [(2_700, "2.7 kHz"), (3_000, "3 kHz")],
    "CW":   [(500, "500 Hz"), (250, "250 Hz"), (1_000, "1 kHz")],
    "DSB":  [(6_000, "6 kHz"), (10_000, "10 kHz")],
}

AUDIO_RATE = 48_000

BASEBAND_RATE = 240_000  # default; overridden per-session by baseband_rate_for()


def baseband_rate_for(sample_rate: int) -> int:
    """Pick a baseband rate with an exact integer decimation factor.

    Returns sample_rate / factor where factor yields a rate in 200–400 kHz
    that is closest to 240 kHz (the ideal baseband width for WFM).
    """
    best = None
    for factor in range(2, 21):
        if sample_rate % factor == 0:
            bb = sample_rate // factor
            if 200_000 <= bb <= 400_000:
                if best is None or abs(bb - 240_000) < abs(best - 240_000):
                    best = bb
    if best is not None:
        return best
    # Fallback: closest integer factor to 240 kHz target
    factor = max(1, round(sample_rate / 240_000))
    if sample_rate % factor == 0:
        return sample_rate // factor
    return sample_rate  # no decimation

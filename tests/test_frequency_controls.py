"""tests/test_frequency_controls.py — Tests for frequency formatting, parsing, units, and tuning steps."""
from __future__ import annotations

import pytest

from config.modes import STEP_LABELS, STEPS
from config.regions import PROFILES, bands_for_region
from config.settings import Settings
from ui.formatting import (
    DISPLAY_UNIT_CODES,
    FREQ_UNITS,
    auto_freq_unit,
    canonical_unit,
    detect_inline_unit,
    fmt_freq,
    freq_number,
    freq_unit,
    get_display_unit,
    parse_freq,
    set_display_unit,
    split_freq_text,
)


@pytest.fixture(autouse=True)
def _reset_display_unit():
    prev = get_display_unit()
    set_display_unit("auto")
    yield
    set_display_unit(prev)


class TestFrequencyFormattingAndUnits:
    def test_auto_mode_boundaries(self) -> None:
        assert fmt_freq(500) == "500 Hz"
        assert fmt_freq(530_000) == "530 kHz"
        assert fmt_freq(14_230_500) == "14230.5 kHz"
        assert fmt_freq(98_100_000) == "98.100 MHz"
        assert fmt_freq(476_437_500) == "476.4375 MHz"
        assert fmt_freq(1_090_000_000) == "1.090 GHz"
        assert fmt_freq(1_575_420_000) == "1.57542 GHz"

    def test_forced_display_units(self) -> None:
        hz = 98_100_000
        set_display_unit("hz")
        assert fmt_freq(hz) == "98100000 Hz"
        assert freq_unit(hz) == "Hz"
        assert freq_number(hz) == "98100000"

        set_display_unit("khz")
        assert fmt_freq(hz) == "98100 kHz"
        assert freq_unit(hz) == "kHz"

        set_display_unit("mhz")
        assert fmt_freq(710_000) == "0.710 MHz"
        assert fmt_freq(hz) == "98.100 MHz"

        set_display_unit("ghz")
        assert fmt_freq(hz) == "0.0981 GHz"
        assert fmt_freq(1_090_000_000) == "1.090 GHz"

    def test_invalid_display_unit_falls_back_to_auto(self) -> None:
        assert set_display_unit("THz") == "auto"
        assert get_display_unit() == "auto"
        assert auto_freq_unit(710_000) == "kHz"
        assert auto_freq_unit(1_090_000_000) == "GHz"

    def test_canonical_unit_and_constants(self) -> None:
        assert FREQ_UNITS == ("Hz", "kHz", "MHz", "GHz")
        assert DISPLAY_UNIT_CODES == ("auto", "hz", "khz", "mhz", "ghz")
        assert canonical_unit("KHZ") == "kHz"
        assert canonical_unit("ghz") == "GHz"
        with pytest.raises(ValueError):
            canonical_unit("thz")


class TestFrequencyParsing:
    def test_parse_all_units_and_decimals(self) -> None:
        assert parse_freq("710", default_unit="kHz") == 710_000
        assert parse_freq("710", default_unit="MHz") == 710_000_000
        assert parse_freq("710 khz", default_unit="MHz") == 710_000
        assert parse_freq("98,1", default_unit="MHz") == 98_100_000
        assert parse_freq(".5 MHz") == 500_000
        assert parse_freq("1.09 GHz") == 1_090_000_000
        assert parse_freq("1,57542 ghz") == 1_575_420_000
        assert parse_freq("476.4375 MHz") == 476_437_500
        assert parse_freq("123456 Hz") == 123_456

    def test_parse_rejects_bad_input(self) -> None:
        for bad in ("", "   ", "abc", "-100 kHz", "98.1 THz", "1.2.3 MHz"):
            with pytest.raises(ValueError):
                parse_freq(bad)

    def test_inline_unit_detection_and_split(self) -> None:
        assert detect_inline_unit("710 khz") == "kHz"
        assert detect_inline_unit("1.09 GHZ") == "GHz"
        assert detect_inline_unit("98.1") is None
        assert split_freq_text("530 kHz") == ("530", "kHz")
        assert split_freq_text("145.5") == ("145.5", None)


class TestExpandedTuningSteps:
    def test_steps_and_labels_consistent_and_sorted(self) -> None:
        assert len(STEPS) == len(STEP_LABELS)
        assert len(STEPS) >= 20
        assert STEPS == sorted(set(STEPS))
        for expected in (1, 50, 500, 1_000, 2_500, 5_000, 6_250, 8_333, 9_000, 10_000,
                         12_500, 25_000, 50_000, 100_000, 200_000, 1_000_000, 5_000_000, 10_000_000):
            assert expected in STEPS

    def test_all_regional_band_steps_exist_in_steps(self) -> None:
        # DECT uses a dedicated 1.728 MHz TDMA carrier spacing preserved as a custom band step.
        custom_only = {1_728_000}
        for region_code in PROFILES:
            for band_name, entry in bands_for_region(region_code).items():
                step = entry[4]
                if step > 0 and step not in custom_only:
                    assert step in STEPS, (
                        f"Band {band_name!r} in region {region_code!r} has step {step} missing from STEPS"
                    )


class TestSettingsFreqUnitPersistence:
    def test_freq_unit_round_trip(self, tmp_path) -> None:
        path = str(tmp_path / "settings.json")
        s = Settings(freq_unit="khz", step=12_500)
        s.save(path)
        loaded = Settings.load(path)
        assert loaded.freq_unit == "khz"
        assert loaded.step == 12_500

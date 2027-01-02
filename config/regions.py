"""config/regions.py — International ITU radio region profiles.

Covers ITU Region 1 (Europe / Africa / Middle East), ITU Region 2
(North America and Latin America & Caribbean), and ITU Region 3
(Asia-Pacific, Japan, and South Korea).

Each profile defines:
  - FM broadcast band limits, channel raster, and de-emphasis (50 µs / 75 µs)
  - Medium-wave AM broadcast band limits and raster (9 kHz vs 10 kHz)
  - Regional amateur-radio band limits (80m, 40m, 2m, 1.25m, 70cm)
  - Regional licence-free / CB / weather allocations (PMR446, FRS/GMRS,
    MURS, NOAA WX, UHF CB AU/NZ, Japan LMR 422, Korea FRS 448, LW broadcast)
  - Default channel map keys for that region
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

from config.bands import BANDS, BandEntry
from config.locale_utils import detect_region

_BC = N_("Broadcast")
_HAM = N_("Amateur")
_CB = N_("PMR / CB")
_OT = N_("Weather / Other")


@dataclass(frozen=True)
class RegionProfile:
    """Radio plan characteristics for one ITU region / country profile."""
    code: str
    name: str                        # N_()-marked display name
    deemphasis_us: int               # 50 or 75
    am_step_hz: int                  # 9_000 or 10_000
    fm_start_hz: int                 # e.g. 87_500_000 or 76_000_000
    fm_end_hz: int                   # e.g. 108_000_000 or 95_000_000
    fm_step_hz: int                  # 100_000 or 200_000
    band_overrides: Dict[str, BandEntry]
    exclude_bands: Tuple[str, ...]
    channel_maps: Tuple[str, ...]


# Region selector choices (order shown in UI).
REGION_AUTO = "auto"

PROFILES: Dict[str, RegionProfile] = {
    "itu1_eu": RegionProfile(
        code="itu1_eu",
        name=N_("ITU Region 1 — Europe, Africa & Middle East"),
        deemphasis_us=50,
        am_step_hz=9_000,
        fm_start_hz=87_500_000,
        fm_end_hz=108_000_000,
        fm_step_hz=100_000,
        band_overrides={
            N_("LW Radio"): (148_500, 283_500, "AM", 10_000, 9_000, _BC),
            N_("AM Radio"): (531_000, 1_602_000, "AM", 10_000, 9_000, _BC),
            N_("80m Ham"):  (3_500_000, 3_800_000, "LSB", 2_700, 1_000, _HAM),
            N_("40m Ham"):  (7_000_000, 7_200_000, "LSB", 2_700, 1_000, _HAM),
            N_("FM Radio"): (87_500_000, 108_000_000, "WFM", 200_000, 100_000, _BC,
                             {"wfm_deemphasis": "50"}),
            N_("2m Ham"):   (144_000_000, 146_000_000, "NFM", 12_500, 12_500, _HAM),
            N_("70cm Ham"): (430_000_000, 440_000_000, "NFM", 12_500, 12_500, _HAM),
            N_("LPD433"):   (433_075_000, 434_775_000, "NFM", 12_500, 25_000, _CB,
                             {"nfm_deviation": 2_500}),
            N_("PMR446"):   (446_000_000, 446_200_000, "NFM", 12_500, 12_500, _CB,
                             {"nfm_deviation": 2_500}),
        },
        exclude_bands=(N_("NOAA WX"), N_("UHF CB")),
        channel_maps=("pmr446", "cb_cept_fm", "cb_cept_am", "marine_vhf"),
    ),
    "itu2_na": RegionProfile(
        code="itu2_na",
        name=N_("ITU Region 2 — North America (US / Canada)"),
        deemphasis_us=75,
        am_step_hz=10_000,
        fm_start_hz=88_100_000,
        fm_end_hz=107_900_000,
        fm_step_hz=200_000,
        band_overrides={
            N_("AM Radio"):  (530_000, 1_700_000, "AM", 10_000, 10_000, _BC),
            N_("80m Ham"):   (3_500_000, 4_000_000, "LSB", 2_700, 1_000, _HAM),
            N_("40m Ham"):   (7_000_000, 7_300_000, "LSB", 2_700, 1_000, _HAM),
            N_("FM Radio"):  (88_100_000, 107_900_000, "WFM", 200_000, 200_000, _BC,
                              {"wfm_deemphasis": "75"}),
            N_("2m Ham"):    (144_000_000, 148_000_000, "NFM", 12_500, 12_500, _HAM),
            N_("MURS"):      (151_820_000, 154_600_000, "NFM", 12_500, 12_500, _CB,
                              {"nfm_deviation": 2_500}),
            N_("NOAA WX"):   (162_400_000, 162_550_000, "NFM", 25_000, 25_000, _OT),
            N_("1.25m Ham"): (222_000_000, 225_000_000, "NFM", 12_500, 12_500, _HAM),
            N_("70cm Ham"):  (420_000_000, 450_000_000, "NFM", 12_500, 12_500, _HAM),
            N_("FRS / GMRS"): (462_550_000, 467_725_000, "NFM", 12_500, 12_500, _CB),
        },
        exclude_bands=(N_("PMR446"), N_("UHF CB"), N_("DECT"), N_("GSM Up"), N_("GSM Down")),
        channel_maps=("frs_gmrs", "murs", "noaa_wx", "cb_fcc_am", "marine_vhf"),
    ),
    "itu2_latam": RegionProfile(
        code="itu2_latam",
        name=N_("ITU Region 2 — Latin America & Caribbean"),
        deemphasis_us=75,
        am_step_hz=10_000,
        fm_start_hz=87_500_000,
        fm_end_hz=108_000_000,
        fm_step_hz=100_000,
        band_overrides={
            N_("AM Radio"):   (530_000, 1_710_000, "AM", 10_000, 10_000, _BC),
            N_("80m Ham"):    (3_500_000, 4_000_000, "LSB", 2_700, 1_000, _HAM),
            N_("40m Ham"):    (7_000_000, 7_300_000, "LSB", 2_700, 1_000, _HAM),
            N_("FM Radio"):   (87_500_000, 108_000_000, "WFM", 200_000, 100_000, _BC,
                               {"wfm_deemphasis": "75"}),
            N_("2m Ham"):     (144_000_000, 148_000_000, "NFM", 12_500, 12_500, _HAM),
            N_("70cm Ham"):   (430_000_000, 440_000_000, "NFM", 12_500, 12_500, _HAM),
            N_("FRS / GMRS"): (462_550_000, 467_725_000, "NFM", 12_500, 12_500, _CB),
        },
        exclude_bands=(N_("PMR446"), N_("NOAA WX"), N_("UHF CB"), N_("DECT")),
        channel_maps=("frs_gmrs", "cb_fcc_am", "cb_cept_fm", "marine_vhf"),
    ),
    "itu3_apac": RegionProfile(
        code="itu3_apac",
        name=N_("ITU Region 3 — Asia-Pacific (AU / NZ / Asia)"),
        deemphasis_us=50,
        am_step_hz=9_000,
        fm_start_hz=87_500_000,
        fm_end_hz=108_000_000,
        fm_step_hz=100_000,
        band_overrides={
            N_("AM Radio"):       (531_000, 1_701_000, "AM", 10_000, 9_000, _BC),
            N_("80m Ham"):        (3_500_000, 3_900_000, "LSB", 2_700, 1_000, _HAM),
            N_("40m Ham"):        (7_000_000, 7_300_000, "LSB", 2_700, 1_000, _HAM),
            N_("FM Radio"):       (87_500_000, 108_000_000, "WFM", 200_000, 100_000, _BC,
                                   {"wfm_deemphasis": "50"}),
            N_("2m Ham"):         (144_000_000, 148_000_000, "NFM", 12_500, 12_500, _HAM),
            N_("70cm Ham"):       (430_000_000, 440_000_000, "NFM", 12_500, 12_500, _HAM),
            N_("UHF CB (AU/NZ)"): (476_425_000, 477_412_500, "NFM", 12_500, 12_500, _CB,
                                   {"nfm_deviation": 2_500}),
        },
        exclude_bands=(N_("PMR446"), N_("NOAA WX"), N_("UHF CB")),
        channel_maps=("uhf_cb_au", "cb_cept_am", "marine_vhf"),
    ),
    "itu3_jp": RegionProfile(
        code="itu3_jp",
        name=N_("ITU Region 3 — Japan"),
        deemphasis_us=50,
        am_step_hz=9_000,
        fm_start_hz=76_000_000,
        fm_end_hz=95_000_000,
        fm_step_hz=100_000,
        band_overrides={
            N_("AM Radio"):      (531_000, 1_602_000, "AM", 10_000, 9_000, _BC),
            N_("80m Ham"):       (3_500_000, 3_805_000, "LSB", 2_700, 1_000, _HAM),
            N_("40m Ham"):       (7_000_000, 7_200_000, "LSB", 2_700, 1_000, _HAM),
            N_("FM Radio"):      (76_000_000, 95_000_000, "WFM", 200_000, 100_000, _BC,
                                  {"wfm_deemphasis": "50"}),
            N_("2m Ham"):        (144_000_000, 146_000_000, "NFM", 12_500, 12_500, _HAM),
            N_("Japan LMR 422"): (422_050_000, 422_300_000, "NFM", 12_500, 12_500, _CB,
                                  {"nfm_deviation": 2_500}),
            N_("70cm Ham"):      (430_000_000, 440_000_000, "NFM", 12_500, 12_500, _HAM),
        },
        exclude_bands=(N_("PMR446"), N_("NOAA WX"), N_("UHF CB"), N_("DECT")),
        channel_maps=("japan_lmr", "marine_vhf"),
    ),
    "itu3_kr": RegionProfile(
        code="itu3_kr",
        name=N_("ITU Region 3 — South Korea"),
        deemphasis_us=75,
        am_step_hz=9_000,
        fm_start_hz=87_500_000,
        fm_end_hz=108_000_000,
        fm_step_hz=100_000,
        band_overrides={
            N_("AM Radio"):       (531_000, 1_602_000, "AM", 10_000, 9_000, _BC),
            N_("80m Ham"):        (3_500_000, 3_800_000, "LSB", 2_700, 1_000, _HAM),
            N_("40m Ham"):        (7_000_000, 7_200_000, "LSB", 2_700, 1_000, _HAM),
            N_("FM Radio"):       (87_500_000, 108_000_000, "WFM", 200_000, 100_000, _BC,
                                   {"wfm_deemphasis": "75"}),
            N_("2m Ham"):         (144_000_000, 146_000_000, "NFM", 12_500, 12_500, _HAM),
            N_("70cm Ham"):       (430_000_000, 440_000_000, "NFM", 12_500, 12_500, _HAM),
            N_("Korea FRS 448"):  (448_750_000, 449_262_500, "NFM", 12_500, 12_500, _CB,
                                   {"nfm_deviation": 2_500}),
        },
        exclude_bands=(N_("PMR446"), N_("NOAA WX"), N_("UHF CB"), N_("DECT")),
        channel_maps=("korea_frs", "cb_cept_am", "marine_vhf"),
    ),
}

REGION_CHOICES: list[tuple[str, str]] = [
    (REGION_AUTO, N_("Auto-detect (from system locale)")),
    *((code, prof.name) for code, prof in PROFILES.items()),
]


def resolve_region(region: str | None = None) -> str:
    """Resolve ``None`` or ``"auto"`` to a concrete profile code."""
    if not region or region == REGION_AUTO or region not in PROFILES:
        detected = detect_region()
        return detected if detected in PROFILES else "itu1_eu"
    return region


def get_profile(region: str | None = None) -> RegionProfile:
    """Return the concrete :class:`RegionProfile` for *region*."""
    return PROFILES[resolve_region(region)]


def all_builtin_band_names() -> set[str]:
    """Return the set of every band name shipped across base + all regions."""
    names = set(BANDS.keys())
    for prof in PROFILES.values():
        names.update(prof.band_overrides.keys())
    return names


def bands_for_region(region: str | None = None) -> Dict[str, BandEntry]:
    """Build the ordered band table for *region* (merging base + regional overrides)."""
    prof = get_profile(region)
    excluded = set(prof.exclude_bands)
    merged: Dict[str, BandEntry] = {}

    # Preserve base band order, replacing overridden bands in place.
    for name, entry in BANDS.items():
        if name in excluded:
            continue
        merged[name] = prof.band_overrides.get(name, entry)

    # Add region-specific bands that weren't in the base table.
    for name, entry in prof.band_overrides.items():
        if name not in merged:
            merged[name] = entry

    # Keep bands sorted roughly by ascending starting frequency for clean browsing.
    return dict(sorted(merged.items(), key=lambda kv: kv[1][0]))

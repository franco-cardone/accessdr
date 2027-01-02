"""
config/channels.py — Channel memory model and JSON persistence.

A *channel* is a numbered memory slot (like a Baofeng/Yaesu memory):
frequency, mode, bandwidth, and an optional label.  Channels are grouped
into named *channel maps* ("Local Repeaters", "Air Band", …); a store
holds several maps and tracks which one is active (MR mode).
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from typing import List, Optional

from config.paths import app_data_dir

CHANNELS_FILE = os.path.join(app_data_dir(), "channels.json")

_CHANNEL_FIELDS = frozenset({
    "number", "label", "frequency", "mode", "bandwidth",
    "nfm_deviation", "nfm_ctcss_notch", "wfm_deemphasis",
    "wfm_stereo_mode", "wfm_hiblend_enabled", "wfm_rds_enabled",
    "squelch_sensitivity",
})


def _atomic_write_json(path: str, payload) -> None:
    """Write JSON atomically via temp file + os.replace()."""
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".accessdr_", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        raise


@dataclass
class Channel:
    number: int
    label: str
    frequency: int                  # Hz
    mode: str = "WFM"
    bandwidth: int = 200_000        # Hz
    # Optional per-channel mode overrides — None inherits the global setting.
    # Attribute names match config.mode_params / Settings.
    nfm_deviation: Optional[int] = None
    nfm_ctcss_notch: Optional[bool] = None
    wfm_deemphasis: Optional[str] = None
    wfm_stereo_mode: Optional[str] = None
    wfm_hiblend_enabled: Optional[bool] = None
    wfm_rds_enabled: Optional[bool] = None
    squelch_sensitivity: Optional[int] = None  # per-channel sensitivity (0–10); None = keep

    @classmethod
    def from_dict(cls, data: dict) -> "Channel":
        """Construct a Channel ignoring unknown JSON keys for forward compatibility."""
        filtered = {k: v for k, v in data.items() if k in _CHANNEL_FIELDS}
        return cls(**filtered)


@dataclass
class ChannelMap:
    name: str
    channels: List[Channel] = field(default_factory=list)

    def sorted_channels(self) -> List[Channel]:
        return sorted(self.channels, key=lambda c: c.number)

    def next_number(self) -> int:
        used = {c.number for c in self.channels}
        n = 1
        while n in used:
            n += 1
        return n


# ---------------------------------------------------------------------------
# Standard international channel tables
# ---------------------------------------------------------------------------

# PMR446 analogue FM (Europe / ITU Region 1): 16 channels, 12.5 kHz spacing.
_PMR446_BASE_HZ = 446_006_250
_PMR446_STEP_HZ = 12_500

# CB 40-channel frequencies (Hz), in channel order (CEPT & FCC share the 40
# frequencies; channels 23–25 are intentionally out of frequency sequence).
_CB_CEPT_HZ = [
    26_965_000, 26_975_000, 26_985_000, 27_005_000, 27_015_000,
    27_025_000, 27_035_000, 27_055_000, 27_065_000, 27_075_000,
    27_085_000, 27_105_000, 27_115_000, 27_125_000, 27_135_000,
    27_155_000, 27_165_000, 27_175_000, 27_185_000, 27_205_000,
    27_215_000, 27_225_000, 27_255_000, 27_235_000, 27_245_000,
    27_265_000, 27_275_000, 27_285_000, 27_295_000, 27_305_000,
    27_315_000, 27_325_000, 27_335_000, 27_345_000, 27_355_000,
    27_365_000, 27_375_000, 27_385_000, 27_395_000, 27_405_000,
]

# FRS / GMRS (ITU Region 2 — Americas): 22 standard channels (Hz).
_FRS_GMRS_HZ = [
    462_562_500, 462_587_500, 462_612_500, 462_637_500, 462_662_500,
    462_687_500, 462_712_500,
    467_562_500, 467_587_500, 467_612_500, 467_637_500, 467_662_500,
    467_687_500, 467_712_500,
    462_550_000, 462_575_000, 462_600_000, 462_625_000, 462_650_000,
    462_675_000, 462_700_000, 462_725_000,
]

# MURS (North America): 5 licence-free VHF channels.
_MURS_HZ = [
    151_820_000, 151_880_000, 151_940_000, 154_570_000, 154_600_000,
]

# NOAA / Environment Canada Weather Radio: 7 VHF channels.
_NOAA_WX_HZ = [
    162_400_000, 162_425_000, 162_450_000, 162_475_000,
    162_500_000, 162_525_000, 162_550_000,
]

# International Marine VHF key calling, distress, and intership channels.
_MARINE_VHF = [
    (6,  "Ch 06 Intership Safety", 156_300_000),
    (8,  "Ch 08 Commercial",       156_400_000),
    (9,  "Ch 09 Calling",          156_450_000),
    (12, "Ch 12 Port Ops",         156_600_000),
    (13, "Ch 13 Bridge-to-Bridge", 156_650_000),
    (14, "Ch 14 Port Ops",         156_700_000),
    (16, "Ch 16 Distress/Calling", 156_800_000),
    (67, "Ch 67 Safety",           156_375_000),
    (68, "Ch 68 Non-Commercial",   156_425_000),
    (69, "Ch 69 Non-Commercial",   156_475_000),
    (70, "Ch 70 DSC Digital",      156_525_000),
    (71, "Ch 71 Non-Commercial",   156_575_000),
    (72, "Ch 72 Intership",        156_625_000),
    (73, "Ch 73 Port Ops",         156_675_000),
    (77, "Ch 77 Intership",        156_875_000),
]

# Japan Tokutei Shōdenryoku (422 MHz licence-free simplex): 20 channels.
_JAPAN_LMR_HZ = (
    [422_050_000 + i * 12_500 for i in range(11)]     # Business ch 1-11
    + [422_200_000 + i * 12_500 for i in range(9)]    # Leisure ch 1-9
)

# South Korea 448 MHz licence-free FRS: 25 channels (12.5 kHz spacing).
_KOREA_FRS_HZ = [448_750_000 + i * 12_500 for i in range(25)]


def _pmr446_map() -> ChannelMap:
    return ChannelMap(
        N_("PMR446"),
        [
            Channel(
                n, f"PMR {n}", _PMR446_BASE_HZ + (n - 1) * _PMR446_STEP_HZ,
                "NFM", 12_500, nfm_deviation=2_500,
            )
            for n in range(1, 17)
        ],
    )


def _cb_cept_fm_map() -> ChannelMap:
    return ChannelMap(
        N_("CB (CEPT FM)"),
        [
            Channel(n, f"CB {n}", hz, "NFM", 12_500, nfm_deviation=2_000)
            for n, hz in enumerate(_CB_CEPT_HZ, start=1)
        ],
    )


def _cb_cept_am_map() -> ChannelMap:
    return ChannelMap(
        N_("CB (CEPT AM)"),
        [
            Channel(n, f"CB {n}", hz, "AM", 6_000)
            for n, hz in enumerate(_CB_CEPT_HZ, start=1)
        ],
    )


def _cb_fcc_am_map() -> ChannelMap:
    return ChannelMap(
        N_("CB (FCC AM)"),
        [
            Channel(n, f"CB {n}", hz, "AM", 6_000)
            for n, hz in enumerate(_CB_CEPT_HZ, start=1)
        ],
    )


def _frs_gmrs_map() -> ChannelMap:
    return ChannelMap(
        N_("FRS / GMRS"),
        [
            Channel(
                n, f"FRS {n}", hz, "NFM", 12_500,
                nfm_deviation=2_500 if 8 <= n <= 14 else 5_000,
            )
            for n, hz in enumerate(_FRS_GMRS_HZ, start=1)
        ],
    )


def _murs_map() -> ChannelMap:
    return ChannelMap(
        N_("MURS"),
        [
            Channel(n, f"MURS {n}", hz, "NFM", 12_500, nfm_deviation=2_500)
            for n, hz in enumerate(_MURS_HZ, start=1)
        ],
    )


def _noaa_wx_map() -> ChannelMap:
    return ChannelMap(
        N_("NOAA Weather"),
        [
            Channel(n, f"WX {n}", hz, "NFM", 25_000, nfm_deviation=5_000)
            for n, hz in enumerate(_NOAA_WX_HZ, start=1)
        ],
    )


def _uhf_cb_au_map() -> ChannelMap:
    # Australia / New Zealand 80-channel narrowband UHF CB (AS/NZS 4365):
    # Channels 1–40 sit on the legacy 25 kHz grid (476.425–477.400 MHz);
    # Channels 41–80 are interleaved +12.5 kHz above 1–40 (476.4375–477.4125 MHz).
    channels = [
        Channel(
            n, f"UHF {n}", 476_425_000 + (n - 1) * 25_000,
            "NFM", 12_500, nfm_deviation=2_500,
        )
        for n in range(1, 41)
    ] + [
        Channel(
            n, f"UHF {n}", 476_437_500 + (n - 41) * 25_000,
            "NFM", 12_500, nfm_deviation=2_500,
        )
        for n in range(41, 81)
    ]
    return ChannelMap(N_("UHF CB (AU/NZ)"), channels)


def _marine_vhf_map() -> ChannelMap:
    return ChannelMap(
        N_("Marine VHF"),
        [
            Channel(num, label, hz, "NFM", 25_000, nfm_deviation=5_000)
            for num, label, hz in _MARINE_VHF
        ],
    )


def _japan_lmr_map() -> ChannelMap:
    return ChannelMap(
        N_("Japan LMR 422"),
        [
            Channel(n, f"JP {n}", hz, "NFM", 12_500, nfm_deviation=2_500)
            for n, hz in enumerate(_JAPAN_LMR_HZ, start=1)
        ],
    )


def _korea_frs_map() -> ChannelMap:
    return ChannelMap(
        N_("Korea FRS 448"),
        [
            Channel(n, f"KR {n}", hz, "NFM", 12_500, nfm_deviation=2_500)
            for n, hz in enumerate(_KOREA_FRS_HZ, start=1)
        ],
    )


_MAP_BUILDERS = {
    "pmr446": _pmr446_map,
    "cb_cept_fm": _cb_cept_fm_map,
    "cb_cept_am": _cb_cept_am_map,
    "cb_fcc_am": _cb_fcc_am_map,
    "frs_gmrs": _frs_gmrs_map,
    "murs": _murs_map,
    "noaa_wx": _noaa_wx_map,
    "uhf_cb_au": _uhf_cb_au_map,
    "marine_vhf": _marine_vhf_map,
    "japan_lmr": _japan_lmr_map,
    "korea_frs": _korea_frs_map,
}


def maps_for_region(region: Optional[str] = None) -> List[ChannelMap]:
    """Return the default channel maps tailored to *region*."""
    from config.regions import get_profile
    prof = get_profile(region)
    result = [ChannelMap(N_("My Channels"), [])]
    for key in prof.channel_maps:
        builder = _MAP_BUILDERS.get(key)
        if builder is not None:
            result.append(builder())
    return result


def default_maps(region: Optional[str] = None) -> List[ChannelMap]:
    """Ship an empty scratch map plus standard regional channel maps.

    When *region* is ``None``, preserves the classic 4-map list
    (``My Channels``, ``PMR446``, ``CB (CEPT FM)``, ``CB (CEPT AM)``).
    """
    if region is not None:
        return maps_for_region(region)
    return [
        ChannelMap(N_("My Channels"), []),
        _pmr446_map(),
        _cb_cept_fm_map(),
        _cb_cept_am_map(),
    ]


@dataclass
class ChannelMapStore:
    maps: List[ChannelMap] = field(default_factory=list)
    active: int = 0                 # index into maps

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def load(self, path: str = CHANNELS_FILE, region: Optional[str] = None) -> None:
        """Load channel maps from JSON (seeds defaults when missing).

        Any newly-shipped default maps not already present (by name) are
        merged in, so app updates add maps without losing the user's own.
        """
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if not isinstance(data, dict):
                raise TypeError("channels JSON root must be an object")
            self.maps = [
                ChannelMap(
                    name=m["name"],
                    channels=[
                        Channel.from_dict(c)
                        for c in m.get("channels", [])
                        if isinstance(c, dict)
                    ],
                )
                for m in data.get("maps", [])
                if isinstance(m, dict) and "name" in m
            ]
            self.active = int(data.get("active", 0))
            if not self.maps:
                self.maps = default_maps(region=region)
            else:
                self._merge_new_defaults(region=region)
        except FileNotFoundError:
            self.maps = default_maps(region=region)
            self.active = 0
        except (json.JSONDecodeError, TypeError, KeyError, AttributeError, ValueError) as exc:
            print(f"[channels] Could not load {path}: {exc}")
            self.maps = default_maps(region=region)
            self.active = 0
        self._clamp_active()

    def _merge_new_defaults(self, region: Optional[str] = None) -> None:
        """Append default maps whose names aren't already present."""
        have = {m.name for m in self.maps}
        for d in default_maps(region=region):
            if d.name not in have:
                self.maps.append(d)

    def apply_region(self, region: str) -> None:
        """Merge the standard channel maps for *region* without deleting user maps."""
        have = {m.name for m in self.maps}
        for d in maps_for_region(region):
            if d.name not in have:
                self.maps.append(d)
        self._clamp_active()

    def save(self, path: str = CHANNELS_FILE) -> None:
        """Persist channel maps to JSON file atomically."""
        payload = {
            "active": self.active,
            "maps": [
                {"name": m.name, "channels": [asdict(c) for c in m.channels]}
                for m in self.maps
            ],
        }
        _atomic_write_json(path, payload)

    # ------------------------------------------------------------------
    # Lookup helpers
    # ------------------------------------------------------------------

    def _clamp_active(self) -> None:
        if not self.maps:
            self.active = 0
        else:
            self.active = max(0, min(self.active, len(self.maps) - 1))

    def active_map(self) -> Optional[ChannelMap]:
        if not self.maps:
            return None
        self._clamp_active()
        return self.maps[self.active]

    def set_active(self, index: int) -> None:
        self.active = index
        self._clamp_active()

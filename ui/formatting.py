"""ui/formatting.py — Shared formatting and parsing helpers for frequencies.

Frequency display convention
----------------------------
By default (``"auto"`` mode), frequencies follow the standard ITU convention:

- Below 1 kHz — stated in Hz (e.g. ``500 Hz``).
- 1 kHz to < 30 MHz (HF and below) — stated in kHz (e.g. ``530 kHz``, ``7200 kHz``).
- 30 MHz to < 1 GHz (VHF/UHF) — stated in MHz (e.g. ``98.100 MHz``, ``144.200 MHz``).
- 1 GHz and above (SHF) — stated in GHz (e.g. ``1.090 GHz``, ``1.57542 GHz``).

Users can also force a fixed display unit (``"hz"``, ``"khz"``, ``"mhz"``,
or ``"ghz"``) via :func:`set_display_unit`, which updates every ``fmt_freq``
call across VFO, status announcements, bands, channels, and scanner results.
"""

from __future__ import annotations

import builtins
import re
from decimal import Decimal, InvalidOperation
from typing import Optional

N_ = getattr(builtins, "N_", lambda s: s)

_KHZ_BOUNDARY = 1_000
_HF_VHF_BOUNDARY = 30_000_000      # 30 MHz — ITU HF/VHF boundary
_GHZ_BOUNDARY = 1_000_000_000      # 1 GHz

FREQ_UNITS: tuple[str, ...] = ("Hz", "kHz", "MHz", "GHz")

_CANONICAL_UNIT: dict[str, str] = {
    "hz": "Hz",
    "khz": "kHz",
    "mhz": "MHz",
    "ghz": "GHz",
}

_UNIT_SCALE: dict[str, tuple[int, int, int]] = {
    # unit_key: (multiplier_hz, min_decimals, max_decimals)
    "hz":  (1,             0, 0),
    "khz": (1_000,         0, 3),
    "mhz": (1_000_000,     3, 6),
    "ghz": (1_000_000_000, 3, 9),
}

DISPLAY_UNIT_CHOICES: list[tuple[str, str]] = [
    ("auto", N_("Auto")),
    ("hz",   "Hz"),
    ("khz",  "kHz"),
    ("mhz",  "MHz"),
    ("ghz",  "GHz"),
]

DISPLAY_UNIT_CODES: tuple[str, ...] = tuple(code for code, _lbl in DISPLAY_UNIT_CHOICES)

_display_unit: str = "auto"


def get_display_unit() -> str:
    """Return the active display unit mode (``'auto'``, ``'hz'``, ``'khz'``, ``'mhz'``, ``'ghz'``)."""
    return _display_unit


def set_display_unit(unit: str) -> str:
    """Set the active frequency display unit mode and return the normalized code."""
    global _display_unit
    code = (unit or "auto").strip().lower()
    if code not in DISPLAY_UNIT_CODES:
        code = "auto"
    _display_unit = code
    return _display_unit


def display_unit_label(code: str) -> str:
    """Return the (possibly N_-marked) label for a display unit code."""
    norm = (code or "auto").strip().lower()
    for c, lbl in DISPLAY_UNIT_CHOICES:
        if c == norm:
            return lbl
    return N_("Auto")


def canonical_unit(unit: str) -> str:
    """Normalize a unit string to ``'Hz'``, ``'kHz'``, ``'MHz'``, or ``'GHz'``."""
    key = (unit or "").strip().lower()
    if key in _CANONICAL_UNIT:
        return _CANONICAL_UNIT[key]
    raise ValueError(f"Unknown unit: {unit!r}")


def auto_freq_unit(hz: int) -> str:
    """Return the automatic display unit for *hz*, ignoring any forced display unit."""
    abs_hz = abs(int(round(hz)))
    if abs_hz < _KHZ_BOUNDARY:
        return "Hz"
    if abs_hz < _HF_VHF_BOUNDARY:
        return "kHz"
    if abs_hz < _GHZ_BOUNDARY:
        return "MHz"
    return "GHz"


def freq_unit(hz: int, display_unit: Optional[str] = None) -> str:
    """Return the display unit for *hz*: ``'Hz'``, ``'kHz'``, ``'MHz'``, or ``'GHz'``."""
    mode = (display_unit if display_unit is not None else _display_unit).strip().lower()
    if mode in _CANONICAL_UNIT:
        return _CANONICAL_UNIT[mode]
    return auto_freq_unit(hz)


def _format_scaled(hz: int, unit_key: str) -> str:
    """Format integer *hz* in *unit_key* using exact integer arithmetic."""
    n = int(round(hz))
    sign = "-" if n < 0 else ""
    abs_n = abs(n)
    scale, min_dec, max_dec = _UNIT_SCALE[unit_key]
    if scale == 1:
        return f"{sign}{abs_n}"
    whole, rem = divmod(abs_n, scale)
    frac = f"{rem:0{max_dec}d}".rstrip("0")
    if len(frac) < min_dec:
        frac = frac.ljust(min_dec, "0")
    if frac:
        return f"{sign}{whole}.{frac}"
    return f"{sign}{whole}"


def freq_number(hz: int, unit: Optional[str] = None) -> str:
    """Return the numeric part of the formatted frequency (no unit suffix).

    Matches the unit returned by :func:`freq_unit` for the same arguments.
    """
    chosen = freq_unit(hz, unit)
    return _format_scaled(hz, chosen.lower())


def fmt_freq(hz: int, unit: Optional[str] = None) -> str:
    """Format *hz* using the active (or explicitly requested) display unit."""
    chosen = freq_unit(hz, unit)
    return f"{_format_scaled(hz, chosen.lower())} {chosen}"


_FREQ_RE = re.compile(
    r"^\s*([0-9]+(?:[.,][0-9]*)?|[.,][0-9]+)\s*(ghz|mhz|khz|hz)?\s*$",
    re.IGNORECASE,
)


def detect_inline_unit(text: str) -> Optional[str]:
    """Return canonical unit if *text* includes an explicit unit suffix, else ``None``."""
    m = _FREQ_RE.match(text or "")
    if not m or not m.group(2):
        return None
    return _CANONICAL_UNIT[m.group(2).lower()]


def split_freq_text(text: str) -> tuple[str, Optional[str]]:
    """Split a frequency string into ``(number_str, canonical_unit_or_None)``."""
    m = _FREQ_RE.match(text or "")
    if not m:
        return ((text or "").strip(), None)
    unit = _CANONICAL_UNIT[m.group(2).lower()] if m.group(2) else None
    return (m.group(1), unit)


def parse_freq(text: str, default_unit: str = "mhz") -> int:
    """Parse a user-entered frequency string and return integer Hz.

    *text* may contain an explicit unit suffix (``GHz``, ``MHz``, ``kHz``, ``Hz``)
    and accepts either ``.`` or ``,`` as the decimal separator.
    When no suffix is present, *default_unit* is used.

    Raises :class:`ValueError` on unparseable input or unknown unit.
    """
    m = _FREQ_RE.match(text or "")
    if not m:
        raise ValueError(f"Cannot parse frequency: {text!r}")
    num_str = m.group(1).replace(",", ".")
    try:
        value = Decimal(num_str)
    except InvalidOperation as exc:
        raise ValueError(f"Cannot parse frequency: {text!r}") from exc
    unit = (m.group(2) or default_unit).strip().lower()
    if unit not in _UNIT_SCALE:
        raise ValueError(f"Unknown unit: {unit!r}")
    scale = _UNIT_SCALE[unit][0]
    return int(round(value * scale))

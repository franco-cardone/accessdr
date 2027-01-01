"""config/locale_utils.py — Cross-platform locale and radio-region detection."""

from __future__ import annotations

import locale
import os
import sys


def _normalize_locale(raw: str | None) -> str:
    """Normalise a locale tag like ``'es-AR.UTF-8'`` → ``'es_AR'``."""
    if not raw:
        return ""
    loc = raw.strip().split(".")[0].split("@")[0].replace("-", "_")
    if loc.upper() in ("C", "POSIX"):
        return ""
    return loc


def detect_system_locale() -> str:
    """Detect the OS user interface locale without deprecated APIs.

    Checks (in order):
    1. Explicit POSIX/gettext environment overrides (``LANGUAGE``, ``LC_ALL``,
       ``LC_MESSAGES``, ``LANG``).
    2. Windows UI language via ``GetUserDefaultUILanguage`` (crucial on Windows
       where POSIX ``LANG`` env vars are normally unset).
    3. ``locale.getlocale()``.
    """
    for env_var in ("LANGUAGE", "LC_ALL", "LC_MESSAGES", "LANG"):
        val = os.environ.get(env_var, "")
        if val:
            first = val.split(":")[0]
            norm = _normalize_locale(first)
            if norm:
                return norm

    if sys.platform == "win32":
        try:
            import ctypes
            lang_id = ctypes.windll.kernel32.GetUserDefaultUILanguage()  # type: ignore[attr-defined]
            win_loc = locale.windows_locale.get(lang_id, "")
            norm = _normalize_locale(win_loc)
            if norm:
                return norm
        except Exception:  # noqa: BLE001
            pass

    try:
        loc_tuple = locale.getlocale()
        if loc_tuple and loc_tuple[0]:
            norm = _normalize_locale(loc_tuple[0])
            if norm:
                return norm
    except Exception:  # noqa: BLE001
        pass

    return ""


# Country/locale prefixes mapped to ITU radio regions.
_NA_PREFIXES = ("en_us", "en_ca", "fr_ca", "es_us")

_LATAM_PREFIXES = (
    "es_ar", "es_bo", "es_cl", "es_co", "es_cr", "es_cu", "es_do", "es_ec",
    "es_gt", "es_hn", "es_mx", "es_ni", "es_pa", "es_pe", "es_pr", "es_py",
    "es_sv", "es_uy", "es_ve", "es_419", "pt_br",
)

_APAC_PREFIXES = (
    "en_au", "en_nz", "en_in", "en_sg", "en_ph", "en_my", "en_hk",
    "zh_", "hi_", "id_", "ms_", "th_", "vi_", "tl_", "fil_", "bn_", "ta_",
)


def detect_region(locale_str: str | None = None) -> str:
    """Map a system locale (or auto-detected OS locale) to a radio region code.

    Returns one of:
    ``"itu1_eu"``, ``"itu2_na"``, ``"itu2_latam"``,
    ``"itu3_apac"``, ``"itu3_jp"``, ``"itu3_kr"``.
    """
    loc = _normalize_locale(locale_str if locale_str is not None else detect_system_locale()).lower()
    if not loc:
        return "itu1_eu"

    if loc == "ja" or loc.startswith("ja_"):
        return "itu3_jp"
    if loc == "ko" or loc.startswith("ko_"):
        return "itu3_kr"
    if any(loc.startswith(p) for p in _NA_PREFIXES):
        return "itu2_na"
    if any(loc.startswith(p) for p in _LATAM_PREFIXES):
        return "itu2_latam"
    if any(loc.startswith(p) for p in _APAC_PREFIXES):
        return "itu3_apac"
    return "itu1_eu"


def detect_deemphasis_tau(
    region: str | None = None,
    locale_str: str | None = None,
) -> float:
    """Return the correct FM broadcast de-emphasis time constant (seconds).

    50 µs — ITU Region 1 (Europe, Africa, Middle East), Australia/NZ, Japan, most of Asia.
    75 µs — ITU Region 2 (Americas), South Korea.
    """
    resolved = region if (region and region != "auto") else detect_region(locale_str)
    if resolved in ("itu2_na", "itu2_latam", "itu3_kr"):
        return 75e-6
    return 50e-6

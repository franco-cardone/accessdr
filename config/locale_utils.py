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


def detect_system_locales() -> list[str]:
    """Return ordered OS UI language preferences (preserving ``LANGUAGE`` lists)."""
    result: list[str] = []

    def _add(raw: str | None) -> None:
        norm = _normalize_locale(raw)
        if norm and norm not in result:
            result.append(norm)

    lang_list = os.environ.get("LANGUAGE", "")
    if lang_list:
        for entry in lang_list.split(":"):
            _add(entry)

    for env_var in ("LC_ALL", "LC_MESSAGES", "LANG"):
        val = os.environ.get(env_var, "")
        if val:
            _add(val.split(":")[0])

    if sys.platform == "win32":
        try:
            import ctypes
            lang_id = ctypes.windll.kernel32.GetUserDefaultUILanguage()  # type: ignore[attr-defined]
            _add(locale.windows_locale.get(lang_id, ""))
        except Exception:  # noqa: BLE001
            pass

    try:
        loc_tuple = locale.getlocale()
        if loc_tuple and loc_tuple[0]:
            _add(loc_tuple[0])
    except Exception:  # noqa: BLE001
        pass

    return result


def detect_system_locale() -> str:
    """Detect the primary OS user interface locale without deprecated APIs."""
    locales = detect_system_locales()
    return locales[0] if locales else ""


def _detect_region_locale() -> str:
    """Detect a territory-bearing system locale for radio-region selection.

    Unlike UI language detection, ignores ``LANGUAGE`` (which is a UI
    translation preference list, often bare language codes like ``es:en``)
    and inspects ``LC_ALL`` / ``LANG``, Windows user locale, and ``locale.getlocale()``.
    """
    for env_var in ("LC_ALL", "LANG"):
        val = os.environ.get(env_var, "")
        if val:
            norm = _normalize_locale(val.split(":")[0])
            if norm:
                return norm

    if sys.platform == "win32":
        try:
            import ctypes
            lang_id = ctypes.windll.kernel32.GetUserDefaultLCID()  # type: ignore[attr-defined]
            norm = _normalize_locale(locale.windows_locale.get(lang_id & 0xFFFF, ""))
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
    loc = _normalize_locale(locale_str if locale_str is not None else _detect_region_locale()).lower()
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

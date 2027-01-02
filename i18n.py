"""
i18n.py — Internationalisation bootstrap.

Call ``install(app)`` once inside ``App.OnInit`` (after the wx.App exists)
to activate gettext translations.

Before this module runs, main.py installs no-op ``_()`` / ``N_()`` /
``ngettext()`` builtins so module-level strings can be marked for
translation at import time.
"""

from __future__ import annotations

import builtins
import gettext
import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import wx

from config.locale_utils import detect_system_locales
from config.paths import bundle_dir
from config.settings import Settings

# Supported UI languages: (code, native display label).
# Empty code means auto-detect from the operating system locale.
AVAILABLE_LANGUAGES: list[tuple[str, str]] = [
    ("", N_("System default")),
    ("en", "English"),
    ("es", "Español"),
    ("fr", "Français"),
    ("pt_PT", "Português (Portugal)"),
]


def _expand_locale(raw: str) -> list[str]:
    norm = raw.replace("-", "_").split(".")[0].split("@")[0]
    base = norm.split("_")[0].lower()
    if not norm or base == "en":
        return []
    out: list[str] = [norm]
    if base and base not in out:
        out.append(base)
    if base == "pt" and "pt_PT" not in out:
        out.append("pt_PT")
    return out


def resolve_language_candidates(lang: str | None = None) -> list[str]:
    """Return an ordered list of gettext locale codes to try.

    For example ``"es_AR"`` → ``["es_AR", "es"]`` and ``"pt_BR"`` →
    ``["pt_BR", "pt", "pt_PT"]``.  When *lang* is empty, preserves the full
    system preference list (e.g. ``LANGUAGE=de:es:en``).  Stops at English so
    a lower-priority non-English language does not override an explicit ``en``
    preference.
    """
    explicit = (lang or "").strip()
    sources = [explicit] if explicit else detect_system_locales()
    candidates: list[str] = []
    for raw in sources:
        norm = raw.replace("-", "_").split(".")[0].split("@")[0]
        if norm.split("_")[0].lower() == "en":
            break
        for code in _expand_locale(raw):
            if code not in candidates:
                candidates.append(code)
    return candidates


def load_translation(
    lang: str | None = None,
    locale_dir: str | None = None,
) -> gettext.NullTranslations:
    """Load and return a gettext translation object for *lang*."""
    if locale_dir is None:
        locale_dir = os.path.join(bundle_dir(), "locale")

    candidates = resolve_language_candidates(lang)
    if not candidates:
        return gettext.NullTranslations()

    try:
        return gettext.translation(
            "accessdr",
            localedir=locale_dir,
            languages=candidates,
        )
    except FileNotFoundError:
        return gettext.NullTranslations()


def _init_wx_locale(app: "wx.App", candidates: list[str]) -> None:
    """Best-effort wx.Locale setup so stock buttons (OK/Cancel/Close) localize."""
    try:
        import wx  # local import keeps i18n usable in headless tests
    except ImportError:
        return

    if not candidates:
        return

    for code in candidates:
        info = wx.Locale.FindLanguageInfo(code)
        if info is not None:
            try:
                loc = wx.Locale()
                if loc.Init(info.Language):
                    app._wx_locale = loc  # keep alive for the app lifetime
                    return
            except Exception:
                continue


def install(app: "wx.App") -> None:
    """Activate translations for the configured language.

    * Looks for ``.mo`` files under ``<bundle_dir>/locale/<lang>/LC_MESSAGES/accessdr.mo``
    * Properly detects the OS UI language on Windows, macOS, and Linux when
      ``settings.language`` is empty.
    * Falls back to the source strings (English) when no catalogue is found.
    """
    settings = Settings.load()
    lang = settings.language or None
    candidates = resolve_language_candidates(lang)
    translation = load_translation(lang)

    # Install _() and ngettext() as builtins
    translation.install()
    builtins.__dict__["ngettext"] = translation.ngettext
    # N_() is always a no-op marker for xgettext; keep it as-is
    builtins.__dict__["N_"] = lambda s: s

    _init_wx_locale(app, candidates)

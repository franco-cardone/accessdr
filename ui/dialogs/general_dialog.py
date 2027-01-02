"""
ui/dialogs/general_dialog.py — Accessible Language & Region settings dialog.

Lets the user pick:
  - Interface language (System default, English, Español, Français, Português)
  - International ITU radio region (Auto-detect, ITU 1 Europe/Africa/ME,
    ITU 2 North America, ITU 2 Latin America & Caribbean, ITU 3 Asia-Pacific,
    ITU 3 Japan, ITU 3 South Korea)
  - Whether to update built-in bands and channel maps for the selected region
    (preserving any user-created custom bands and channel maps).
"""

from __future__ import annotations

import wx
from accessibility import speech
from config.regions import REGION_CHOICES, get_profile
from config.settings import Settings
from i18n import AVAILABLE_LANGUAGES
from ui.formatting import DISPLAY_UNIT_CHOICES, DISPLAY_UNIT_CODES, fmt_freq


class GeneralDialog(wx.Dialog):
    """Modal Language & Region settings dialog."""

    def __init__(self, parent: wx.Window, settings: Settings) -> None:
        super().__init__(
            parent,
            title=_("Language & Region"),
            style=wx.DEFAULT_DIALOG_STYLE | wx.RESIZE_BORDER,
        )
        self.SetName(_("Language & Region"))
        self._settings = settings
        self.language_changed: bool = False
        self.region_changed: bool = False
        self.apply_regional_plan: bool = False
        self.freq_unit_changed: bool = False
        self._build_ui()
        self.Fit()
        self.SetMinSize(self.GetSize())
        self.Centre()

    def _build_ui(self) -> None:
        panel = wx.Panel(self)
        sizer = wx.BoxSizer(wx.VERTICAL)
        grid = wx.FlexGridSizer(cols=2, vgap=8, hgap=8)
        grid.AddGrowableCol(1, 1)

        # --- Language ---
        lang_labels = [
            _(lbl) if code == "" else lbl for code, lbl in AVAILABLE_LANGUAGES
        ]
        self._lang_codes = [code for code, _lbl in AVAILABLE_LANGUAGES]
        grid.Add(
            wx.StaticText(panel, label=_("Language:")),
            0, wx.ALIGN_CENTER_VERTICAL,
        )
        self._lang_choice = wx.Choice(
            panel, choices=lang_labels, name=_("Interface language"),
        )
        cur_lang = self._settings.language or ""
        self._lang_choice.SetSelection(
            self._lang_codes.index(cur_lang) if cur_lang in self._lang_codes else 0
        )
        grid.Add(self._lang_choice, 1, wx.EXPAND)

        # --- Radio region ---
        region_labels = [_(lbl) for _code, lbl in REGION_CHOICES]
        self._region_codes = [code for code, _lbl in REGION_CHOICES]
        grid.Add(
            wx.StaticText(panel, label=_("Radio Region:")),
            0, wx.ALIGN_CENTER_VERTICAL,
        )
        self._region_choice = wx.Choice(
            panel, choices=region_labels, name=_("Radio region"),
        )
        cur_region = getattr(self._settings, "region", "auto") or "auto"
        self._region_choice.SetSelection(
            self._region_codes.index(cur_region)
            if cur_region in self._region_codes
            else 0
        )
        self._region_choice.Bind(wx.EVT_CHOICE, self._on_region_change)
        grid.Add(self._region_choice, 1, wx.EXPAND)

        # --- Frequency display unit ---
        unit_labels = [_(lbl) for _code, lbl in DISPLAY_UNIT_CHOICES]
        grid.Add(
            wx.StaticText(panel, label=_("Frequency display unit:")),
            0, wx.ALIGN_CENTER_VERTICAL,
        )
        self._unit_choice = wx.Choice(
            panel, choices=unit_labels, name=_("Frequency display unit"),
        )
        cur_unit = (getattr(self._settings, "freq_unit", "auto") or "auto").lower()
        self._unit_choice.SetSelection(
            DISPLAY_UNIT_CODES.index(cur_unit)
            if cur_unit in DISPLAY_UNIT_CODES
            else 0
        )
        self._unit_choice.Bind(wx.EVT_CHOICE, lambda _e: self._update_region_info())
        grid.Add(self._unit_choice, 1, wx.EXPAND)

        sizer.Add(grid, 0, wx.EXPAND | wx.ALL, 12)

        # Live summary of the selected region's radio parameters
        self._region_info = wx.StaticText(
            panel, label="", name=_("Region details"),
        )
        sizer.Add(self._region_info, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 12)

        self._apply_plan_cb = wx.CheckBox(
            panel,
            label=_("Update built-in bands and channel maps for this region"),
            name=_("Update built-in bands and channel maps for this region"),
        )
        self._apply_plan_cb.SetValue(False)
        sizer.Add(self._apply_plan_cb, 0, wx.LEFT | wx.RIGHT | wx.BOTTOM, 12)

        note = wx.StaticText(
            panel,
            label=_("Language changes take effect the next time AccessDR starts."),
        )
        note.Wrap(420)
        sizer.Add(note, 0, wx.LEFT | wx.RIGHT | wx.BOTTOM, 12)

        panel.SetSizer(sizer)
        self._update_region_info()

        dlg_sizer = wx.BoxSizer(wx.VERTICAL)
        dlg_sizer.Add(panel, 1, wx.EXPAND)

        btn_sizer = wx.StdDialogButtonSizer()
        ok_btn = wx.Button(self, wx.ID_OK)
        ok_btn.SetDefault()
        btn_sizer.AddButton(ok_btn)
        btn_sizer.AddButton(wx.Button(self, wx.ID_CANCEL))
        btn_sizer.Realize()
        dlg_sizer.Add(btn_sizer, 0, wx.EXPAND | wx.ALL, 8)

        self.SetSizer(dlg_sizer)
        self.Bind(wx.EVT_BUTTON, self._on_ok, id=wx.ID_OK)

    def _selected_region_code(self) -> str:
        idx = self._region_choice.GetSelection()
        if 0 <= idx < len(self._region_codes):
            return self._region_codes[idx]
        return "auto"

    def _selected_unit_code(self) -> str:
        idx = self._unit_choice.GetSelection()
        if 0 <= idx < len(DISPLAY_UNIT_CODES):
            return DISPLAY_UNIT_CODES[idx]
        return "auto"

    def _update_region_info(self) -> None:
        code = self._selected_region_code()
        unit = self._selected_unit_code()
        prof = get_profile(code)
        text = _(
            "FM: {fm_lo}–{fm_hi} ({deemph} µs), AM step: {am_step} kHz"
        ).format(
            fm_lo=fmt_freq(prof.fm_start_hz, unit=unit),
            fm_hi=fmt_freq(prof.fm_end_hz, unit=unit),
            deemph=prof.deemphasis_us,
            am_step=prof.am_step_hz // 1000,
        )
        self._region_info.SetLabel(text)
        self.Layout()

    def _on_region_change(self, _event: wx.CommandEvent) -> None:
        self._update_region_info()
        # Suggest updating bands when switching to a different region
        new_code = self._selected_region_code()
        if new_code != (getattr(self._settings, "region", "auto") or "auto"):
            self._apply_plan_cb.SetValue(True)
        speech.output(self._region_info.GetLabel())

    def _on_ok(self, _event: wx.CommandEvent) -> None:
        lang_idx = self._lang_choice.GetSelection()
        new_lang = self._lang_codes[lang_idx] if 0 <= lang_idx < len(self._lang_codes) else ""
        new_region = self._selected_region_code()
        new_unit = self._selected_unit_code()

        self.language_changed = new_lang != (self._settings.language or "")
        self.region_changed = new_region != (getattr(self._settings, "region", "auto") or "auto")
        self.apply_regional_plan = self._apply_plan_cb.GetValue()
        self.freq_unit_changed = new_unit != (getattr(self._settings, "freq_unit", "auto") or "auto")

        self._settings.language = new_lang
        self._settings.region = new_region
        self._settings.freq_unit = new_unit
        self._settings.save()
        self.EndModal(wx.ID_OK)

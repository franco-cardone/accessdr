"""ui/frequency_input.py — Accessible frequency input widget and entry dialog.

Provides two building blocks so every manual frequency entry across AccessDR
behaves identically:

- :class:`FrequencyInput` — a composite ``wx.Panel`` pairing a numeric
  ``wx.TextCtrl`` with an explicit unit ``wx.Choice`` (``Hz``, ``kHz``,
  ``MHz``, ``GHz``).  If the user also types an inline unit suffix such as
  ``710 khz`` or ``1.09 ghz``, the suffix is respected and automatically
  synchronises the unit dropdown.
- :class:`FrequencyDialog` — a modal dialog for ``Ctrl+Q`` (tune LO) and
  ``Ctrl+O`` (set listening frequency) with explicit ``&Frequency`` and
  ``&Unit`` controls so screen-reader users never have to guess which unit
  a bare number will be interpreted in.
"""

from __future__ import annotations

from typing import Callable, Optional

import wx
from accessibility import speech
from ui.formatting import (
    FREQ_UNITS,
    canonical_unit,
    detect_inline_unit,
    freq_number,
    freq_unit,
    parse_freq,
    split_freq_text,
)


class FrequencyInput(wx.Panel):
    """Numeric frequency text box paired with an explicit Hz/kHz/MHz/GHz choice."""

    def __init__(
        self,
        parent: wx.Window,
        *,
        name: str = "",
        unit_name: str = "",
        default_unit: str = "MHz",
        allow_blank: bool = False,
        on_change: Optional[Callable[[], None]] = None,
    ) -> None:
        super().__init__(parent)
        self._allow_blank = allow_blank
        self._on_change_cb = on_change
        self._updating = False

        sizer = wx.BoxSizer(wx.HORIZONTAL)
        self.value_ctrl = wx.TextCtrl(self, name=name or _("Frequency"))
        resolved_unit_name = (
            unit_name
            or (_("{label} unit").format(label=name) if name else _("Frequency unit"))
        )
        self.unit_choice = wx.Choice(
            self,
            choices=list(FREQ_UNITS),
            name=resolved_unit_name,
        )
        self.set_unit(default_unit)

        sizer.Add(self.value_ctrl, 1, wx.EXPAND | wx.RIGHT, 4)
        sizer.Add(self.unit_choice, 0, wx.ALIGN_CENTER_VERTICAL)
        self.SetSizer(sizer)

        self.value_ctrl.Bind(wx.EVT_TEXT, self._on_text_change)
        self.unit_choice.Bind(wx.EVT_CHOICE, self._on_unit_change)

    # ------------------------------------------------------------------
    # Unit helpers
    # ------------------------------------------------------------------

    def get_unit(self) -> str:
        idx = self.unit_choice.GetSelection()
        if 0 <= idx < len(FREQ_UNITS):
            return FREQ_UNITS[idx]
        return "MHz"

    def set_unit(self, unit: str) -> None:
        canon = canonical_unit(unit)
        self.unit_choice.SetSelection(FREQ_UNITS.index(canon))

    # ------------------------------------------------------------------
    # Hz get / set
    # ------------------------------------------------------------------

    def set_hz(self, hz: Optional[int], unit: Optional[str] = None) -> None:
        """Populate the widget from an integer frequency in Hz."""
        self._updating = True
        try:
            if hz is None or (self._allow_blank and hz == 0):
                self.value_ctrl.ChangeValue("")
                if unit is not None:
                    self.set_unit(unit)
                return
            chosen = canonical_unit(unit) if unit else freq_unit(hz)
            self.set_unit(chosen)
            self.value_ctrl.ChangeValue(freq_number(hz, chosen))
        finally:
            self._updating = False

    def get_hz(self) -> int:
        """Parse and return the entered frequency in Hz (strictly positive)."""
        raw = self.value_ctrl.GetValue().strip()
        if not raw:
            raise ValueError("Empty frequency")
        hz = parse_freq(raw, default_unit=self.get_unit())
        if hz <= 0:
            raise ValueError("Frequency must be positive")
        return hz

    def get_optional_hz(self) -> Optional[int]:
        """Return Hz, or ``None`` if the input is blank."""
        if not self.value_ctrl.GetValue().strip():
            return None
        return self.get_hz()

    # ------------------------------------------------------------------
    # wx.TextCtrl-compatible helpers (for panel code and tests)
    # ------------------------------------------------------------------

    def SetValue(self, text: str) -> None:  # noqa: N802
        """Set from a string like ``'145.5'`` or ``'530 kHz'`` (or ``''``)."""
        self._updating = True
        try:
            cleaned = (text or "").strip()
            if not cleaned:
                self.value_ctrl.ChangeValue("")
                return
            num_str, inline_unit = split_freq_text(cleaned)
            if inline_unit is not None:
                self.set_unit(inline_unit)
                self.value_ctrl.ChangeValue(num_str)
            else:
                self.value_ctrl.ChangeValue(cleaned)
        finally:
            self._updating = False

    def GetValue(self) -> str:  # noqa: N802
        """Return the combined value+unit string (or ``''`` when blank)."""
        raw = self.value_ctrl.GetValue().strip()
        if not raw:
            return ""
        if detect_inline_unit(raw) is not None:
            return raw
        return f"{raw} {self.get_unit()}"

    def Enable(self, enable: bool = True) -> bool:  # noqa: N802
        self.value_ctrl.Enable(enable)
        self.unit_choice.Enable(enable)
        return super().Enable(enable)

    def SetFocus(self) -> None:  # noqa: N802
        self.value_ctrl.SetFocus()

    # ------------------------------------------------------------------
    # Internal events
    # ------------------------------------------------------------------

    def _on_text_change(self, event: wx.CommandEvent) -> None:
        if not self._updating:
            inline = detect_inline_unit(self.value_ctrl.GetValue())
            if inline is not None and inline != self.get_unit():
                self.set_unit(inline)
            if self._on_change_cb is not None:
                self._on_change_cb()
        event.Skip()

    def _on_unit_change(self, event: wx.CommandEvent) -> None:
        if not self._updating and self._on_change_cb is not None:
            self._on_change_cb()
        event.Skip()


class FrequencyDialog(wx.Dialog):
    """Accessible modal dialog to enter a frequency with an explicit unit selector."""

    def __init__(
        self,
        parent: wx.Window,
        title: str,
        prompt: str,
        initial_hz: int,
        default_unit: Optional[str] = None,
    ) -> None:
        super().__init__(
            parent,
            title=title,
            style=wx.DEFAULT_DIALOG_STYLE,
        )
        self.SetName(title)
        self.frequency_hz: Optional[int] = None

        chosen_unit = canonical_unit(default_unit) if default_unit else freq_unit(initial_hz)

        panel = wx.Panel(self)
        sizer = wx.BoxSizer(wx.VERTICAL)
        grid = wx.FlexGridSizer(cols=2, vgap=8, hgap=8)
        grid.AddGrowableCol(1, 1)

        grid.Add(wx.StaticText(panel, label=prompt), 0, wx.ALIGN_CENTER_VERTICAL)
        self._value_ctrl = wx.TextCtrl(
            panel,
            value=freq_number(initial_hz, chosen_unit),
            style=wx.TE_PROCESS_ENTER,
            size=(200, -1),
            name=_("Frequency value"),
        )
        grid.Add(self._value_ctrl, 1, wx.EXPAND)

        grid.Add(wx.StaticText(panel, label=_("&Unit:")), 0, wx.ALIGN_CENTER_VERTICAL)
        self._unit_choice = wx.Choice(
            panel,
            choices=list(FREQ_UNITS),
            name=_("Frequency unit"),
        )
        self._unit_choice.SetSelection(FREQ_UNITS.index(chosen_unit))
        grid.Add(self._unit_choice, 1, wx.EXPAND)

        sizer.Add(grid, 0, wx.EXPAND | wx.ALL, 12)
        panel.SetSizer(sizer)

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
        self.Fit()
        self.SetMinSize(self.GetSize())
        self.Centre()

        self._value_ctrl.Bind(wx.EVT_TEXT, self._on_text_change)
        self._value_ctrl.Bind(wx.EVT_TEXT_ENTER, self._on_ok)
        self.Bind(wx.EVT_BUTTON, self._on_ok, id=wx.ID_OK)

        self._value_ctrl.SetFocus()
        self._value_ctrl.SelectAll()

    def _current_unit(self) -> str:
        idx = self._unit_choice.GetSelection()
        if 0 <= idx < len(FREQ_UNITS):
            return FREQ_UNITS[idx]
        return "MHz"

    def _on_text_change(self, event: wx.CommandEvent) -> None:
        inline = detect_inline_unit(self._value_ctrl.GetValue())
        if inline is not None and inline != self._current_unit():
            self._unit_choice.SetSelection(FREQ_UNITS.index(inline))
        event.Skip()

    def _on_ok(self, _event: wx.CommandEvent) -> None:
        raw = self._value_ctrl.GetValue().strip()
        try:
            hz = parse_freq(raw, default_unit=self._current_unit())
            if hz <= 0:
                raise ValueError("Frequency must be positive")
        except ValueError:
            speech.output(_("Invalid frequency."))
            self._value_ctrl.SetFocus()
            self._value_ctrl.SelectAll()
            return
        self.frequency_hz = hz
        self.EndModal(wx.ID_OK)

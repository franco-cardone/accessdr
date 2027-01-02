"""ui/dialogs/repeater_cat_dialog.py — Accessible Repeater, Split, and Hamlib CAT settings dialog."""

from __future__ import annotations

import wx
from accessibility import speech
from config.settings import Settings
from core.vfo_state import REPEATER_SHIFT_CHOICES, REPEATER_SHIFTS
from ui.frequency_input import FrequencyInput


class RepeaterCatDialog(wx.Dialog):
    """Modal dialog for Repeater Offset, Split mode, and Hamlib rigctld CAT server."""

    def __init__(self, parent: wx.Window, settings: Settings) -> None:
        super().__init__(
            parent,
            title=_("Repeater & CAT Control"),
            style=wx.DEFAULT_DIALOG_STYLE | wx.RESIZE_BORDER,
        )
        self.SetName(_("Repeater & CAT Control"))
        self._settings = settings
        self.cat_changed: bool = False
        self._build_ui()
        self.Fit()
        self.SetMinSize(self.GetSize())
        self.Centre()

    def _build_ui(self) -> None:
        panel = wx.Panel(self)
        sizer = wx.BoxSizer(wx.VERTICAL)

        # --- Repeater & Split ---
        rep_box = wx.StaticBox(panel, label=_("Repeater & Split"))
        rep_sizer = wx.StaticBoxSizer(rep_box, wx.VERTICAL)
        rep_grid = wx.FlexGridSizer(cols=2, vgap=8, hgap=8)
        rep_grid.AddGrowableCol(1, 1)

        rep_grid.Add(wx.StaticText(panel, label=_("Repeater shift:")), 0, wx.ALIGN_CENTER_VERTICAL)
        self._shift_choice = wx.Choice(
            panel,
            choices=[_(lbl) for _code, lbl in REPEATER_SHIFT_CHOICES],
            name=_("Repeater shift"),
        )
        cur_shift = getattr(self._settings, "repeater_shift", "simplex")
        self._shift_choice.SetSelection(
            REPEATER_SHIFTS.index(cur_shift) if cur_shift in REPEATER_SHIFTS else 0
        )
        rep_grid.Add(self._shift_choice, 1, wx.EXPAND)

        rep_grid.Add(wx.StaticText(panel, label=_("Repeater offset:")), 0, wx.ALIGN_CENTER_VERTICAL)
        self._offset_ctrl = FrequencyInput(
            panel,
            name=_("Repeater offset"),
            unit_name=_("Repeater offset unit"),
            default_unit="kHz",
        )
        self._offset_ctrl.set_hz(int(getattr(self._settings, "repeater_offset_hz", 600_000)))
        rep_grid.Add(self._offset_ctrl, 1, wx.EXPAND)

        rep_grid.Add(wx.StaticText(panel, label=""), 0)
        self._split_cb = wx.CheckBox(
            panel,
            label=_("Split operation (RX active VFO, TX inactive VFO)"),
            name=_("Split operation"),
        )
        self._split_cb.SetValue(bool(getattr(self._settings, "vfo_split", False)))
        rep_grid.Add(self._split_cb, 1, wx.EXPAND)

        rep_sizer.Add(rep_grid, 0, wx.EXPAND | wx.ALL, 8)
        sizer.Add(rep_sizer, 0, wx.EXPAND | wx.ALL, 8)

        # --- Hamlib rigctld CAT server ---
        cat_box = wx.StaticBox(panel, label=_("CAT Control (Hamlib rigctld)"))
        cat_sizer = wx.StaticBoxSizer(cat_box, wx.VERTICAL)
        cat_grid = wx.FlexGridSizer(cols=2, vgap=8, hgap=8)
        cat_grid.AddGrowableCol(1, 1)

        cat_grid.Add(wx.StaticText(panel, label=""), 0)
        self._cat_cb = wx.CheckBox(
            panel,
            label=_("Enable Hamlib rigctld TCP server"),
            name=_("Enable Hamlib rigctld TCP server"),
        )
        self._cat_cb.SetValue(bool(getattr(self._settings, "rigctld_enabled", False)))
        cat_grid.Add(self._cat_cb, 1, wx.EXPAND)

        cat_grid.Add(wx.StaticText(panel, label=_("Bind address:")), 0, wx.ALIGN_CENTER_VERTICAL)
        self._host_ctrl = wx.TextCtrl(
            panel,
            value=str(getattr(self._settings, "rigctld_host", "127.0.0.1")),
            name=_("CAT bind address"),
        )
        cat_grid.Add(self._host_ctrl, 1, wx.EXPAND)

        cat_grid.Add(wx.StaticText(panel, label=_("TCP port:")), 0, wx.ALIGN_CENTER_VERTICAL)
        self._port_spin = wx.SpinCtrl(
            panel,
            min=1024,
            max=65535,
            value=str(int(getattr(self._settings, "rigctld_port", 4532))),
            name=_("CAT TCP port"),
        )
        cat_grid.Add(self._port_spin, 1, wx.EXPAND)

        cat_sizer.Add(cat_grid, 0, wx.EXPAND | wx.ALL, 8)
        note = wx.StaticText(
            panel,
            label=_(
                "Compatible with WSJT-X, FLDIGI, JS8Call, Dire Wolf, and Gpredict "
                "(select Hamlib NET rigctl)."
            ),
        )
        note.Wrap(420)
        cat_sizer.Add(note, 0, wx.LEFT | wx.RIGHT | wx.BOTTOM, 8)
        sizer.Add(cat_sizer, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 8)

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
        self.Bind(wx.EVT_BUTTON, self._on_ok, id=wx.ID_OK)

    def _on_ok(self, _event: wx.CommandEvent) -> None:
        try:
            offset_hz = self._offset_ctrl.get_hz()
        except ValueError:
            speech.output(_("Invalid frequency."))
            self._offset_ctrl.SetFocus()
            return

        host = self._host_ctrl.GetValue().strip() or "127.0.0.1"
        port = int(self._port_spin.GetValue())
        cat_enabled = self._cat_cb.GetValue()

        self.cat_changed = (
            cat_enabled != bool(getattr(self._settings, "rigctld_enabled", False))
            or host != str(getattr(self._settings, "rigctld_host", "127.0.0.1"))
            or port != int(getattr(self._settings, "rigctld_port", 4532))
        )

        s_idx = self._shift_choice.GetSelection()
        self._settings.repeater_shift = (
            REPEATER_SHIFTS[s_idx] if 0 <= s_idx < len(REPEATER_SHIFTS) else "simplex"
        )
        self._settings.repeater_offset_hz = offset_hz
        self._settings.vfo_split = self._split_cb.GetValue()
        self._settings.rigctld_enabled = cat_enabled
        self._settings.rigctld_host = host
        self._settings.rigctld_port = port
        self._settings.save()
        self.EndModal(wx.ID_OK)

"""
ui/panels/scenes_panel.py — Bands manager content panel (VFO band presets).

A *band* is a VFO preset (frequency range + demod setup). Bands are shown
in a tree grouped by service category (Broadcast, Shortwave, Amateur, …),
which keeps a large band plan navigable — and tree controls are read
naturally by screen readers (level, expand/collapse).

Hostable in a dialog (the Bands manager) or, in principle, a tab.
"""

from __future__ import annotations

import json
from typing import Callable, Optional, Tuple

import wx
from accessibility import speech
from config.modes import BW_OPTIONS, MODES, STEP_LABELS, STEPS
from config.scenes import Scene, SceneStore
from ui.formatting import fmt_freq
from ui.frequency_input import FrequencyInput
from ui.panels import band_tree

# Step choice: a leading "follow tuning step" entry maps to step == 0.
_STEP_VALUES = [0] + STEPS


class ScenesPanel(wx.Panel):
    """Band-preset management controls (tree + edit form), no frame chrome."""

    def __init__(
        self,
        parent: wx.Window,
        store: SceneStore,
        on_apply: Optional[Callable[[Scene], None]] = None,
        get_current: Optional[Callable[[], Tuple[int, str, int]]] = None,
        on_changed: Optional[Callable[[], None]] = None,
    ) -> None:
        super().__init__(parent)
        self.SetName(_("Bands panel"))
        self._store = store
        self._on_apply_cb = on_apply
        self._get_current_cb = get_current
        self._on_changed_cb = on_changed
        self._pending_overrides: dict = {}   # mode overrides for the form
        self._group_keys: list[str] = []
        self._selected_group_key: str = ""
        self._build_ui()
        self._refresh_tree()
        self._refresh_bw_choices("WFM")
        self._update_ms_btn()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        sizer = wx.BoxSizer(wx.VERTICAL)

        # Band tree (grouped by service)
        self._tree = wx.TreeCtrl(
            self,
            style=wx.TR_HIDE_ROOT | wx.TR_HAS_BUTTONS | wx.TR_SINGLE
            | wx.TR_FULL_ROW_HIGHLIGHT | wx.BORDER_SUNKEN,
            name=_("Bands tree"),
        )
        self._root = self._tree.AddRoot("bands")
        sizer.Add(self._tree, 1, wx.EXPAND | wx.ALL, 8)

        # Edit form
        form_box = wx.StaticBox(self, label=_("Band"))
        form_sizer = wx.StaticBoxSizer(form_box, wx.VERTICAL)
        grid = wx.FlexGridSizer(cols=2, vgap=6, hgap=8)
        grid.AddGrowableCol(1)

        # Create the StaticText label BEFORE its control so screen readers
        # associate each control with the right (preceding) label.
        def _label(text: str) -> None:
            grid.Add(wx.StaticText(self, label=text), 0, wx.ALIGN_CENTER_VERTICAL)

        _label(_("Name:"))
        self._name_ctrl = wx.TextCtrl(self, name=_("Band name"))
        grid.Add(self._name_ctrl, 1, wx.EXPAND)

        _label(_("Group:"))
        self._group_ctrl = wx.ComboBox(
            self,
            choices=[_(g) for g in band_tree.group_order()],
            name=_("Band group"),
        )
        grid.Add(self._group_ctrl, 1, wx.EXPAND)

        _label(_("Band start (blank = unbounded):"))
        self._start_ctrl = FrequencyInput(
            self, name=_("Band start"), unit_name=_("Band start unit"), allow_blank=True
        )
        grid.Add(self._start_ctrl, 1, wx.EXPAND)

        _label(_("Band end (blank = unbounded):"))
        self._end_ctrl = FrequencyInput(
            self, name=_("Band end"), unit_name=_("Band end unit"), allow_blank=True
        )
        grid.Add(self._end_ctrl, 1, wx.EXPAND)

        _label(_("Modulation:"))
        mode_box = wx.BoxSizer(wx.HORIZONTAL)
        self._mode_ctrl = wx.Choice(self, choices=MODES, name=_("Band modulation"))
        self._mode_ctrl.SetSelection(0)
        self._mode_ctrl.Bind(wx.EVT_CHOICE, self._on_mode_change)
        self._ms_btn = wx.Button(self, label=_("Settings…"), name=_("Band modulation settings"))
        self._ms_btn.Bind(wx.EVT_BUTTON, self._on_mode_settings)
        mode_box.Add(self._mode_ctrl, 0, wx.RIGHT, 6)
        mode_box.Add(self._ms_btn, 0)
        grid.Add(mode_box, 1, wx.EXPAND)

        _label(_("Bandwidth:"))
        self._bw_ctrl = wx.Choice(self, name=_("Band bandwidth"))
        grid.Add(self._bw_ctrl, 1, wx.EXPAND)

        _label(_("Tuning step:"))
        self._step_values = list(_STEP_VALUES)
        self._step_ctrl = wx.Choice(
            self,
            choices=[_("Follow tuning step")] + [_(s) for s in STEP_LABELS],
            name=_("Band step"),
        )
        self._step_ctrl.SetSelection(0)
        grid.Add(self._step_ctrl, 1, wx.EXPAND)

        _label(_("Default frequency (optional):"))
        self._default_ctrl = FrequencyInput(
            self,
            name=_("Default frequency"),
            unit_name=_("Default frequency unit"),
            allow_blank=True,
        )
        grid.Add(self._default_ctrl, 1, wx.EXPAND)

        form_sizer.Add(grid, 0, wx.EXPAND | wx.ALL, 6)

        # Advanced: band squelch + per-mode settings (overrides) button
        adv_box = wx.StaticBox(self, label=_("Advanced (optional)"))
        adv_sizer = wx.StaticBoxSizer(adv_box, wx.VERTICAL)
        adv_grid = wx.FlexGridSizer(cols=2, vgap=6, hgap=8)
        adv_grid.AddGrowableCol(1)
        adv_grid.Add(wx.StaticText(self, label=_("Squelch sensitivity (0–10):")), 0, wx.ALIGN_CENTER_VERTICAL)
        self._squelch_ctrl = wx.TextCtrl(self, name=_("Squelch sensitivity override"))
        adv_grid.Add(self._squelch_ctrl, 1, wx.EXPAND)
        adv_sizer.Add(adv_grid, 0, wx.EXPAND | wx.ALL, 6)
        form_sizer.Add(adv_sizer, 0, wx.EXPAND | wx.ALL, 4)

        form_btns = wx.BoxSizer(wx.HORIZONTAL)
        save_btn = wx.Button(self, label=_("Save Band"), name=_("Save band"))
        vfo_btn = wx.Button(self, label=_("Store Current VFO"), name=_("Store current VFO as band"))
        save_btn.Bind(wx.EVT_BUTTON, self._on_save_scene)
        vfo_btn.Bind(wx.EVT_BUTTON, self._on_store_vfo)
        form_btns.Add(save_btn, 0, wx.RIGHT, 6)
        form_btns.Add(vfo_btn, 0)
        form_sizer.Add(form_btns, 0, wx.ALL, 4)
        sizer.Add(form_sizer, 0, wx.EXPAND | wx.ALL, 8)

        # Action buttons (Apply / Delete / Import / Export)
        btn_row = wx.BoxSizer(wx.HORIZONTAL)
        apply_btn = wx.Button(self, label=_("Apply Selected"), name=_("Apply selected band"))
        del_btn = wx.Button(self, label=_("Delete Selected"), name=_("Delete selected band"))
        imp_btn = wx.Button(self, label=_("Import…"), name=_("Import band plan"))
        exp_btn = wx.Button(self, label=_("Export…"), name=_("Export band plan"))
        apply_btn.Bind(wx.EVT_BUTTON, self._on_apply_selected)
        del_btn.Bind(wx.EVT_BUTTON, self._on_delete)
        imp_btn.Bind(wx.EVT_BUTTON, self._on_import)
        exp_btn.Bind(wx.EVT_BUTTON, self._on_export)
        for b in (apply_btn, del_btn, imp_btn, exp_btn):
            btn_row.Add(b, 0, wx.RIGHT, 6)
        sizer.Add(btn_row, 0, wx.ALL, 8)

        self.SetSizer(sizer)
        self._tree.Bind(wx.EVT_TREE_ITEM_ACTIVATED, self._on_apply_selected)
        self._tree.Bind(wx.EVT_TREE_SEL_CHANGED, self._on_select)

    # ------------------------------------------------------------------
    # Tree
    # ------------------------------------------------------------------

    def _refresh_tree(self) -> None:
        band_tree.populate(self._tree, self._root, self._store)
        # Offer the standard groups plus any custom ones the user has made.
        groups = list(band_tree.group_order())
        for s in self._store.get_all():
            if s.group and s.group not in groups:
                groups.append(s.group)
        self._group_keys = groups
        self._group_ctrl.Set([_(g) for g in groups])

    def _selected_scene(self) -> Optional[Scene]:
        return band_tree.selected(self._tree)

    def _refresh_bw_choices(self, mode: str, select_value: Optional[int] = None) -> None:
        options = BW_OPTIONS.get(mode, [])
        self._bw_ctrl.Set([label for _bw, label in options])
        if options:
            sel = 0
            if select_value is not None:
                for i, (bw, _label) in enumerate(options):
                    if bw == select_value:
                        sel = i
                        break
            self._bw_ctrl.SetSelection(sel)

    def _form_bandwidth(self) -> int:
        mode = self._mode_ctrl.GetStringSelection()
        options = BW_OPTIONS.get(mode, [])
        sel = self._bw_ctrl.GetSelection()
        if 0 <= sel < len(options):
            return options[sel][0]
        return options[0][0] if options else 0

    def _notify_changed(self) -> None:
        self._store.save()
        if self._on_changed_cb:
            self._on_changed_cb()

    # ------------------------------------------------------------------
    # Form <-> band
    # ------------------------------------------------------------------

    # Per-mode override attributes carried with the band.
    _OVERRIDE_KEYS = (
        "nfm_deviation", "nfm_ctcss_notch", "wfm_deemphasis",
        "wfm_stereo_mode", "wfm_hiblend_enabled", "wfm_rds_enabled",
    )

    def _update_ms_btn(self) -> None:
        """Enable the Settings… button only if the form modulation has settings."""
        from config.mode_params import params_for
        if hasattr(self, "_ms_btn"):
            self._ms_btn.Enable(bool(params_for(self._mode_ctrl.GetStringSelection())))

    def _on_mode_change(self, _event: wx.CommandEvent) -> None:
        mode = self._mode_ctrl.GetStringSelection()
        self._refresh_bw_choices(mode)
        self._pending_overrides = {}     # overrides are mode-specific
        self._update_ms_btn()

    def _set_step_choice(self, step_hz: int) -> None:
        """Select *step_hz* in the step dropdown, preserving any custom band step."""
        values = list(_STEP_VALUES)
        labels = [_("Follow tuning step")] + [_(s) for s in STEP_LABELS]
        if step_hz not in values:
            values.append(step_hz)
            labels.append(fmt_freq(step_hz))
        self._step_values = values
        self._step_ctrl.Set(labels)
        self._step_ctrl.SetSelection(values.index(step_hz))

    def _on_select(self, _event) -> None:  # noqa: ANN001
        s = self._selected_scene()
        if s is None:
            return
        self._name_ctrl.SetValue(s.name)
        self._selected_group_key = s.group or ""
        if s.group in self._group_keys:
            self._group_ctrl.SetSelection(self._group_keys.index(s.group))
        else:
            self._group_ctrl.SetValue(_(s.group) if s.group else "")
        self._start_ctrl.set_hz(s.freq_start if s.freq_start else None)
        self._end_ctrl.set_hz(s.freq_end if s.freq_end else None)
        self._mode_ctrl.SetStringSelection(s.mode)
        self._refresh_bw_choices(s.mode, s.bandwidth)
        self._set_step_choice(s.step)
        self._default_ctrl.set_hz(s.default_freq)
        self._squelch_ctrl.SetValue("" if s.squelch_sensitivity is None else str(s.squelch_sensitivity))
        self._pending_overrides = {k: getattr(s, k) for k in self._OVERRIDE_KEYS}
        self._update_ms_btn()

    def _resolve_group_key(self) -> str:
        raw_group = self._group_ctrl.GetValue().strip()
        if not raw_group:
            return ""
        sel = self._group_ctrl.GetSelection()
        if 0 <= sel < len(self._group_keys) and self._group_ctrl.GetString(sel) == raw_group:
            return self._group_keys[sel]
        if self._selected_group_key and _(self._selected_group_key) == raw_group:
            return self._selected_group_key
        for key in self._group_keys:
            if _(key) == raw_group:
                return key
        return raw_group

    def _read_form(self) -> Optional[Scene]:
        name = self._name_ctrl.GetValue().strip()
        if not name:
            speech.output(_("Please enter a band name."))
            return None
        try:
            start = self._start_ctrl.get_optional_hz() or 0
            end = self._end_ctrl.get_optional_hz() or 0
            default_freq = self._default_ctrl.get_optional_hz()
        except ValueError:
            speech.output(_("Invalid frequency."))
            return None
        if (start != 0 or end != 0) and not (0 < start < end):
            speech.output(_("Band start must be less than band end."))
            return None
        sq_text = self._squelch_ctrl.GetValue().strip()
        try:
            squelch_sensitivity = int(sq_text) if sq_text else None
        except ValueError:
            speech.output(_("Invalid numeric value."))
            return None
        if squelch_sensitivity is not None and not (0 <= squelch_sensitivity <= 10):
            speech.output(_("Squelch sensitivity must be between 0 and 10."))
            return None
        group = self._resolve_group_key()
        step_sel = self._step_ctrl.GetSelection()
        step_hz = (
            self._step_values[step_sel]
            if 0 <= step_sel < len(self._step_values)
            else 0
        )
        try:
            scene = Scene(
                name=name,
                freq_start=start,
                freq_end=end,
                mode=self._mode_ctrl.GetStringSelection(),
                bandwidth=self._form_bandwidth(),
                step=step_hz,
                default_freq=default_freq,
                squelch_sensitivity=squelch_sensitivity,
                group=group,
            )
        except ValueError:
            speech.output(_("Invalid numeric value."))
            return None
        # Carry the modulation overrides edited via the Settings… button.
        for key, val in self._pending_overrides.items():
            setattr(scene, key, val)
        return scene

    def _on_mode_settings(self, _event: wx.CommandEvent) -> None:
        import types
        from config.mode_params import params_for
        from ui.dialogs.mode_settings_dialog import ModeSettingsDialog
        mode = self._mode_ctrl.GetStringSelection()
        params = params_for(mode)
        if not params:
            speech.output(_("No settings for {mode}.").format(mode=mode))
            return
        target = types.SimpleNamespace(**{p.key: self._pending_overrides.get(p.key) for p in params})
        dlg = ModeSettingsDialog(
            self, mode, target, is_override=True,
            title=_("{mode} settings").format(mode=mode),
        )
        if dlg.ShowModal() == wx.ID_OK:
            for p in params:
                self._pending_overrides[p.key] = getattr(target, p.key)
            speech.output(_("Modulation settings updated. Save the band to apply."))
        dlg.Destroy()

    def _on_save_scene(self, _event: wx.CommandEvent) -> None:
        scene = self._read_form()
        if scene is None:
            return
        existing = self._store.by_name(scene.name)
        if existing is not None:
            idx = self._store.scenes.index(existing)
            self._store.scenes[idx] = scene
        else:
            self._store.add(scene)
        self._refresh_tree()
        self._notify_changed()
        speech.output(_("Saved band {name}.").format(name=_(scene.name)))

    def _on_store_vfo(self, _event: wx.CommandEvent) -> None:
        if self._get_current_cb is None:
            return
        freq_hz, mode, bandwidth = self._get_current_cb()
        self._name_ctrl.SetValue("")
        self._start_ctrl.set_hz(None)
        self._end_ctrl.set_hz(None)
        if mode in MODES:
            self._mode_ctrl.SetStringSelection(mode)
        self._refresh_bw_choices(mode, bandwidth)
        self._default_ctrl.set_hz(freq_hz)
        self._pending_overrides = {}
        self._update_ms_btn()
        self._name_ctrl.SetFocus()
        speech.output(
            _("Storing {freq} as a band. Enter a name and edges, then save.").format(
                freq=fmt_freq(freq_hz)
            )
        )

    def _on_apply_selected(self, _event) -> None:  # noqa: ANN001
        s = self._selected_scene()
        if s is None:
            speech.output(_("No band selected."))
            return
        if self._on_apply_cb:
            self._on_apply_cb(s)

    def _on_delete(self, _event) -> None:  # noqa: ANN001
        s = self._selected_scene()
        if s is None:
            speech.output(_("No band selected."))
            return
        self._store.scenes.remove(s)
        self._refresh_tree()
        self._notify_changed()
        speech.output(_("Deleted band {name}.").format(name=_(s.name)))

    # ------------------------------------------------------------------
    # Import / export (whole band plan)
    # ------------------------------------------------------------------

    def _on_export(self, _event: wx.CommandEvent) -> None:
        with wx.FileDialog(
            self, _("Export band plan"), defaultFile="band-plan.json",
            wildcard="JSON (*.json)|*.json",
            style=wx.FD_SAVE | wx.FD_OVERWRITE_PROMPT,
        ) as fd:
            if fd.ShowModal() != wx.ID_OK:
                return
            try:
                self._store.save(fd.GetPath())
                speech.output(_("Band plan exported."))
            except OSError as exc:
                speech.output(_("Export failed: {err}").format(err=exc))

    def _on_import(self, _event: wx.CommandEvent) -> None:
        with wx.FileDialog(
            self, _("Import band plan"),
            wildcard="JSON (*.json)|*.json",
            style=wx.FD_OPEN | wx.FD_FILE_MUST_EXIST,
        ) as fd:
            if fd.ShowModal() != wx.ID_OK:
                return
            try:
                with open(fd.GetPath(), "r", encoding="utf-8") as fh:
                    data = json.load(fh)
                if not isinstance(data, list) or not all(isinstance(item, dict) for item in data):
                    raise ValueError("Invalid band plan format")
                imported = [Scene.from_dict(item) for item in data]
            except (OSError, json.JSONDecodeError, TypeError, KeyError, ValueError) as exc:
                speech.output(_("Import failed: {err}").format(err=exc))
                return
        by_name = {s.name: s for s in self._store.scenes}
        for s in imported:
            by_name[s.name] = s
        self._store.scenes = list(by_name.values())
        self._refresh_tree()
        self._notify_changed()
        speech.output(_("Band plan imported."))

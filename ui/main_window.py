"""
ui/main_window.py — AccessDR main application window.

Hosts the primary radio controls (frequency, mode, bandwidth, start/stop,
volume, squelch) and coordinates the SDR device, DSP processing, and audio
output.  DSP runs inline in the SDR capture callback; cross-thread
communication to the UI is via wx.CallAfter.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import wx

from accessibility import speech
from accessibility.sonification import Sonification
from config.channels import Channel, ChannelMapStore
from config.modes import (
    AUDIO_RATE, BW_OPTIONS, MODE_KEYS, MODES,
    STEP_LABELS, STEPS,
)
from config.scenes import Scene, SceneStore
from config.settings import Settings
from core.operating_mode import OperatingState, OpMode
from core.audio import AudioOutput
from core.dsp.audio_fx import (
    AGC_MODES,
    AGC_MODE_CHOICES,
    NOTCH_MODES,
    NOTCH_MODE_CHOICES,
)
from core.dsp.noise_blanker import NoiseBlanker
from core.dsp.pipeline import PipelineCallbacks
from core.iq_recorder import IQRecorder, make_iq_filename
from core.platform_utils import elevate_process_priority
from core.rigctld import RigctldCallbacks, RigctldServer
from core.scanner import Scanner
from core.signal_utils import s_meter
from core.vfo_state import VfoController, repeater_shift_label
from ui.cursor_controller import CursorController
from ui.formatting import (
    DISPLAY_UNIT_CHOICES,
    DISPLAY_UNIT_CODES,
    display_unit_label,
    fmt_freq,
    set_display_unit,
)
from ui.frequency_input import FrequencyDialog
from ui.panels.channels_panel import ChannelsPanel
from ui.radio_controller import RadioController
from ui.spectrum_controller import SpectrumController
from ui.spectrum_panel import SpectrumPanel

logger = logging.getLogger(__name__)

elevate_process_priority()


class MainWindow(wx.Frame):
    """Primary application window."""

    def __init__(self, parent, title: str) -> None:
        super().__init__(parent, title=title, size=(700, 780))
        self.SetName(_("AccessDR Main Window"))
        self._base_title = title

        # Load persisted settings
        self._settings = Settings.load()
        self._settings.freq_unit = set_display_unit(self._settings.freq_unit)

        # Core objects
        self._audio = AudioOutput(
            sample_rate=AUDIO_RATE,
            device=self._settings.audio_device,
            blocksize=self._settings.audio_buffer_size,
        )
        self._audio.volume = self._settings.volume
        self._audio.squelch_enabled = self._settings.squelch_enabled
        self._audio.squelch_hysteresis_db = self._settings.squelch_hysteresis_db
        self._audio.squelch_hang_ms = self._settings.squelch_hang_ms
        self._audio.muted = self._settings.muted
        self._noise_blanker = NoiseBlanker(self._settings.noise_blanker_threshold)
        self._noise_blanker.enabled = self._settings.noise_blanker_enabled
        self._radio = RadioController(self._settings, self._audio, self._noise_blanker)
        self._radio.set_error_callback(self._on_sdr_error)
        self._sonification = Sonification(
            min_pitch=self._settings.sonification_min_hz,
            max_pitch=self._settings.sonification_max_hz,
            sweep_speed=self._settings.sonification_sweep_speed,
            spectrum_averaging_ms=self._settings.spectrum_averaging_ms,
            pitch_smoothing_ms=self._settings.pitch_smoothing_ms,
        )
        self._sonification.set_on_finish(self._on_sweep_finished)
        self._sync_sonification_device()
        self._scanner = Scanner(
            set_frequency_cb=self._tune,
            get_signal_db_cb=lambda: self._audio.signal_db,
            dispatcher=wx.CallAfter,
            get_squelch_open_cb=lambda: self._audio._sq_open,
        )
        from config.regions import resolve_region
        if not self._settings.applied_region:
            self._settings.applied_region = resolve_region(self._settings.region)
        self._scenes = SceneStore()
        self._scenes.load(region=self._settings.applied_region)
        self._channels = ChannelMapStore()
        self._channels.load(region=self._settings.applied_region)

        # Operating mode (VFO/MR), restored from persisted settings.
        restored_scene = (
            self._scenes.by_name(self._settings.active_scene)
            if self._settings.active_scene else None
        ) or self._scenes.free_scene()
        try:
            restored_mode = OpMode(self._settings.op_mode)
        except ValueError:
            restored_mode = OpMode.VFO
        self._opstate = OperatingState(
            scene=restored_scene,
            channel_map=self._channels.active_map(),
            mode=restored_mode,
        )
        self._opstate.channel_index = self._settings.active_channel

        # Phase 2 transceiver/RX state: Dual VFO A/B, IQ recorder, CAT server
        self._vfo = VfoController.from_settings(self._settings)
        self._iq_recorder = IQRecorder()
        self._rigctld: Optional[RigctldServer] = None

        # Runtime state
        self._step_idx = (
            STEPS.index(self._settings.step)
            if self._settings.step in STEPS
            else STEPS.index(1_000)
        )
        self._last_spectrum: Optional[np.ndarray] = None
        self._sweeping: bool = False               # continuous sweep running
        self._mode_pending: bool = False           # waiting for mode letter after M
        self._above_threshold: bool = False        # auto-announce threshold state
        self._status_frame: int = 0                 # status-bar refresh throttle
        self._recording_path: str = ""               # current recording file path
        self._save_later = None                     # debounced settings save (wx.CallLater)

        # Open dialogs cache (so we don't create duplicates)
        self._dialogs: dict = {}

        self._build_menu()
        self._build_toolbar()
        self._build_ui()
        self._build_status_bar()

        # Controllers (created after _build_ui so widgets exist)
        self._spectrum_ctrl = SpectrumController(self._settings, self._spectrum_panel)
        self._cursor = CursorController(
            self, self._settings, self._sonification,
            self._spectrum_panel, self._spectrum_ctrl,
            tune_cb=self._tune, duck_cb=self._audio.duck,
            freq_ctrl=self._freq_ctrl,
            is_active_cb=lambda: self._notebook.GetSelection() == 0,
            get_spectrum_cb=lambda: self._last_spectrum,
        )
        self._spectrum_ctrl.on_zoom_changed = self._cursor.refresh_demod_marker
        self._spectrum_panel.set_cursor_click_callback(self._cursor.on_spectrum_click)
        self._action_table = self._build_dispatch_table()
        # Align the initial tab with the restored operating mode (without
        # firing a page-changed event), then show the context anchor.
        self._notebook.ChangeSelection(1 if self._opstate.mode is OpMode.MR else 0)
        self._set_vfo_widgets_visible(self._opstate.mode is OpMode.VFO)
        self._update_context_anchor()

        self.Bind(wx.EVT_CLOSE, self._on_close)
        self.Bind(wx.EVT_CHAR_HOOK, self._on_key)
        self.Bind(wx.EVT_KEY_UP, self._on_key_up)

        self._apply_settings_to_ui()
        self._sync_rigctld(announce=False)

        # Background check for a newer release (installed build only).
        wx.CallAfter(self._maybe_check_updates_on_startup)

    # ==================================================================
    # UI construction
    # ==================================================================

    def _build_menu(self) -> None:
        mb = wx.MenuBar()

        # File
        file_menu = wx.Menu()
        file_menu.Append(wx.ID_EXIT, _("E&xit\tAlt+F4"))
        mb.Append(file_menu, _("&File"))

        # Radio (VFO / Channels are tabs; bands are managed in a dialog)
        radio_menu = wx.Menu()
        item_freq = radio_menu.Append(wx.ID_ANY, _("&Enter Frequency…\tCtrl+Q"))
        item_bands = radio_menu.Append(wx.ID_ANY, _("&Bands…\tCtrl+Shift+B"))
        item_scanner = radio_menu.Append(wx.ID_ANY, _("Sca&nner…\tCtrl+N"))
        radio_menu.AppendSeparator()
        item_iq_rec = radio_menu.Append(wx.ID_ANY, _("Record &IQ\tShift+R"))
        item_iq_play = radio_menu.Append(wx.ID_ANY, _("&Play IQ Recording…\tCtrl+I"))
        self.Bind(wx.EVT_MENU, self._on_enter_freq_menu, item_freq)
        self.Bind(wx.EVT_MENU, lambda e: self._open_bands_dialog(), item_bands)
        self.Bind(wx.EVT_MENU, lambda e: self._open_scanner_dialog(), item_scanner)
        self.Bind(wx.EVT_MENU, lambda e: self._toggle_iq_recording(), item_iq_rec)
        self.Bind(wx.EVT_MENU, lambda e: self._open_iq_playback(), item_iq_play)
        mb.Append(radio_menu, _("&Radio"))

        # Options
        options_menu = wx.Menu()
        item_rf = options_menu.Append(wx.ID_ANY, _("&RF Settings…\tCtrl+R"))
        item_spectrum = options_menu.Append(wx.ID_ANY, _("&Spectrum Settings…\tCtrl+S"))
        item_audio = options_menu.Append(wx.ID_ANY, _("&Audio Settings…\tCtrl+D"))
        item_rec = options_menu.Append(wx.ID_ANY, _("R&ecording Settings…\tCtrl+E"))
        options_menu.AppendSeparator()
        item_general = options_menu.Append(wx.ID_ANY, _("&Language && Region…\tCtrl+L"))
        item_rep_cat = options_menu.Append(wx.ID_ANY, _("Re&peater && CAT Control…\tCtrl+K"))
        item_rtl_tcp = options_menu.Append(wx.ID_ANY, _("Remote SD&R…\tCtrl+G"))
        self.Bind(wx.EVT_MENU, lambda e: self._open_rf_dialog(), item_rf)
        self.Bind(wx.EVT_MENU, lambda e: self._open_spectrum_dialog(), item_spectrum)
        self.Bind(wx.EVT_MENU, lambda e: self._open_audio_dialog(), item_audio)
        self.Bind(wx.EVT_MENU, lambda e: self._open_recording_dialog(), item_rec)
        self.Bind(wx.EVT_MENU, lambda e: self._open_general_dialog(), item_general)
        self.Bind(wx.EVT_MENU, lambda e: self._open_repeater_cat_dialog(), item_rep_cat)
        self.Bind(wx.EVT_MENU, lambda e: self._open_rtl_tcp_dialog(), item_rtl_tcp)
        mb.Append(options_menu, _("&Options"))
        # Modulation settings live on the per-modulation "Settings…" buttons
        # (VFO, Bands, Channels) — there is no global modulation dialog.

        # Help
        help_menu = wx.Menu()
        item_guide = help_menu.Append(wx.ID_ANY, _("&User Guide…\tCtrl+H"))
        help_menu.Append(wx.ID_HELP, _("&Keyboard Shortcuts…\tF1"))
        item_update = help_menu.Append(wx.ID_ANY, _("Check for &Updates…"))
        help_menu.AppendSeparator()
        help_menu.Append(wx.ID_ABOUT, _("&About AccessDR"))
        self.Bind(wx.EVT_MENU, self._on_open_user_guide, item_guide)
        self.Bind(wx.EVT_MENU, lambda e: self._check_for_updates(manual=True), item_update)
        mb.Append(help_menu, _("&Help"))

        self.SetMenuBar(mb)

        # Bind standard IDs
        self.Bind(wx.EVT_MENU, self._on_exit, id=wx.ID_EXIT)
        self.Bind(wx.EVT_MENU, self._on_open_help, id=wx.ID_HELP)
        self.Bind(wx.EVT_MENU, self._on_open_about, id=wx.ID_ABOUT)

    def _build_toolbar(self) -> None:
        """Persistent native toolbar: Start/Stop, Volume, Mute, Squelch.

        A frame toolbar is independent of the notebook, so these always-needed
        controls stay visible in both VFO and Memory modes.
        """
        tb = self.CreateToolBar(wx.TB_HORIZONTAL | wx.TB_TEXT)
        self._toolbar = tb

        # Start / Stop (accessible button; label flips between Start and Stop)
        self._start_btn = wx.Button(tb, label=_("▶ Start"), name=_("Start radio"))
        self._start_btn.Bind(wx.EVT_BUTTON, self._on_start_stop)
        tb.AddControl(self._start_btn)
        tb.AddSeparator()

        # Volume
        tb.AddControl(wx.StaticText(tb, label=_("Volume:")))
        self._vol_slider = wx.Slider(
            tb, value=round(self._settings.volume * 100),
            minValue=0, maxValue=100, style=wx.SL_HORIZONTAL,
            name=_("Volume slider"), size=(120, -1),
        )
        self._vol_slider.Bind(wx.EVT_SLIDER, self._on_volume)
        tb.AddControl(self._vol_slider)
        self._mute_btn = wx.ToggleButton(tb, label=_("Mute (F3)"), name=_("Mute toggle"))
        self._mute_btn.SetValue(self._settings.muted)
        self._mute_btn.Bind(wx.EVT_TOGGLEBUTTON, self._on_mute)
        tb.AddControl(self._mute_btn)
        tb.AddSeparator()

        # Squelch (sensitivity slider + on/off toggle)
        tb.AddControl(wx.StaticText(tb, label=_("Squelch:")))
        self._sq_slider = wx.Slider(
            tb, value=self._settings.squelch_sensitivity,
            minValue=0, maxValue=10, style=wx.SL_HORIZONTAL,
            name=_("Squelch sensitivity slider"), size=(120, -1),
        )
        self._sq_slider.Bind(wx.EVT_SLIDER, self._on_squelch)
        tb.AddControl(self._sq_slider)
        self._sq_lbl = wx.StaticText(
            tb, label=str(self._settings.squelch_sensitivity),
            name=_("Squelch sensitivity display"),
        )
        tb.AddControl(self._sq_lbl)
        self._sq_off_btn = wx.ToggleButton(
            tb, label=_("Off (Ctrl+Shift+A)"), name=_("Squelch off toggle"),
        )
        self._sq_off_btn.SetValue(not self._settings.squelch_enabled)
        self._sq_off_btn.Bind(wx.EVT_TOGGLEBUTTON, self._on_squelch_off_toggle)
        tb.AddControl(self._sq_off_btn)
        if not self._settings.squelch_enabled:
            self._sq_slider.Enable(False)
            self._sq_lbl.SetLabel(_("Off"))

        self._monitor_active: bool = False
        tb.Realize()

    def _build_ui(self) -> None:
        panel = wx.Panel(self)
        panel.SetName(_("Main controls panel"))
        self._main_panel = panel
        outer = wx.BoxSizer(wx.VERTICAL)

        # === Notebook: VFO / Channels ===  (bands are a VFO dropdown + modal)
        self._notebook = wx.Notebook(panel, name=_("Workspace"))
        self._build_vfo_page(self._notebook)          # page 0
        self._memory_panel = ChannelsPanel(
            self._notebook, self._channels,
            on_load=self._on_channel_load,
            get_current=self._get_current_vfo,
            on_changed=self._on_channels_changed,
        )
        self._notebook.AddPage(self._memory_panel, _("Channels"))   # page 1
        self._notebook.Bind(wx.EVT_NOTEBOOK_PAGE_CHANGED, self._on_tab_changed)
        outer.Add(self._notebook, 1, wx.EXPAND | wx.ALL, 8)

        # --- Sweep toggle button (VFO-only; shown/hidden with the spectrum) ---
        sweep_row = wx.BoxSizer(wx.HORIZONTAL)
        self._sweep_btn = wx.ToggleButton(
            panel, label=_("Start Sweep (Ctrl+F5)"), name=_("Toggle continuous sweep")
        )
        self._sweep_btn.Bind(wx.EVT_TOGGLEBUTTON, self._on_sweep_toggle)
        sweep_row.Add(self._sweep_btn, 0, wx.ALIGN_CENTER_VERTICAL)
        outer.Add(sweep_row, 0, wx.LEFT | wx.RIGHT | wx.BOTTOM, 8)

        # --- Spectrum display ---
        self._spectrum_panel = SpectrumPanel(panel, self._sonification, self._settings)
        outer.Add(self._spectrum_panel, 1, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 8)

        panel.SetSizer(outer)
        self._update_bw_choices(self._settings.mode, select_value=self._settings.bandwidth)

    def _build_vfo_page(self, notebook: wx.Notebook) -> None:
        """Build the VFO tab: scene selector + frequency/step + mode/bw."""
        page = wx.Panel(notebook)
        page.SetName(_("VFO panel"))
        sizer = wx.BoxSizer(wx.VERTICAL)

        # Band selector: a button that pops up a grouped menu, so changing
        # band is deliberate (not an always-live control that's easy to nudge).
        band_row = wx.BoxSizer(wx.HORIZONTAL)
        self._band_btn = wx.Button(page, name=_("Select band"))
        self._band_btn.Bind(wx.EVT_BUTTON, self._on_band_button)
        band_row.Add(self._band_btn, 0, wx.ALIGN_CENTER_VERTICAL)
        self._vfo_btn = wx.Button(
            page, name=_("Active VFO, press to swap A and B")
        )
        self._vfo_btn.Bind(wx.EVT_BUTTON, lambda e: self._swap_vfo())
        band_row.Add(self._vfo_btn, 0, wx.ALIGN_CENTER_VERTICAL | wx.LEFT, 6)
        sizer.Add(band_row, 0, wx.ALL, 6)
        self._refresh_band_button()
        self._refresh_vfo_button()

        # Frequency row
        freq_row = wx.BoxSizer(wx.HORIZONTAL)
        freq_label = wx.StaticText(page, label=_("Frequency:"))
        self._freq_ctrl = wx.TextCtrl(
            page, value=fmt_freq(self._settings.frequency),
            name=_("Frequency display"), size=(160, -1),
        )
        self._freq_ctrl.SetEditable(False)
        tune_up = wx.Button(page, label="▲", name=_("Tune up"), size=(32, -1))
        tune_dn = wx.Button(page, label="▼", name=_("Tune down"), size=(32, -1))
        tune_up.Bind(wx.EVT_BUTTON, lambda e: self._step_frequency(+1))
        tune_dn.Bind(wx.EVT_BUTTON, lambda e: self._step_frequency(-1))

        # Keep tune buttons for mouse users but skip in keyboard tab order.
        def _skip_focus(evt):
            btn = evt.GetEventObject()
            if wx.GetKeyState(wx.WXK_SHIFT):
                btn.Navigate(wx.NavigationKeyEvent.IsBackward)
            else:
                btn.Navigate(wx.NavigationKeyEvent.IsForward)
        for btn in (tune_up, tune_dn):
            btn.Bind(wx.EVT_SET_FOCUS, _skip_focus)

        step_label = wx.StaticText(page, label=_("Step:"))
        self._step_choice = wx.Choice(
            page, choices=[_(s) for s in STEP_LABELS], name=_("Tuning step")
        )
        self._step_choice.SetSelection(self._step_idx)
        self._step_choice.Bind(wx.EVT_CHOICE, self._on_step_change)

        unit_label = wx.StaticText(page, label=_("Unit:"))
        self._unit_choice = wx.Choice(
            page,
            choices=[_(lbl) for _code, lbl in DISPLAY_UNIT_CHOICES],
            name=_("Frequency display unit"),
        )
        unit_idx = (
            DISPLAY_UNIT_CODES.index(self._settings.freq_unit)
            if self._settings.freq_unit in DISPLAY_UNIT_CODES
            else 0
        )
        self._unit_choice.SetSelection(unit_idx)
        self._unit_choice.Bind(wx.EVT_CHOICE, self._on_unit_change)

        for w in (
            freq_label, self._freq_ctrl, tune_up, tune_dn,
            step_label, self._step_choice,
            unit_label, self._unit_choice,
        ):
            freq_row.Add(w, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 4)
        sizer.Add(freq_row, 0, wx.ALL, 6)

        # Modulation / BW row
        mode_row = wx.BoxSizer(wx.HORIZONTAL)
        mode_label = wx.StaticText(page, label=_("Modulation:"))
        self._mode_choice = wx.Choice(page, choices=MODES, name=_("Modulation"))
        self._mode_choice.SetStringSelection(self._settings.mode)
        self._mode_choice.Bind(wx.EVT_CHOICE, self._on_mode_change)
        self._mode_settings_btn = wx.Button(page, label=_("Settings…"), name=_("Modulation settings"))
        self._mode_settings_btn.Bind(wx.EVT_BUTTON, lambda e: self._open_mode_settings())
        bw_label = wx.StaticText(page, label=_("Bandwidth:"))
        self._bw_choice = wx.Choice(page, choices=[], name=_("Filter bandwidth"))
        self._bw_choice.Bind(wx.EVT_CHOICE, self._on_bw_change)
        for w in (mode_label, self._mode_choice, self._mode_settings_btn, bw_label, self._bw_choice):
            mode_row.Add(w, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 4)
        sizer.Add(mode_row, 0, wx.ALL, 6)
        self._update_mode_settings_btn()

        page.SetSizer(sizer)
        notebook.AddPage(page, _("VFO"))

    def _build_status_bar(self) -> None:
        self._statusbar = self.CreateStatusBar(name=_("Status bar"))
        self._statusbar.SetStatusText(_("Ready — no device connected."))

    # ==================================================================
    # Settings → UI sync
    # ==================================================================

    def _apply_settings_to_ui(self) -> None:
        self._freq_ctrl.SetValue(fmt_freq(self._settings.frequency))
        if self._settings.mode in MODES:
            self._mode_choice.SetStringSelection(self._settings.mode)
        self._update_bw_choices(self._settings.mode, select_value=self._settings.bandwidth)
        self._vol_slider.SetValue(round(self._settings.volume * 100))
        self._mute_btn.SetValue(self._settings.muted)
        self._sq_slider.SetValue(self._settings.squelch_sensitivity)
        self._sq_lbl.SetLabel(
            str(self._settings.squelch_sensitivity)
            if self._settings.squelch_enabled
            else _("Off")
        )
        # Reflect the restored band / mode / channel context immediately.
        self._update_context_anchor()

    # ==================================================================
    # Frequency control
    # ==================================================================

    def _tune(self, freq_hz: int, announce: bool = True) -> None:
        """Set frequency (may be called from any thread)."""
        self._vfo.reverse = False
        self._vfo.update_active(frequency=freq_hz)
        self._settings.frequency = freq_hz
        self._radio.set_frequency(freq_hz)
        listen = int(freq_hz + self._cursor.demod_offset)
        wx.CallAfter(self._after_tune_ui, listen, announce)

    def _after_tune_ui(self, listen_hz: int, announce: bool) -> None:
        if not self or self.IsBeingDeleted():
            return
        self._freq_ctrl.SetValue(fmt_freq(listen_hz))
        if announce:
            speech.output(fmt_freq(listen_hz))
        self._refresh_vfo_button()
        self._update_context_anchor()
        self._cursor._update_demod_marker()
        self._schedule_save()

    def _step_frequency(self, direction: int) -> None:
        step = STEPS[self._step_idx]
        new_freq = self._settings.frequency + direction * step
        new_freq = max(100_000, new_freq)
        self._tune(new_freq)

    def _on_enter_freq_menu(self, _event: wx.CommandEvent) -> None:
        self._open_freq_dialog()

    def _open_freq_dialog(self) -> None:
        """Open a modal dialog to enter a new frequency with explicit unit selection."""
        dlg = FrequencyDialog(
            self,
            title=_("Tune to Frequency"),
            prompt=_("&Frequency:"),
            initial_hz=self._settings.frequency,
        )
        if dlg.ShowModal() == wx.ID_OK and dlg.frequency_hz is not None:
            self._cursor.reset_offset()
            self._tune(dlg.frequency_hz)
        dlg.Destroy()

    def _open_demod_freq_dialog(self) -> None:
        """Open a modal dialog to set the demod (listening) frequency."""
        dlg = FrequencyDialog(
            self,
            title=_("Set Listening Frequency"),
            prompt=_("&Listening frequency:"),
            initial_hz=int(self._cursor.listening_freq()),
        )
        if dlg.ShowModal() == wx.ID_OK and dlg.frequency_hz is not None:
            offset = dlg.frequency_hz - self._settings.frequency
            self._cursor.set_demod_offset(offset)
            speech.output(
                _("Listening {freq}").format(freq=fmt_freq(self._cursor.listening_freq()))
            )
        dlg.Destroy()

    def _on_step_change(self, event: wx.CommandEvent) -> None:
        self._step_idx = event.GetSelection()
        self._settings.step = STEPS[self._step_idx]
        self._schedule_save()
        speech.output(_("Step {step}").format(step=_(STEP_LABELS[self._step_idx])))

    def _cycle_step(self, direction: int = +1) -> None:
        self._step_idx = (self._step_idx + direction) % len(STEPS)
        self._step_choice.SetSelection(self._step_idx)
        self._settings.step = STEPS[self._step_idx]
        self._schedule_save()
        speech.output(_("Step {step}").format(step=_(STEP_LABELS[self._step_idx])))

    def _on_unit_change(self, event: wx.CommandEvent) -> None:
        idx = event.GetSelection()
        if 0 <= idx < len(DISPLAY_UNIT_CODES):
            self._apply_freq_unit(DISPLAY_UNIT_CODES[idx], announce=True)

    def _cycle_freq_unit(self) -> None:
        cur = self._settings.freq_unit
        idx = DISPLAY_UNIT_CODES.index(cur) if cur in DISPLAY_UNIT_CODES else 0
        nxt = DISPLAY_UNIT_CODES[(idx + 1) % len(DISPLAY_UNIT_CODES)]
        self._apply_freq_unit(nxt, announce=True)

    def _apply_freq_unit(self, unit_code: str, announce: bool = True) -> None:
        norm = set_display_unit(unit_code)
        self._settings.freq_unit = norm
        if hasattr(self, "_unit_choice"):
            self._unit_choice.SetSelection(DISPLAY_UNIT_CODES.index(norm))
        listen_hz = (
            int(self._cursor.listening_freq())
            if hasattr(self, "_cursor")
            else self._settings.frequency
        )
        self._freq_ctrl.SetValue(fmt_freq(listen_hz))
        self._memory_panel._refresh_list()
        self._refresh_bands_dialog()
        self._update_context_anchor()
        self._schedule_save()
        if announce:
            speech.output(
                _("Display unit {unit}, {freq}").format(
                    unit=_(display_unit_label(norm)),
                    freq=fmt_freq(listen_hz),
                )
            )

    def _refresh_bands_dialog(self) -> None:
        """Refresh open modeless Bands and Scanner windows, if any."""
        for key in ("bands", "scanner"):
            dlg = self._dialogs.get(key)
            if dlg and not dlg.IsBeingDeleted() and hasattr(dlg, "refresh"):
                dlg.refresh()

    # ==================================================================
    # Mode / bandwidth control
    # ==================================================================

    def _update_bw_choices(self, mode: str, select_value: Optional[int] = None) -> None:
        options = BW_OPTIONS.get(mode, [])
        self._bw_choice.Clear()
        for _, label in options:
            self._bw_choice.Append(label)
        if options:
            sel = 0
            if select_value is not None:
                for i, (bw, _lbl) in enumerate(options):
                    if bw == select_value:
                        sel = i
                        break
            self._bw_choice.SetSelection(sel)
            self._settings.bandwidth = options[sel][0]

    def _on_mode_change(self, event: wx.CommandEvent) -> None:
        mode = event.GetString()
        self._settings.mode = mode
        self._update_bw_choices(mode)
        self._vfo.update_active(mode=mode, bandwidth=self._settings.bandwidth)
        wfm_kw = self._radio.wfm_kwargs() if mode == "WFM" else {}
        nfm_kw = self._radio.nfm_kwargs() if mode == "NFM" else {}
        self._radio.set_mode(mode, wfm_kw, nfm_kw)
        self._update_mode_settings_btn()
        speech.output(_("Modulation {mode}").format(mode=mode))

    def _on_bw_change(self, event: wx.CommandEvent) -> None:
        mode = self._mode_choice.GetStringSelection()
        options = BW_OPTIONS.get(mode, [])
        idx = event.GetSelection()
        if 0 <= idx < len(options):
            self._settings.bandwidth = options[idx][0]
            self._vfo.update_active(bandwidth=options[idx][0])
            speech.output(_("Bandwidth {bw}").format(bw=options[idx][1]))

    def _set_mode(self, mode: str, announce: bool = True) -> None:
        if mode not in MODES:
            return
        self._mode_choice.SetStringSelection(mode)
        self._settings.mode = mode
        self._update_bw_choices(mode)
        self._vfo.update_active(mode=mode, bandwidth=self._settings.bandwidth)
        wfm_kw = self._radio.wfm_kwargs() if mode == "WFM" else {}
        nfm_kw = self._radio.nfm_kwargs() if mode == "NFM" else {}
        self._radio.set_mode(mode, wfm_kw, nfm_kw)
        self._update_mode_settings_btn()
        if announce:
            speech.output(_("Modulation {mode}").format(mode=mode))

    def _apply_mode_overrides(self, source) -> None:
        """Apply a band/channel's non-None mode overrides to live settings.

        Attribute names on the source match config.mode_params / Settings,
        so the override simply replaces the global value for this session.
        """
        from config.mode_params import params_for
        changed = False
        for p in params_for(self._settings.mode):
            val = getattr(source, p.key, None)
            if val is not None:
                setattr(self._settings, p.key, val)
                changed = True
        if changed:
            self._radio.rebuild_wfm()
            self._radio.rebuild_nfm()

    def _update_mode_settings_btn(self) -> None:
        """Enable the VFO Settings… button only if the modulation has settings."""
        from config.mode_params import params_for
        if hasattr(self, "_mode_settings_btn"):
            self._mode_settings_btn.Enable(bool(params_for(self._settings.mode)))

    def _open_mode_settings(self) -> None:
        """Edit the current (live) modulation's settings."""
        from config.mode_params import params_for
        from ui.dialogs.mode_settings_dialog import ModeSettingsDialog
        mode = self._settings.mode
        if not params_for(mode):
            return
        dlg = ModeSettingsDialog(self, mode, self._settings, is_override=False)
        if dlg.ShowModal() == wx.ID_OK:
            self._settings.save()
            self._radio.rebuild_wfm()
            self._radio.rebuild_nfm()
            speech.output(_("{mode} settings applied.").format(mode=mode))
        dlg.Destroy()

    def _set_bandwidth(self, value: int) -> None:
        """Select a bandwidth value, syncing the choice control.

        ``settings.bandwidth`` is not consumed by the DSP pipeline (demod
        kwargs carry the filtering), so this just records the value and
        reflects it in the UI for consistency.
        """
        self._settings.bandwidth = value
        self._vfo.update_active(bandwidth=value)
        options = BW_OPTIONS.get(self._settings.mode, [])
        for idx, (bw, _label) in enumerate(options):
            if bw == value:
                self._bw_choice.SetSelection(idx)
                break

    # ==================================================================
    # Operating mode (VFO / MR), scenes and channels
    # ==================================================================

    def _page_nav(self, direction: int) -> None:
        """PageUp/Down: channel step in MR mode, frequency step in VFO."""
        res = self._opstate.step(
            direction, self._settings.frequency, STEPS[self._step_idx]
        )
        if res.mode is OpMode.VFO:
            if res.frequency is not None:
                self._cursor.reset_offset()
                if res.at_edge:
                    self._tune(res.frequency, announce=False)
                    speech.output(
                        _("Band edge, {freq}").format(freq=fmt_freq(res.frequency))
                    )
                else:
                    self._tune(res.frequency)
        elif res.channel is None:
            speech.output(_("No channels in this map."))
        else:
            self._load_channel(res.channel)

    def _apply_sensitivity_override(self, value) -> None:
        """Apply a band/channel squelch sensitivity override (0–10)."""
        if value is None:
            return
        self._apply_sensitivity(value)

    def _load_channel(self, ch: Channel) -> None:
        """Tune to a channel and announce number, label, frequency."""
        self._cursor.reset_offset()
        self._set_mode(ch.mode)
        self._set_bandwidth(ch.bandwidth)
        self._apply_mode_overrides(ch)
        self._apply_sensitivity_override(ch.squelch_sensitivity)
        self._tune(ch.frequency, announce=False)
        self._persist_op_state()
        speech.output(
            _("Channel {n}, {label}, {freq}").format(
                n=ch.number, label=ch.label, freq=fmt_freq(ch.frequency)
            )
        )

    def _toggle_vfo_mr(self) -> None:
        """Toggle VFO <-> Memory by switching tab (which sets the mode)."""
        sel = self._notebook.GetSelection()
        self._notebook.SetSelection(0 if sel == 1 else 1)  # VFO <-> Channels

    def _apply_scene(self, scene: Scene) -> None:
        """Apply a scene's demod setup and tune into its band."""
        self._opstate.set_scene(scene)
        self._set_mode(scene.mode)
        self._set_bandwidth(scene.bandwidth)
        self._apply_mode_overrides(scene)
        self._apply_sensitivity_override(scene.squelch_sensitivity)
        landing = scene.landing_freq()
        if landing is not None:
            self._cursor.reset_offset()
            self._tune(landing, announce=False)
        self._refresh_band_button()
        self._update_context_anchor()
        self._persist_op_state()
        speech.output(_("Band {name}").format(name=_(scene.name)))

    def _cycle_scene(self, direction: int) -> None:
        """Select the next/previous scene (VFO mode only)."""
        if self._opstate.mode is not OpMode.VFO:
            speech.output(_("Bands are available in VFO mode."))
            return
        scenes = self._scenes.get_all()
        if not scenes:
            return
        names = [s.name for s in scenes]
        try:
            idx = names.index(self._opstate.scene.name)
        except ValueError:
            idx = 0
        self._apply_scene(scenes[(idx + direction) % len(scenes)])

    # ==================================================================
    # Start / Stop
    # ==================================================================

    def _on_start_stop(self, _event: wx.CommandEvent) -> None:
        if self._radio.running:
            self._stop_radio()
        else:
            self._start_radio()

    def _start_radio(self) -> None:
        callbacks = PipelineCallbacks(
            on_spectrum=lambda s: wx.CallAfter(self._on_spectrum_update, s),
            on_stereo_change=lambda st: wx.CallAfter(self._on_stereo_change, st),
            on_rds_station=lambda n: wx.CallAfter(self._on_rds_station, n),
        )
        if not self._radio.start(callbacks):
            speech.output(_("Could not open SDR device."))
            return
        self._cursor.set_pipeline(self._radio.pipeline)
        self._start_btn.SetLabel(_("\u25a0 Stop"))
        status = _("Receiving — {freq}").format(freq=fmt_freq(self._cursor.listening_freq()))
        srv = self._settings.active_rtl_tcp_server()
        if srv is not None:
            status += _(" [Remote: {name}]").format(name=srv.get("name", ""))
        self._statusbar.SetStatusText(status)
        speech.output(_("Radio started."))

    def _stop_radio(self) -> None:
        if self._recording_path:
            self._stop_recording()
        if self._iq_recorder.is_recording:
            self._stop_iq_recording(announce=False)
        self._radio.stop()
        self._cursor.set_pipeline(None)
        self._start_btn.SetLabel(_("\u25b6 Start"))
        self._statusbar.SetStatusText(_("Stopped."))
        speech.output(_("Radio stopped."))

    # ==================================================================
    # DSP pipeline callbacks (dispatched to UI thread)
    # ==================================================================

    def _on_stereo_change(self, stereo: bool) -> None:
        """WFM stereo state changed — refresh the live status bar."""
        if not self or self.IsBeingDeleted():
            return
        self._refresh_status_bar()

    def _on_rds_station(self, name: str) -> None:
        """Called on UI thread when RDS station name changes."""
        if not self or self.IsBeingDeleted():
            return
        speech.output(_("RDS: {name}").format(name=name))

    def _on_spectrum_update(self, spectrum: np.ndarray) -> None:
        """Called on UI thread with updated spectrum data."""
        if not self or self.IsBeingDeleted():
            return
        self._last_spectrum = spectrum

        # Signal strength — also drives the live status bar (throttled ~4 Hz)
        strength = self._audio.signal_db
        s_unit = s_meter(strength)
        self._status_frame = (self._status_frame + 1) % 8
        if self._status_frame == 0:
            self._statusbar.SetStatusText(self._build_status_report())

        # Feed spectrum panel (use live backend sample rate for IQ playback accuracy)
        live_sr = (
            self._radio.sdr.sample_rate
            if self._radio.iq_playback_path
            else self._settings.sample_rate
        )
        self._spectrum_panel.set_data(
            spectrum, self._settings.frequency, live_sr,
        )

        # Feed sonification (zoomed slice so sweep covers only visible range)
        if self._settings.sonification_enabled:
            self._sonification.set_spectrum(self._spectrum_ctrl.zoom_slice(spectrum))

        # Update probe tone with latest spectrum data
        if self._cursor.cursor_active:
            self._sonification.update_probe(self._cursor.cursor_pos)

        # Update spectrum panel accessible name with current range
        start_hz, end_hz = self._spectrum_ctrl.spectrum_range()
        self._spectrum_panel.SetName(
            _("Spectrum {start} to {end}").format(
                start=fmt_freq(int(start_hz)),
                end=fmt_freq(int(end_hz)),
            )
        )

        # Auto-announce strong signals — speak once per threshold crossing
        threshold = self._settings.auto_announce_threshold
        if strength >= threshold and not self._above_threshold:
            self._above_threshold = True
            speech.output(
                _("Signal {s_unit}, {db:.0f} dBFS").format(
                    s_unit=s_unit, db=strength
                )
            )
        elif strength < threshold - 3:
            self._above_threshold = False

    # ==================================================================
    # Volume / Squelch / Mute
    # ==================================================================

    def _on_volume(self, event: wx.CommandEvent) -> None:
        val = event.GetInt() / 100.0
        self._audio.volume = val
        self._settings.volume = val
        speech.output(_("Volume {v} percent").format(v=event.GetInt()))

    def _on_mute(self, event: wx.CommandEvent) -> None:
        muted = self._mute_btn.GetValue()
        self._audio.muted = muted
        self._settings.muted = muted
        speech.output(_("Muted") if muted else _("Unmuted"))

    def _on_squelch(self, event: wx.CommandEvent) -> None:
        val = event.GetInt()
        self._apply_sensitivity(val)

    def _apply_sensitivity(self, val: int) -> None:
        """Set squelch sensitivity and update pipeline + UI."""
        val = max(0, min(10, val))
        self._settings.squelch_sensitivity = val
        self._sq_slider.SetValue(val)
        self._sq_lbl.SetLabel(str(val))
        if self._radio.pipeline is not None:
            self._radio.pipeline.set_squelch_sensitivity(val)
        speech.output(_("Squelch {val}").format(val=val))

    def _adjust_volume(self, delta_pct: int) -> None:
        """Change volume by *delta_pct* percentage points and announce."""
        pct = max(0, min(100, round(self._settings.volume * 100) + delta_pct))
        val = pct / 100.0
        self._audio.volume = val
        self._settings.volume = val
        self._vol_slider.SetValue(pct)
        speech.output(_("Volume {v} percent").format(v=pct))

    def _adjust_gain(self, delta: int) -> None:
        """Step RF gain up/down through valid gains and announce."""
        if not self._radio.running:
            speech.output(_("Radio not running."))
            return
        valid = self._radio.get_valid_gains()
        if not valid:
            speech.output(_("No valid gains."))
            return
        if self._settings.agc_mode:
            self._settings.agc_mode = False
            self._radio._sdr.set_agc_mode(False)
        current = self._settings.gain
        idx = min(range(len(valid)), key=lambda i: abs(valid[i] - current))
        idx = max(0, min(len(valid) - 1, idx + delta))
        new_gain = valid[idx]
        self._settings.gain = new_gain
        self._radio._sdr.set_gain(new_gain)
        speech.output(_("Gain {g} dB").format(g=new_gain))

    def _adjust_squelch(self, delta: int) -> None:
        """Change squelch sensitivity by *delta* and announce."""
        if not self._settings.squelch_enabled:
            return
        self._apply_sensitivity(self._settings.squelch_sensitivity + delta)

    def _set_squelch_enabled(self, enabled: bool) -> None:
        """Enable or disable squelch."""
        self._settings.squelch_enabled = enabled
        self._audio.squelch_enabled = enabled
        self._sq_off_btn.SetValue(not enabled)
        if enabled:
            self._sq_slider.Enable(True)
            self._sq_lbl.SetLabel(str(self._settings.squelch_sensitivity))
            speech.output(_("Squelch on"))
        else:
            self._sq_slider.Enable(False)
            self._sq_lbl.SetLabel(_("Off"))
            speech.output(_("Squelch off"))

    def _on_squelch_off_toggle(self, event: wx.CommandEvent) -> None:
        self._set_squelch_enabled(not event.IsChecked())

    def _toggle_squelch(self) -> None:
        self._set_squelch_enabled(not self._settings.squelch_enabled)

    def _monitor_down(self) -> None:
        """Momentary squelch defeat — hold to listen."""
        if self._monitor_active:
            return
        self._monitor_active = True
        self._audio.squelch_enabled = False
        speech.output(_("Monitor"))
        # Poll as backup in case key-up event is lost
        if not hasattr(self, "_monitor_timer"):
            self._monitor_timer = wx.Timer(self)
            self.Bind(wx.EVT_TIMER, lambda e: self._poll_monitor_key(), self._monitor_timer)
        self._monitor_timer.Start(100)  # check every 100ms

    def _monitor_up(self) -> None:
        """Release monitor — restore squelch."""
        if not self._monitor_active:
            return
        self._monitor_active = False
        self._audio.squelch_enabled = self._settings.squelch_enabled
        if hasattr(self, "_monitor_timer"):
            self._monitor_timer.Stop()

    # ==================================================================
    # Noise blanker
    # ==================================================================

    def _toggle_noise_blanker(self) -> None:
        self._noise_blanker.enabled = not self._noise_blanker.enabled
        self._settings.noise_blanker_enabled = self._noise_blanker.enabled
        speech.output(
            _("Noise blanker on") if self._noise_blanker.enabled
            else _("Noise blanker off")
        )

    # ==================================================================
    # Sweep control
    # ==================================================================

    def _on_sweep_toggle(self, _event: wx.CommandEvent) -> None:
        self._toggle_sweep()

    def _toggle_sweep(self) -> None:
        if self._sweeping:
            self._sonification.stop()
            self._audio.duck(1.0)
            self._sweeping = False
            self._sweep_btn.SetValue(False)
            self._sweep_btn.SetLabel(_("Start Sweep (Ctrl+F5)"))
            speech.output(_("Continuous sweep stopped."))
        else:
            if self._last_spectrum is None:
                self._sweep_btn.SetValue(False)
                speech.output(_("No spectrum data yet."))
                return
            self._sonification.set_spectrum(
                self._spectrum_ctrl.zoom_slice(self._last_spectrum)
            )
            self._settings.sonification_enabled = True
            self._audio.duck(0.1)
            self._sonification.start_sweep()
            self._sweeping = True
            self._sweep_btn.SetValue(True)
            self._sweep_btn.SetLabel(_("Stop Sweep (Ctrl+F5)"))
            speech.output(_("Continuous sweep started."))

    def _on_sweep_finished(self) -> None:
        """Called from the audio thread when a sweep/snapshot stream ends."""
        wx.CallAfter(self._after_sweep_finished)

    def _after_sweep_finished(self) -> None:
        if not self or self.IsBeingDeleted() or self._sweeping:
            return
        self._audio.duck(1.0)

    # ==================================================================
    # Keyboard shortcuts
    # ==================================================================

    def _on_key(self, event: wx.KeyEvent) -> None:
        from ui import keyboard_handler as kb

        # Only handle shortcuts when the main window itself is active.
        if wx.GetActiveWindow() is not self:
            event.Skip()
            return

        focused = self.FindFocus()
        code = event.GetKeyCode()
        modifiers = event.GetModifiers()

        # Alt+F4 must be processed even when focus is in a text control.
        action = kb.lookup(code, modifiers)
        if action == kb.CLOSE_WINDOW:
            self.Close()
            return

        # Only suppress shortcuts in *editable* text controls (the read-only
        # frequency display must never trap keyboard shortcuts).
        if isinstance(focused, wx.TextCtrl) and focused.IsEditable():
            event.Skip()
            return

        # Layered mode selection (M then a mode letter) consumes the next key.
        if self._mode_pending:
            self._mode_pending = False
            char = chr(code).upper() if 32 <= code < 128 else ""
            if char in MODE_KEYS and modifiers == 0:
                self._set_mode(MODE_KEYS[char])
            else:
                speech.output(_("Modulation selection cancelled."))
            return

        # Global actions (transport, audio, info, mode toggle, recording,
        # menus/dialogs) work on every tab, whatever has focus.
        if action in kb.GLOBAL_ACTIONS:
            self._dispatch_action(action)
            return

        # Let arrow-using controls (dropdowns, sliders, spinners, lists)
        # handle the arrow keys themselves.
        if code in (wx.WXK_UP, wx.WXK_DOWN, wx.WXK_LEFT, wx.WXK_RIGHT) and isinstance(
            focused, (wx.Choice, wx.ComboBox, wx.Slider, wx.SpinCtrl,
                      wx.SpinCtrlDouble, wx.TreeCtrl, wx.ListCtrl)
        ):
            event.Skip()
            return

        # Per-mode gating: cursor/spectrum/tuning keys are live only in VFO,
        # channel stepping only in Memory.  Anything not allowed for the active
        # tab is released to the focused control (Channels list type-ahead, the
        # form fields, etc.).
        on_vfo = self._notebook.GetSelection() == 0
        allowed = kb.VFO_ACTIONS if on_vfo else kb.CHANNELS_ACTIONS
        if action is None or action not in allowed:
            event.Skip()
            return
        self._dispatch_action(action)

    def _build_dispatch_table(self) -> dict[str, Callable]:
        """Build action-name → handler mapping (called once, cached)."""
        from ui import keyboard_handler as kb
        return {
            # Radio control
            kb.START_STOP:          lambda: self._on_start_stop(None),
            kb.TOGGLE_MUTE:         self._toggle_mute_action,
            kb.TOGGLE_RECORDING:    self._toggle_recording,
            kb.TOGGLE_IQ_RECORDING: self._toggle_iq_recording,
            kb.OPEN_IQ_PLAYBACK:    self._open_iq_playback,
            # Frequency
            kb.ANNOUNCE_LO:         lambda: speech.output(_("LO {freq}").format(freq=fmt_freq(self._settings.frequency))),
            kb.ANNOUNCE_LISTEN:     lambda: speech.output(_("Listening {freq}").format(freq=fmt_freq(self._cursor.listening_freq()))),
            kb.CYCLE_STEP:          lambda: self._cycle_step(+1),
            kb.CYCLE_STEP_BACK:     lambda: self._cycle_step(-1),
            kb.CYCLE_FREQ_UNIT:     self._cycle_freq_unit,
            kb.FREQ_UP:             lambda: self._step_frequency(+1),
            kb.FREQ_DOWN:           lambda: self._step_frequency(-1),
            kb.FREQ_UP_FAST:        lambda: self._step_frequency(+10),
            kb.FREQ_DOWN_FAST:      lambda: self._step_frequency(-10),
            # Dual VFO A/B, Split & Repeater
            kb.SWAP_VFO:            self._swap_vfo,
            kb.COPY_VFO:            self._copy_vfo,
            kb.TOGGLE_SPLIT:        self._toggle_split,
            kb.CYCLE_REPEATER_SHIFT: self._cycle_repeater_shift,
            kb.TOGGLE_REVERSE:      self._toggle_reverse,
            # Audio DSP FX
            kb.TOGGLE_DNR:          self._toggle_dnr,
            kb.CYCLE_NOTCH:         self._cycle_notch,
            kb.CYCLE_AUDIO_AGC:     self._cycle_audio_agc,
            # Mode
            kb.MODE_SELECT_START:   self._start_mode_select,
            # Channel / scene navigation (VFO / MR)
            kb.PAGE_NAV_UP:         lambda: self._page_nav(+1),
            kb.PAGE_NAV_DOWN:       lambda: self._page_nav(-1),
            kb.TOGGLE_VFO_MR:       self._toggle_vfo_mr,
            kb.SCENE_PREV:          lambda: self._cycle_scene(-1),
            kb.SCENE_NEXT:          lambda: self._cycle_scene(+1),
            # Info
            kb.ANNOUNCE_INFO:       self._announce_info,
            kb.ANNOUNCE_SIGNAL:     self._announce_signal,
            # Volume / squelch
            kb.VOLUME_UP:           lambda: self._adjust_volume(+5),
            kb.VOLUME_DOWN:         lambda: self._adjust_volume(-5),
            kb.SQUELCH_UP:          lambda: self._adjust_squelch(+1),
            kb.SQUELCH_DOWN:        lambda: self._adjust_squelch(-1),
            kb.SQUELCH_TOGGLE:      self._toggle_squelch,
            kb.SQUELCH_MONITOR:     self._monitor_down,
            kb.GAIN_UP:             lambda: self._adjust_gain(+1),
            kb.GAIN_DOWN:           lambda: self._adjust_gain(-1),
            # Sonification
            kb.SNAPSHOT:            self._do_snapshot,
            kb.TOGGLE_SWEEP:        self._toggle_sweep,
            # Spectrum
            kb.SPEAK_PEAKS:         lambda: self._spectrum_ctrl.speak_peaks(self._last_spectrum),
            kb.DESCRIBE_SPECTRUM:   lambda: self._spectrum_ctrl.describe_spectrum(sweeping=self._sweeping),
            # Cursor / VFO
            kb.CURSOR_LEFT:         lambda: self._cursor.step_cursor(-1, self._last_spectrum),
            kb.CURSOR_RIGHT:        lambda: self._cursor.step_cursor(+1, self._last_spectrum),
            kb.CURSOR_CTRL_LEFT:    lambda: None,  # handled by cursor timer
            kb.CURSOR_CTRL_RIGHT:   lambda: None,  # handled by cursor timer
            kb.RESET_CURSOR:        self._cursor.reset_cursor,
            kb.SPEAK_CURSOR:        lambda: self._cursor.speak_cursor(self._last_spectrum),
            kb.TUNE_TO_CURSOR:      self._cursor.tune_to_cursor,
            kb.TOGGLE_DEMOD_FOLLOWS: self._toggle_demod_follows,
            # Zoom
            kb.ZOOM_IN:             self._spectrum_ctrl.zoom_in,
            kb.ZOOM_OUT:            self._spectrum_ctrl.zoom_out,
            kb.ZOOM_RESET:          self._spectrum_ctrl.zoom_reset,
            # Dialogs
            kb.OPEN_FREQ_DIALOG:    self._open_freq_dialog,
            kb.OPEN_DEMOD_FREQ_DIALOG: self._open_demod_freq_dialog,
            kb.OPEN_RF_DIALOG:      self._open_rf_dialog,
            kb.OPEN_SPECTRUM_DIALOG: self._open_spectrum_dialog,
            kb.OPEN_SCANNER_DIALOG: self._open_scanner_dialog,
            kb.OPEN_CHANNELS_DIALOG: self._show_channels_tab,
            kb.OPEN_BANDS_DIALOG:   self._open_bands_dialog,
            kb.OPEN_AUDIO_DIALOG:   self._open_audio_dialog,
            kb.OPEN_RTL_TCP_DIALOG: self._open_rtl_tcp_dialog,
            kb.OPEN_RECORDING_DIALOG: self._open_recording_dialog,
            kb.OPEN_GENERAL_DIALOG: self._open_general_dialog,
            kb.OPEN_REPEATER_CAT_DIALOG: self._open_repeater_cat_dialog,
            kb.OPEN_USER_GUIDE:     lambda: self._on_open_user_guide(None),
            kb.OPEN_HELP:           lambda: wx.CallAfter(self._open_shortcuts),
        }

    def _on_key_up(self, event: wx.KeyEvent) -> None:
        """Release the monitor key (squelch defeat)."""
        if self._monitor_active and event.GetKeyCode() in (ord("L"), wx.WXK_F4):
            self._monitor_up()
        event.Skip()

    def _poll_monitor_key(self) -> None:
        """Timer callback: release monitor if the key is no longer held."""
        if not self._monitor_active:
            return
        f4_held = wx.GetKeyState(wx.WXK_F4)
        l_held = wx.GetKeyState(ord("L"))
        if not f4_held and not l_held:
            self._monitor_up()

    def _dispatch_action(self, action: str) -> None:
        """Execute a keyboard action by name."""
        handler = self._action_table.get(action)
        if handler is not None:
            handler()

    def _toggle_mute_action(self) -> None:
        val = not self._mute_btn.GetValue()
        self._mute_btn.SetValue(val)
        self._audio.muted = val
        self._settings.muted = val
        speech.output(_("Muted") if val else _("Unmuted"))

    def _start_mode_select(self) -> None:
        self._mode_pending = True
        speech.output(_("Select modulation."))

    def _do_snapshot(self) -> None:
        if self._last_spectrum is None:
            speech.output(_("No spectrum data yet."))
            return
        self._sonification.set_spectrum(
            self._spectrum_ctrl.zoom_slice(self._last_spectrum)
        )
        self._settings.sonification_enabled = True
        self._audio.duck(0.1)
        self._sonification.snapshot()
        speech.output(_("Sonification snapshot."))

    def _toggle_demod_follows(self) -> None:
        self._settings.demod_follows_cursor = not self._settings.demod_follows_cursor
        state = _("on") if self._settings.demod_follows_cursor else _("off")
        speech.output(_("Demod follows cursor {state}").format(state=state))
        if not self._settings.demod_follows_cursor:
            self._cursor.reset_offset()

    def _build_status_report(self) -> str:
        """Build the live status string shown in the status bar and spoken by I.

        Starts with the operating context (VFO/Memory) so the bar and the I
        report carry the same information.
        """
        parts = [self._context_string()]
        if not self._radio.running:
            return parts[0]
        db = self._audio.signal_db
        pipeline = self._radio.pipeline
        peak_db = pipeline.peak_signal_db if pipeline is not None else db
        if peak_db > db + 1.5:
            parts.append(_("Signal {db:.1f} dBFS, {s_unit}, peak {peak_s}").format(
                db=db, s_unit=s_meter(db), peak_s=s_meter(peak_db)
            ))
        else:
            parts.append(_("Signal {db:.1f} dBFS, {s_unit}").format(
                db=db, s_unit=s_meter(db)
            ))
        demod = pipeline.demodulator if pipeline else None
        if self._settings.mode == "WFM" and demod is not None:
            stereo = getattr(demod, "stereo_detected", False)
            parts.append(_("Stereo") if stereo else _("Mono"))
            rds_name = getattr(demod, "rds_station", "")
            if rds_name:
                parts.append(_("RDS: {name}").format(name=rds_name))
            rds_pty = getattr(demod, "rds_program_type", "")
            if rds_pty:
                parts.append(_(rds_pty))
            rds_rt = getattr(demod, "rds_text", "")
            if rds_rt:
                parts.append(rds_rt)
        if self._settings.mode == "NFM" and demod is not None:
            ctcss = getattr(demod, "ctcss_tone", None)
            if ctcss is not None:
                parts.append(_("CTCSS {tone:.1f} Hz").format(tone=ctcss))
        if self._vfo.has_tx_offset():
            parts.append(_("TX {freq}").format(freq=fmt_freq(self._vfo.tx_frequency())))
        if self._settings.dnr_enabled:
            parts.append(_("DNR"))
        if self._settings.notch_mode != "off":
            notch_lbl = dict(NOTCH_MODE_CHOICES).get(self._settings.notch_mode, self._settings.notch_mode)
            parts.append(_("Notch {mode}").format(mode=_(notch_lbl)))
        if self._settings.audio_agc_mode != "off":
            agc_lbl = dict(AGC_MODE_CHOICES).get(self._settings.audio_agc_mode, self._settings.audio_agc_mode)
            parts.append(_("AGC {mode}").format(mode=_(agc_lbl)))
        if not self._settings.squelch_enabled:
            parts.append(_("Squelch off"))
        else:
            parts.append(
                _("Squelch open") if self._audio._sq_open else _("Squelch closed")
            )
            parts.append(
                _("Sensitivity {s}").format(s=self._settings.squelch_sensitivity)
            )
        if self._audio.muted:
            parts.append(_("Muted"))
        if self._cursor.demod_offset != 0.0:
            parts.append(_("Offset {khz:+.1f} kHz").format(
                khz=self._cursor.demod_offset / 1000.0
            ))
            parts.append(_("Listening {freq}").format(
                freq=fmt_freq(self._cursor.listening_freq())
            ))
        if self._recording_path:
            parts.append(_("REC {filename}").format(
                filename=os.path.basename(self._recording_path)
            ))
        if self._iq_recorder.is_recording:
            parts.append(_("IQ REC {filename}").format(
                filename=os.path.basename(self._iq_recorder.path)
            ))
        if self._radio.iq_playback_path:
            parts.append(_("IQ Playback {filename}").format(
                filename=os.path.basename(self._radio.iq_playback_path)
            ))
        if self._rigctld is not None and self._rigctld.is_running:
            parts.append(_("CAT :{port}").format(port=self._rigctld.port))
        return ", ".join(parts)

    def _refresh_status_bar(self) -> None:
        """Push the live report to the status bar (when running)."""
        if self._radio.running:
            self._statusbar.SetStatusText(self._build_status_report())

    def _announce_info(self) -> None:
        """Speak current signal information (I key) — mirrors the status bar."""
        if not self._radio.running:
            speech.output(_("Radio not running."))
            return
        speech.output(self._build_status_report())

    def _announce_signal(self) -> None:
        """Speak just the signal level and 3 s peak hold (D key)."""
        if not self._radio.running:
            speech.output(_("Radio not running."))
            return
        db = self._audio.signal_db
        pipeline = self._radio.pipeline
        peak_db = pipeline.peak_signal_db if pipeline is not None else db
        if peak_db > db + 1.5:
            speech.output(_("{db:.1f} dBFS, {s_unit}, peak {peak_s}").format(
                db=db, s_unit=s_meter(db), peak_s=s_meter(peak_db)
            ))
        else:
            speech.output(_("{db:.1f} dBFS, {s_unit}").format(
                db=db, s_unit=s_meter(db)
            ))

    # ==================================================================
    # Dual VFO A/B, Split, Repeater Offset, and Audio DSP FX (Phase 2)
    # ==================================================================

    def _refresh_vfo_button(self) -> None:
        """Show active VFO (A/B) plus Split, Repeater shift, or Reverse tag."""
        if not hasattr(self, "_vfo_btn"):
            return
        tags = []
        if self._vfo.split:
            tags.append(_("Split"))
        elif self._vfo.repeater_shift == "minus":
            tags.append("-")
        elif self._vfo.repeater_shift == "plus":
            tags.append("+")
        if self._vfo.reverse:
            tags.append(_("Rev"))
        suffix = f" ({', '.join(tags)})" if tags else ""
        self._vfo_btn.SetLabel(_("VFO {vfo}{suffix}").format(
            vfo=self._vfo.active, suffix=suffix
        ))

    def _retune_to_vfo_rx(self) -> None:
        """Tune hardware and display to VfoController.rx_frequency() without altering stored slot."""
        rx_hz = self._vfo.rx_frequency()
        self._cursor.reset_offset()
        self._settings.frequency = rx_hz
        self._radio.set_frequency(rx_hz)
        self._freq_ctrl.SetValue(fmt_freq(rx_hz))
        self._cursor._update_demod_marker()

    def _apply_vfo_slot(self, slot) -> None:
        """Load a VfoSlot's frequency, mode, and bandwidth into live UI + radio."""
        self._cursor.reset_offset()
        if slot.mode in MODES:
            self._set_mode(slot.mode, announce=False)
        self._set_bandwidth(slot.bandwidth)
        self._settings.frequency = slot.frequency
        self._radio.set_frequency(slot.frequency)
        self._freq_ctrl.SetValue(fmt_freq(slot.frequency))
        self._cursor._update_demod_marker()
        self._refresh_vfo_button()
        self._update_context_anchor()
        self._schedule_save()

    def _swap_vfo(self) -> None:
        """Swap active VFO between A and B (X key)."""
        slot = self._vfo.swap()
        self._apply_vfo_slot(slot)
        speech.output(
            _("VFO {vfo}, {freq}, {mode}").format(
                vfo=self._vfo.active,
                freq=fmt_freq(slot.frequency),
                mode=slot.mode,
            )
        )

    def _copy_vfo(self) -> None:
        """Copy active VFO to inactive VFO (Shift+X / A=B)."""
        dst = self._vfo.copy_active_to_inactive()
        other = "B" if self._vfo.active == "A" else "A"
        self._schedule_save()
        speech.output(
            _("Copied VFO {src} to VFO {dst}, {freq}").format(
                src=self._vfo.active,
                dst=other,
                freq=fmt_freq(dst.frequency),
            )
        )

    def _toggle_split(self) -> None:
        """Toggle Split operation (Shift+P)."""
        was_rev = self._vfo.reverse
        enabled = self._vfo.toggle_split()
        if was_rev and not self._vfo.reverse:
            self._retune_to_vfo_rx()
        self._refresh_vfo_button()
        self._update_context_anchor()
        self._schedule_save()
        if enabled:
            speech.output(
                _("Split on, RX {rx}, TX {tx}").format(
                    rx=fmt_freq(self._vfo.rx_frequency()),
                    tx=fmt_freq(self._vfo.tx_frequency()),
                )
            )
        else:
            speech.output(_("Split off"))

    def _cycle_repeater_shift(self) -> None:
        """Cycle repeater shift: Simplex -> Minus (-) -> Plus (+) (Shift+O)."""
        was_rev = self._vfo.reverse
        shift = self._vfo.cycle_repeater_shift()
        if was_rev and not self._vfo.reverse:
            self._retune_to_vfo_rx()
        self._refresh_vfo_button()
        self._update_context_anchor()
        self._schedule_save()
        if shift == "simplex":
            speech.output(_("Repeater shift Simplex"))
        else:
            speech.output(
                _("Repeater shift {shift}, TX {tx}").format(
                    shift=_(repeater_shift_label(shift)),
                    tx=fmt_freq(self._vfo.tx_frequency()),
                )
            )

    def _toggle_reverse(self) -> None:
        """Toggle Reverse monitoring to listen on TX frequency (Shift+V)."""
        if not self._vfo.has_tx_offset():
            speech.output(_("No split or repeater offset active."))
            return
        rev = self._vfo.toggle_reverse()
        self._retune_to_vfo_rx()
        self._refresh_vfo_button()
        self._update_context_anchor()
        rx_hz = self._vfo.rx_frequency()
        if rev:
            speech.output(_("Reverse on, listening {freq}").format(freq=fmt_freq(rx_hz)))
        else:
            speech.output(_("Reverse off, listening {freq}").format(freq=fmt_freq(rx_hz)))

    def _toggle_dnr(self) -> None:
        """Toggle Spectral Digital Noise Reduction (N key)."""
        self._settings.dnr_enabled = not self._settings.dnr_enabled
        self._radio.apply_audio_fx()
        self._schedule_save()
        speech.output(
            _("DNR on") if self._settings.dnr_enabled else _("DNR off")
        )

    def _cycle_notch(self) -> None:
        """Cycle Audio Notch filter: Off -> Auto -> Manual (Shift+N)."""
        cur = self._settings.notch_mode
        idx = NOTCH_MODES.index(cur) if cur in NOTCH_MODES else 0
        nxt = NOTCH_MODES[(idx + 1) % len(NOTCH_MODES)]
        self._settings.notch_mode = nxt
        self._radio.apply_audio_fx()
        self._schedule_save()
        lbl = _(dict(NOTCH_MODE_CHOICES).get(nxt, nxt))
        if nxt == "manual":
            speech.output(
                _("Notch {mode}, {hz} Hz").format(
                    mode=lbl, hz=self._settings.notch_freq_hz
                )
            )
        else:
            speech.output(_("Notch {mode}").format(mode=lbl))

    def _cycle_audio_agc(self) -> None:
        """Cycle Audio AGC: Off -> Fast -> Medium -> Slow (A key)."""
        cur = self._settings.audio_agc_mode
        idx = AGC_MODES.index(cur) if cur in AGC_MODES else 0
        nxt = AGC_MODES[(idx + 1) % len(AGC_MODES)]
        self._settings.audio_agc_mode = nxt
        self._radio.apply_audio_fx()
        self._schedule_save()
        lbl = _(dict(AGC_MODE_CHOICES).get(nxt, nxt))
        speech.output(_("Audio AGC {mode}").format(mode=lbl))

    # ==================================================================
    # Recording (Audio & Raw IQ) + Offline IQ Playback
    # ==================================================================

    def _toggle_recording(self) -> None:
        """Toggle audio recording on/off (R key)."""
        if self._recording_path:
            self._stop_recording()
        else:
            self._start_recording()

    def _start_recording(self) -> None:
        fmt = self._settings.recording_format
        folder = self._settings.recording_path
        if not folder or not os.path.isdir(folder):
            folder = str(Path.home())
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(folder, f"accessdr_{ts}.{fmt}")
        mode = self._settings.mode
        result = self._audio.start_recording(path=path, fmt=fmt, mode=mode)
        if result:
            self._recording_path = result
            fname = os.path.basename(result)
            speech.output(
                _("Recording started: {filename}").format(filename=fname)
            )
            self._update_recording_status()
        else:
            speech.output(_("Could not start recording."))

    def _stop_recording(self) -> None:
        self._audio.stop_recording()
        if self._recording_path:
            fname = os.path.basename(self._recording_path)
            speech.output(
                _("Recording stopped: {filename}").format(filename=fname)
            )
            self._recording_path = ""
        self._update_recording_status()

    def _update_recording_status(self) -> None:
        """Refresh the status bar (the live report includes the REC segment)."""
        if self._radio.running:
            self._refresh_status_bar()
        else:
            self._statusbar.SetStatusText(
                _("REC {filename}").format(
                    filename=os.path.basename(self._recording_path))
                if self._recording_path else _("Stopped.")
            )

    def _toggle_iq_recording(self) -> None:
        """Toggle raw stereo IQ WAV recording with SigMF metadata (Shift+R)."""
        if self._iq_recorder.is_recording:
            self._stop_iq_recording(announce=True)
            return
        if not self._radio.running or self._radio.pipeline is None:
            speech.output(_("Start the radio first"))
            return
        folder = self._settings.recording_path
        if not folder or not os.path.isdir(folder):
            folder = str(Path.home())
        sr = self._radio.sdr.sample_rate or self._settings.sample_rate
        fname = make_iq_filename(self._settings.frequency, sr)
        path = os.path.join(folder, fname)
        if self._iq_recorder.start(path, sr, self._settings.frequency):
            self._radio.pipeline.iq_tap = self._iq_recorder.write
            speech.output(
                _("IQ recording started: {filename}").format(filename=fname)
            )
            self._refresh_status_bar()
        else:
            speech.output(_("Could not start IQ recording."))

    def _stop_iq_recording(self, announce: bool = True) -> None:
        if self._radio.pipeline is not None:
            self._radio.pipeline.iq_tap = None
        if self._iq_recorder.is_recording:
            path = self._iq_recorder.stop()
            if announce:
                speech.output(
                    _("IQ recording stopped: {filename}").format(
                        filename=os.path.basename(path)
                    )
                )
            self._refresh_status_bar()

    def _open_iq_playback(self) -> None:
        """Open a recorded stereo IQ WAV file and play it through the DSP pipeline (Ctrl+I)."""
        default_dir = (
            self._settings.recording_path
            if self._settings.recording_path and os.path.isdir(self._settings.recording_path)
            else str(Path.home())
        )
        dlg = wx.FileDialog(
            self,
            message=_("Open IQ WAV Recording"),
            defaultDir=default_dir,
            wildcard=_("WAV files (*.wav)|*.wav|All files (*.*)|*.*"),
            style=wx.FD_OPEN | wx.FD_FILE_MUST_EXIST,
        )
        if dlg.ShowModal() != wx.ID_OK:
            dlg.Destroy()
            return
        path = dlg.GetPath()
        dlg.Destroy()

        if self._recording_path:
            self._stop_recording()
        if self._iq_recorder.is_recording:
            self._stop_iq_recording(announce=False)

        callbacks = PipelineCallbacks(
            on_spectrum=lambda s: wx.CallAfter(self._on_spectrum_update, s),
            on_stereo_change=lambda st: wx.CallAfter(self._on_stereo_change, st),
            on_rds_station=lambda n: wx.CallAfter(self._on_rds_station, n),
        )
        info = self._radio.start_iq_playback(path, callbacks)
        if info is None:
            speech.output(_("Could not open IQ recording."))
            return

        if info.get("center_freq_hz"):
            cf = int(info["center_freq_hz"])
            self._vfo.reverse = False
            self._vfo.update_active(frequency=cf)
            self._settings.frequency = cf
            self._freq_ctrl.SetValue(fmt_freq(cf))
            self._refresh_vfo_button()
            self._update_context_anchor()

        self._cursor.set_pipeline(self._radio.pipeline)
        self._start_btn.SetLabel(_("\u25a0 Stop"))
        self._refresh_status_bar()
        speech.output(
            _("Playing IQ recording: {filename}").format(
                filename=os.path.basename(path)
            )
        )

    # ==================================================================
    # Hamlib rigctld CAT server (Phase 2)
    # ==================================================================

    def _sync_rigctld(self, announce: bool = False) -> None:
        """Start, restart, or stop the Hamlib rigctld TCP server per settings."""
        if self._rigctld is not None:
            self._rigctld.stop()
            self._rigctld = None

        if not self._settings.rigctld_enabled:
            if announce:
                speech.output(_("CAT server stopped."))
            self._refresh_status_bar()
            return

        callbacks = RigctldCallbacks(
            get_freq=lambda: int(
                self._cursor.listening_freq()
                if hasattr(self, "_cursor")
                else self._settings.frequency
            ),
            set_freq=lambda hz: wx.CallAfter(self._cat_set_freq, hz),
            get_mode=lambda: (self._settings.mode, int(self._settings.bandwidth)),
            set_mode=lambda mode, bw: wx.CallAfter(self._cat_set_mode, mode, bw),
            get_vfo=lambda: f"VFO{self._vfo.active}",
            set_vfo=lambda vfo: wx.CallAfter(self._cat_set_vfo, vfo),
            get_split=lambda: (
                self._vfo.split,
                "VFOB" if self._vfo.active == "A" else "VFOA",
            ),
            set_split=lambda enabled, _tx_vfo: wx.CallAfter(self._cat_set_split, enabled),
            get_split_freq=lambda: int(self._vfo.tx_frequency()),
            set_split_freq=lambda hz: wx.CallAfter(self._cat_set_split_freq, hz),
            get_strength_db=lambda: float(self._audio.signal_db),
        )
        srv = RigctldServer(
            callbacks,
            host=self._settings.rigctld_host,
            port=self._settings.rigctld_port,
        )
        if srv.start():
            self._rigctld = srv
            if announce:
                speech.output(
                    _("CAT server listening on {host}:{port}").format(
                        host=srv.host, port=srv.port
                    )
                )
        else:
            if announce:
                speech.output(
                    _("Could not start CAT server on {host}:{port}").format(
                        host=self._settings.rigctld_host,
                        port=self._settings.rigctld_port,
                    )
                )
        self._refresh_status_bar()

    def _cat_set_freq(self, hz: int) -> None:
        if not self or self.IsBeingDeleted():
            return
        self._cursor.reset_offset()
        self._tune(int(hz), announce=False)

    def _cat_set_mode(self, mode: str, bw: int) -> None:
        if not self or self.IsBeingDeleted():
            return
        if mode in MODES:
            self._set_mode(mode, announce=False)
        if bw > 0:
            self._set_bandwidth(bw)
        self._schedule_save()

    def _cat_set_vfo(self, vfo: str) -> None:
        if not self or self.IsBeingDeleted():
            return
        slot = self._vfo.select(vfo)
        self._apply_vfo_slot(slot)

    def _cat_set_split(self, enabled: bool) -> None:
        if not self or self.IsBeingDeleted():
            return
        was_rev = self._vfo.reverse
        self._vfo.set_split(enabled)
        if was_rev and not self._vfo.reverse:
            self._retune_to_vfo_rx()
        self._refresh_vfo_button()
        self._update_context_anchor()
        self._schedule_save()

    def _cat_set_split_freq(self, hz: int) -> None:
        if not self or self.IsBeingDeleted():
            return
        self._vfo.set_tx_frequency(hz)
        self._refresh_vfo_button()
        self._update_context_anchor()
        self._schedule_save()

    # ==================================================================
    # Dialog openers
    # ==================================================================

    def _open_or_raise(self, key: str, factory) -> None:
        dlg = self._dialogs.get(key)
        try:
            already_shown = dlg is not None and dlg.IsShown()
        except RuntimeError:
            # Frame was destroyed (user closed it); create a fresh one
            already_shown = False
            dlg = None
        if not already_shown:
            dlg = factory()
            self._dialogs[key] = dlg
            dlg.Show()
        dlg.Raise()
        # Focus the panel inside the frame so Tab traversal works.
        # wx.CallAfter defers until after Show() has finished rendering.
        panel = next((c for c in dlg.GetChildren() if isinstance(c, wx.Panel)), None)
        wx.CallAfter((panel or dlg).SetFocus)

    def _open_rf_dialog(self) -> None:
        from ui.dialogs.rf_dialog import RFDialog
        old_active = self._settings.rtl_tcp_active
        old_device = self._settings.device_index
        valid_gains = self._radio.get_valid_gains() if self._radio.running else []
        dlg = RFDialog(self, self._settings, valid_gains=valid_gains)
        if dlg.ShowModal() == wx.ID_OK:
            backend_changed = (
                self._settings.rtl_tcp_active != old_active
                or self._settings.device_index != old_device
            )
            if backend_changed and self._radio.running:
                self._stop_radio()
                self._start_radio()
                self._update_backend_status()
            else:
                self._on_rf_settings_changed(self._settings)
                self._update_backend_status()
        dlg.Destroy()

    def _open_general_dialog(self) -> None:
        from config.regions import resolve_region
        from ui.dialogs.general_dialog import GeneralDialog
        dlg = GeneralDialog(self, self._settings)
        if dlg.ShowModal() == wx.ID_OK:
            if dlg.apply_regional_plan:
                prev_plan = self._settings.applied_region or None
                new_plan = resolve_region(self._settings.region)
                self._scenes.apply_region(
                    new_plan, previous_region=prev_plan
                )
                self._scenes.save()
                self._channels.apply_region(new_plan)
                self._channels.save()
                self._settings.applied_region = new_plan
                # Keep active scene valid if it was replaced
                cur_scene = self._scenes.by_name(self._opstate.scene.name)
                if cur_scene is None:
                    cur_scene = self._scenes.free_scene()
                self._opstate.set_scene(cur_scene)
                if self._opstate.mode is OpMode.VFO:
                    self._set_mode(cur_scene.mode)
                    self._set_bandwidth(cur_scene.bandwidth)
                    self._apply_mode_overrides(cur_scene)
                    self._apply_sensitivity_override(cur_scene.squelch_sensitivity)
                    clamped, at_edge = self._opstate.clamp(self._settings.frequency)
                    if at_edge and clamped != self._settings.frequency:
                        self._cursor.reset_offset()
                        self._tune(clamped, announce=False)
                self._on_channels_changed()
                self._refresh_band_button()
                self._memory_panel._refresh_maps()
                self._memory_panel._refresh_list()
                self._refresh_bands_dialog()
                self._update_context_anchor()
                self._persist_op_state()
            if dlg.freq_unit_changed:
                self._apply_freq_unit(self._settings.freq_unit, announce=False)
            if dlg.region_changed and self._settings.wfm_deemphasis == "auto":
                self._radio.rebuild_wfm()
            if dlg.language_changed:
                speech.output(
                    _("Language saved. Restart AccessDR to apply the new language.")
                )
            elif dlg.apply_regional_plan:
                speech.output(_("Regional bands and channel maps updated."))
            elif dlg.region_changed:
                speech.output(_("Radio region updated."))
            elif dlg.freq_unit_changed:
                speech.output(
                    _("Display unit {unit}, {freq}").format(
                        unit=_(display_unit_label(self._settings.freq_unit)),
                        freq=fmt_freq(self._cursor.listening_freq()),
                    )
                )
        dlg.Destroy()

    def _open_spectrum_dialog(self) -> None:
        from ui.dialogs.spectrum_dialog import SpectrumDialog
        dlg = SpectrumDialog(self, self._settings, self._sonification)
        if dlg.ShowModal() == wx.ID_OK:
            self._save_settings(self._settings)
            self._spectrum_panel.update_waterfall_settings(self._settings)
        dlg.Destroy()

    def _open_scanner_dialog(self) -> None:
        if not self._radio.running:
            speech.output(_("Start the radio first"))
            return
        from ui.dialogs.scanner_dialog import ScannerDialog
        self._open_or_raise(
            "scanner",
            lambda: ScannerDialog(
                self, self._scanner, self._scenes, self._channels,
                set_mode_cb=self._set_mode,
            ),
        )

    def _show_channels_tab(self) -> None:
        self._notebook.SetSelection(1)          # Channels page
        self._memory_panel.SetFocus()

    def _open_bands_dialog(self) -> None:
        from ui.dialogs.bands_dialog import BandsDialog
        self._open_or_raise(
            "bands",
            lambda: BandsDialog(
                self, self._scenes,
                on_apply=self._on_scene_apply,
                get_current=self._get_current_vfo,
                on_changed=self._on_scenes_changed,
            ),
        )

    def _on_tab_changed(self, event) -> None:  # noqa: ANN001
        """The active tab sets the operating mode (VFO / MR) and focus."""
        sel = self._notebook.GetSelection()
        on_vfo = sel == 0
        self._opstate.mode = OpMode.MR if not on_vfo else OpMode.VFO  # 1 == Channels
        # The spectrum (and its cursor/sweep) only make sense in VFO mode.
        if not on_vfo and self._sweeping:
            self._toggle_sweep()      # stop the sweep we're about to hide
        self._set_vfo_widgets_visible(on_vfo)
        self._update_context_anchor()
        self._persist_op_state()
        page = self._notebook.GetCurrentPage()
        if page is not None:
            page.SetFocus()
        event.Skip()

    def _set_vfo_widgets_visible(self, visible: bool) -> None:
        """Show/hide the VFO-only spectrum panel and sweep button."""
        self._spectrum_panel.Show(visible)
        self._sweep_btn.Show(visible)
        self._main_panel.Layout()

    def _update_context_anchor(self) -> None:
        """Reflect the live operating context in the title bar and status bar.

        VFO:  "<title> — VFO · <scene> · <freq>"
        MR:   "<title> — MR · <map> · CH05 <label>"
        """
        if not hasattr(self, "_statusbar"):
            return
        ctx = self._context_string()
        self.SetTitle("{base} - {ctx}".format(base=self._base_title, ctx=ctx))
        # While running, the live status report owns the bar (refreshed on
        # spectrum frames); only write the bare context when stopped.
        if not self._radio.running:
            self._statusbar.SetStatusText(ctx)

    def _context_string(self) -> str:
        """The operating-context segment (VFO/Memory) used in title and status."""
        st = self._opstate
        if st.mode is OpMode.MR:
            cmap = self._channels.active_map()
            scope = _(cmap.name) if cmap is not None else _("no map")
            ch = st.current_channel()
            if ch is not None:
                return _("Memory, {scope}, channel {n}, {label}").format(
                    scope=scope, n=ch.number, label=ch.label
                )
            return _("Memory, {scope}").format(scope=scope)
        tags = []
        if self._vfo.split:
            tags.append(_("Split"))
        elif self._vfo.repeater_shift == "minus":
            tags.append("-")
        elif self._vfo.repeater_shift == "plus":
            tags.append("+")
        if self._vfo.reverse:
            tags.append(_("Rev"))
        tag_str = f" ({', '.join(tags)})" if tags else ""
        return _("VFO {vfo}{tags}, {scene}, {freq}").format(
            vfo=self._vfo.active,
            tags=tag_str,
            scene=_(st.scene.name),
            freq=fmt_freq(self._settings.frequency),
        )

    def _persist_op_state(self) -> None:
        """Write the operating context to disk now.

        Called whenever the band / mode / channel context changes (and, debounced,
        after tuning) so the last state survives a crash — _on_close only runs on a
        clean exit, which the WinUSB teardown can't always guarantee.
        """
        try:
            live_rev_freq = self._settings.frequency if self._vfo.reverse else None
            self._vfo.sync_to_settings(self._settings)
            self._settings.op_mode = self._opstate.mode.value
            self._settings.active_scene = self._opstate.scene.name
            self._settings.active_channel = self._opstate.channel_index
            self._settings.save()
            if live_rev_freq is not None:
                # Restore live LO frequency while Reverse is active on screen.
                self._settings.frequency = live_rev_freq
            self._channels.save()
        except Exception:   # noqa: BLE001
            logger.exception("failed to persist operating state")

    def _schedule_save(self) -> None:
        """Debounce a settings save ~2 s after the last tune (captures frequency)."""
        try:
            if self._save_later is not None and self._save_later.IsRunning():
                self._save_later.Restart(2000)
            else:
                self._save_later = wx.CallLater(2000, self._persist_op_state)
        except Exception:   # noqa: BLE001
            pass

    def _refresh_band_button(self) -> None:
        """Show the active band on the VFO band button."""
        self._band_btn.SetLabel(_("Band: {name}").format(name=_(self._opstate.scene.name)))

    def _on_band_button(self, _event) -> None:  # noqa: ANN001
        """Pop up a grouped menu to choose the active band."""
        from ui.panels import band_tree
        scenes = self._scenes.get_all()
        groups: dict = {}
        for s in scenes:
            groups.setdefault(s.group or band_tree.UNGROUPED, []).append(s)
        ordered = [g for g in band_tree.group_order() if g in groups]
        ordered += [g for g in groups if g not in ordered]
        menu = wx.Menu()
        self._band_menu_map = {}
        for g in ordered:
            sub = wx.Menu()
            for s in groups[g]:
                item = sub.Append(wx.ID_ANY, band_tree.band_summary(s))
                self._band_menu_map[item.GetId()] = s
            menu.AppendSubMenu(sub, _(g))
        menu.Bind(wx.EVT_MENU, self._on_band_menu_select)
        self._band_btn.PopupMenu(menu)
        menu.Destroy()

    def _on_band_menu_select(self, event) -> None:  # noqa: ANN001
        scene = self._band_menu_map.get(event.GetId())
        if scene is not None:
            self._on_scene_apply(scene)

    def _on_scenes_changed(self) -> None:
        """Refresh the VFO band button after band edits."""
        self._refresh_band_button()

    def _on_scene_apply(self, scene: Scene) -> None:
        """Apply a scene: switch to the VFO tab (-> VFO mode) and load the band."""
        self._opstate.mode = OpMode.VFO
        self._notebook.SetSelection(0)   # VFO tab
        self._apply_scene(scene)

    def _get_current_vfo(self) -> tuple[int, str, int]:
        """Current (frequency, mode, bandwidth) for storing to a channel."""
        return (self._settings.frequency, self._settings.mode, self._settings.bandwidth)

    def _on_channels_changed(self) -> None:
        """Keep the operating state's channel map in sync after edits."""
        active = self._channels.active_map()
        if active is self._opstate.channel_map:
            self._opstate.sync_channel_index()
        else:
            self._opstate.set_channel_map(active)

    def _on_channel_load(self, ch: Channel) -> None:
        """Load a channel from the dialog: enter MR mode and tune to it."""
        cmap = self._channels.active_map()
        self._opstate.set_channel_map(cmap)
        self._opstate.mode = OpMode.MR
        self._opstate.select_channel(ch)
        self._load_channel(ch)

    def _open_audio_dialog(self) -> None:
        from ui.dialogs.audio_dialog import AudioDialog
        dlg = AudioDialog(
            self,
            self._settings,
            self._audio,
            on_fx_changed=self._radio.apply_audio_fx,
        )
        if dlg.ShowModal() == wx.ID_OK:
            self._on_audio_settings_changed(self._settings)
        dlg.Destroy()

    def _open_repeater_cat_dialog(self) -> None:
        from ui.dialogs.repeater_cat_dialog import RepeaterCatDialog
        dlg = RepeaterCatDialog(self, self._settings)
        if dlg.ShowModal() == wx.ID_OK:
            was_rev = self._vfo.reverse
            self._vfo.set_repeater_shift(
                self._settings.repeater_shift,
                self._settings.repeater_offset_hz,
            )
            self._vfo.set_split(self._settings.vfo_split)
            if was_rev and not self._vfo.reverse:
                self._retune_to_vfo_rx()
            self._refresh_vfo_button()
            self._update_context_anchor()
            if dlg.cat_changed:
                self._sync_rigctld(announce=True)
            else:
                speech.output(_("Repeater and CAT settings saved."))
        dlg.Destroy()

    def _open_recording_dialog(self) -> None:
        from ui.dialogs.recording_dialog import RecordingDialog
        dlg = RecordingDialog(self, self._settings)
        dlg.ShowModal()
        dlg.Destroy()

    def _open_rtl_tcp_dialog(self) -> None:
        from ui.dialogs.rtl_tcp_dialog import RtlTcpDialog
        import copy
        old_active = self._settings.rtl_tcp_active
        old_srv = copy.deepcopy(self._settings.active_rtl_tcp_server())
        dlg = RtlTcpDialog(self, self._settings)
        dlg.ShowModal()
        dlg.Destroy()
        # Check if the active server was removed or modified
        new_srv = self._settings.active_rtl_tcp_server()
        if self._radio.running:
            if old_srv != new_srv or self._settings.rtl_tcp_active != old_active:
                self._stop_radio()
                self._start_radio()
        self._update_backend_status()

    def _update_backend_status(self) -> None:
        """Update status bar to reflect current backend mode."""
        srv = self._settings.active_rtl_tcp_server()
        if srv is not None:
            self._statusbar.SetStatusText(
                _("Remote: {name} ({host}:{port})").format(
                    name=srv.get("name", ""),
                    host=srv.get("host", ""),
                    port=srv.get("port", 1234),
                )
            )
        elif not self._radio.running:
            self._statusbar.SetStatusText(_("Ready — no device connected."))

    def _open_shortcuts(self) -> None:
        from ui.dialogs.accessible_help import show_shortcuts
        show_shortcuts(self)

    def _on_open_user_guide(self, _event) -> None:
        # Defer off the menu/key handler: the accessible HTML dialog creates a
        # WebView2 (COM), which faults if built inside an input-synchronous call.
        wx.CallAfter(self._open_user_guide)

    def _open_user_guide(self) -> None:
        from ui.dialogs.accessible_help import show_user_guide
        if not show_user_guide(self):
            speech.output(_("User guide not found. Run 'invoke build-help' first."))

    def _on_open_help(self, _event) -> None:
        # Defer (WebView2 COM input-synchronous guard, like About/User Guide).
        wx.CallAfter(self._open_shortcuts)

    def _on_open_about(self, _event) -> None:
        wx.CallAfter(self._open_about_dialog)

    def _open_about_dialog(self) -> None:
        from ui.dialogs.accessible_help import show_about
        show_about(self)

    # ==================================================================
    # Automatic updates
    # ==================================================================

    def _maybe_check_updates_on_startup(self) -> None:
        """Auto-check for updates — only in the installed (frozen) build."""
        from config.paths import is_frozen
        if is_frozen() and self._settings.auto_check_updates:
            self._check_for_updates(manual=False)

    def _check_for_updates(self, manual: bool) -> None:
        """Query GitHub releases off-thread; show the result on the UI thread."""
        import threading
        from accessdr_version import __version__

        def worker() -> None:
            from core import updater
            try:
                info = updater.check_for_update(__version__)
                wx.CallAfter(self._on_update_result, info, None, manual)
            except Exception as exc:   # noqa: BLE001
                wx.CallAfter(self._on_update_result, None, str(exc), manual)

        threading.Thread(target=worker, daemon=True, name="UpdateCheck").start()

    def _on_update_result(self, info, error, manual: bool) -> None:
        if not self or self.IsBeingDeleted():
            return
        if error is not None:
            if manual:
                wx.MessageBox(
                    _("Could not check for updates:\n{err}").format(err=error),
                    _("Check for Updates"), wx.OK | wx.ICON_INFORMATION, self,
                )
            return
        if info is None:
            if manual:
                wx.MessageBox(
                    _("You are running the latest version of AccessDR."),
                    _("Up to Date"), wx.OK | wx.ICON_INFORMATION, self,
                )
            return
        # On the silent startup check, honour a previously skipped version.
        if not manual and info.version == self._settings.skipped_update_version:
            return

        from accessdr_version import __version__
        from config.paths import is_frozen
        from ui.dialogs.update_dialog import (
            UpdateDialog, download_and_install, RESULT_INSTALL, RESULT_SKIP,
        )
        dlg = UpdateDialog(self, info, __version__)
        result = dlg.ShowModal()
        dlg.Destroy()
        if result == RESULT_SKIP:
            self._settings.skipped_update_version = info.version
            self._settings.save()
        elif result == RESULT_INSTALL:
            if not is_frozen():
                wx.MessageBox(
                    _("Updates can only be installed in the packaged build of "
                      "AccessDR. Download it from the project's releases page."),
                    _("Update"), wx.OK | wx.ICON_INFORMATION, self,
                )
                return
            if download_and_install(self, info):
                self.Close()   # exit so the installer can replace files

    # ==================================================================
    # Callbacks
    # ==================================================================

    def _on_rf_settings_changed(self, settings: Settings) -> None:
        self._settings = settings
        self._noise_blanker.enabled = settings.noise_blanker_enabled
        self._noise_blanker.threshold = settings.noise_blanker_threshold
        if self._radio.apply_rf_settings():
            self._stop_radio()
            self._start_radio()
        # Announce the bandwidth the tuner actually applied (it quantises to
        # discrete steps, so the requested value isn't always honoured).
        if self._radio.running and settings.tuner_bandwidth:
            applied = self._radio.applied_tuner_bandwidth
            if applied:
                speech.output(
                    _("IF bandwidth {bw:.0f} kHz").format(bw=applied / 1000)
                )

    def _on_audio_settings_changed(self, settings: Settings) -> None:
        self._settings = settings
        settings.save()
        self._radio.apply_audio_fx()
        if self._recording_path:
            self._stop_recording()
        self._audio.stop()
        self._audio.device = settings.audio_device
        self._audio.blocksize = settings.audio_buffer_size
        if self._radio.running:
            self._audio.start()
        self._sync_sonification_device()

    def _sync_sonification_device(self) -> None:
        """Ensure sonification uses the same output device as radio audio."""
        from core.audio import resolve_wasapi_device
        name = self._settings.audio_device
        if name:
            self._sonification.set_device(resolve_wasapi_device(name))
        else:
            self._sonification.set_device(None)

    def _save_settings(self, settings: Settings) -> None:
        self._settings = settings
        settings.save()

    def _on_sdr_error(self, msg: str) -> None:
        wx.CallAfter(self._handle_sdr_error_ui, msg)

    def _handle_sdr_error_ui(self, msg: str) -> None:
        if not self or self.IsBeingDeleted():
            return
        speech.output(_("SDR error: {msg}").format(msg=msg))
        self._statusbar.SetStatusText(_("Error: {msg}").format(msg=msg))
        # Tear the radio down on the UI thread so we don't keep issuing
        # hardware calls on a device that has gone away (e.g. unplugged).
        self._stop_radio_on_error()

    def _stop_radio_on_error(self) -> None:
        if self._radio.running:
            self._stop_radio()

    # ==================================================================
    # Shutdown
    # ==================================================================

    def _on_exit(self, _event) -> None:
        self.Close()

    def _on_close(self, event: wx.CloseEvent) -> None:
        if self._save_later is not None:
            try:
                self._save_later.Stop()
            except Exception:   # noqa: BLE001
                pass
        if hasattr(self, "_monitor_timer"):
            try:
                self._monitor_timer.Stop()
            except Exception:   # noqa: BLE001
                pass
        if self._rigctld is not None:
            try:
                self._rigctld.stop()
            except Exception:   # noqa: BLE001
                pass
            self._rigctld = None
        self._scanner.stop()
        self._cursor.stop()
        self._sonification.stop()
        self._stop_recording()
        self._stop_iq_recording(announce=False)
        self._stop_radio()
        self._vfo.reverse = False
        self._vfo.sync_to_settings(self._settings)
        self._settings.op_mode = self._opstate.mode.value
        self._settings.active_scene = self._opstate.scene.name
        self._settings.active_channel = self._opstate.channel_index
        self._settings.save()
        self._scenes.save()
        self._channels.save()
        for dlg in self._dialogs.values():
            try:
                dlg.Destroy()
            except Exception:   # noqa: BLE001
                pass
        event.Skip()

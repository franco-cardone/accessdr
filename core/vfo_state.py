"""core/vfo_state.py — Dual VFO (A/B), Split operation, and Repeater Offset controller.

Pure logic (no wx) providing transceiver-ready frequency management:

- **VFO A / VFO B**: independent ``(frequency, mode, bandwidth)`` slots with
  instant swap (``A/B``) and copy (``A=B``).
- **Split mode**: receive on the active VFO and target the inactive VFO for TX.
- **Repeater shift**: simplex, minus (``-``), or plus (``+``) with configurable
  offset (e.g. 600 kHz on 2m, 5 MHz on 70cm).
- **Reverse (Rev)**: temporarily swap RX and TX frequencies to monitor a
  repeater's input frequency or split TX frequency.
"""

from __future__ import annotations

import builtins
from dataclasses import dataclass
from typing import Optional

from core.operating_mode import FREQ_FLOOR_HZ

N_ = getattr(builtins, "N_", lambda s: s)

REPEATER_SHIFTS: tuple[str, ...] = ("simplex", "minus", "plus")
REPEATER_SHIFT_CHOICES: list[tuple[str, str]] = [
    ("simplex", N_("Simplex")),
    ("minus",   N_("Minus (-)")),
    ("plus",    N_("Plus (+)")),
]


def repeater_shift_label(shift: str) -> str:
    for code, lbl in REPEATER_SHIFT_CHOICES:
        if code == shift:
            return lbl
    return N_("Simplex")


@dataclass
class VfoSlot:
    """One VFO register (frequency, demod mode, filter bandwidth)."""
    frequency: int
    mode: str
    bandwidth: int


class VfoController:
    """Manages VFO A, VFO B, Split mode, Repeater shift, and Reverse."""

    def __init__(
        self,
        vfo_a: VfoSlot,
        vfo_b: VfoSlot,
        *,
        active: str = "A",
        split: bool = False,
        repeater_shift: str = "simplex",
        repeater_offset_hz: int = 600_000,
    ) -> None:
        self.vfo_a = vfo_a
        self.vfo_b = vfo_b
        self.active: str = "B" if str(active).upper() == "B" else "A"
        self.split: bool = bool(split)
        self.repeater_shift: str = (
            repeater_shift if repeater_shift in REPEATER_SHIFTS else "simplex"
        )
        self.repeater_offset_hz: int = max(0, int(repeater_offset_hz))
        self.reverse: bool = False

    @classmethod
    def from_settings(cls, settings) -> "VfoController":
        active = "B" if getattr(settings, "active_vfo", "A") == "B" else "A"
        cur_slot = VfoSlot(
            frequency=int(settings.frequency),
            mode=str(settings.mode),
            bandwidth=int(settings.bandwidth),
        )
        other_slot = VfoSlot(
            frequency=int(getattr(settings, "vfo_b_frequency", 145_500_000)),
            mode=str(getattr(settings, "vfo_b_mode", "NFM")),
            bandwidth=int(getattr(settings, "vfo_b_bandwidth", 12_500)),
        )
        vfo_a, vfo_b = (cur_slot, other_slot) if active == "A" else (other_slot, cur_slot)
        return cls(
            vfo_a=vfo_a,
            vfo_b=vfo_b,
            active=active,
            split=bool(getattr(settings, "vfo_split", False)),
            repeater_shift=str(getattr(settings, "repeater_shift", "simplex")),
            repeater_offset_hz=int(getattr(settings, "repeater_offset_hz", 600_000)),
        )

    def sync_to_settings(self, settings) -> None:
        """Persist VFO A/B, Split, and Repeater state into *settings*."""
        act = self.active_slot
        inact = self.inactive_slot
        settings.active_vfo = self.active
        settings.frequency = act.frequency
        settings.mode = act.mode
        settings.bandwidth = act.bandwidth
        settings.vfo_b_frequency = inact.frequency
        settings.vfo_b_mode = inact.mode
        settings.vfo_b_bandwidth = inact.bandwidth
        settings.vfo_split = self.split
        settings.repeater_shift = self.repeater_shift
        settings.repeater_offset_hz = self.repeater_offset_hz

    # ------------------------------------------------------------------
    # Slot accessors & updates
    # ------------------------------------------------------------------

    @property
    def active_slot(self) -> VfoSlot:
        return self.vfo_a if self.active == "A" else self.vfo_b

    @property
    def inactive_slot(self) -> VfoSlot:
        return self.vfo_b if self.active == "A" else self.vfo_a

    def update_active(
        self,
        *,
        frequency: Optional[int] = None,
        mode: Optional[str] = None,
        bandwidth: Optional[int] = None,
    ) -> None:
        """Update the active VFO register (ignores temporary Reverse display)."""
        slot = self.active_slot
        if frequency is not None and not self.reverse:
            slot.frequency = int(frequency)
        if mode is not None:
            slot.mode = str(mode)
        if bandwidth is not None:
            slot.bandwidth = int(bandwidth)

    # ------------------------------------------------------------------
    # VFO A/B operations
    # ------------------------------------------------------------------

    def swap(self) -> VfoSlot:
        """Swap active VFO between A and B and clear Reverse."""
        self.reverse = False
        self.active = "B" if self.active == "A" else "A"
        return self.active_slot

    def select(self, vfo_name: str) -> VfoSlot:
        """Select ``'A'`` or ``'B'`` explicitly."""
        target = "B" if str(vfo_name).upper().endswith("B") else "A"
        if target != self.active:
            self.reverse = False
            self.active = target
        return self.active_slot

    def copy_active_to_inactive(self) -> VfoSlot:
        """Copy active VFO's frequency, mode, and bandwidth into the other VFO (A=B)."""
        src = self.active_slot
        dst = self.inactive_slot
        dst.frequency = src.frequency
        dst.mode = src.mode
        dst.bandwidth = src.bandwidth
        return dst

    # ------------------------------------------------------------------
    # Split & Repeater offset
    # ------------------------------------------------------------------

    def toggle_split(self) -> bool:
        self.split = not self.split
        if not self.split and self.repeater_shift == "simplex":
            self.reverse = False
        return self.split

    def set_split(self, enabled: bool) -> bool:
        self.split = bool(enabled)
        if not self.split and self.repeater_shift == "simplex":
            self.reverse = False
        return self.split

    def set_repeater_shift(self, shift: str, offset_hz: Optional[int] = None) -> str:
        if shift in REPEATER_SHIFTS:
            self.repeater_shift = shift
        if offset_hz is not None:
            self.repeater_offset_hz = max(0, int(offset_hz))
        if self.repeater_shift == "simplex" and not self.split:
            self.reverse = False
        return self.repeater_shift

    def cycle_repeater_shift(self) -> str:
        idx = REPEATER_SHIFTS.index(self.repeater_shift)
        nxt = REPEATER_SHIFTS[(idx + 1) % len(REPEATER_SHIFTS)]
        return self.set_repeater_shift(nxt)

    def has_tx_offset(self) -> bool:
        """True when TX frequency differs from RX (Split or +/- repeater shift)."""
        return self.split or (self.repeater_shift != "simplex" and self.repeater_offset_hz > 0)

    def toggle_reverse(self) -> bool:
        """Toggle Reverse monitoring (listen on TX frequency)."""
        if not self.has_tx_offset():
            self.reverse = False
            return False
        self.reverse = not self.reverse
        return self.reverse

    def _base_rx_tx(self) -> tuple[int, int]:
        rx = self.active_slot.frequency
        if self.split:
            tx = self.inactive_slot.frequency
        elif self.repeater_shift == "plus":
            tx = rx + self.repeater_offset_hz
        elif self.repeater_shift == "minus":
            tx = max(FREQ_FLOOR_HZ, rx - self.repeater_offset_hz)
        else:
            tx = rx
        return rx, tx

    def rx_frequency(self) -> int:
        """Effective receive frequency (swapped with TX while Reverse is active)."""
        rx, tx = self._base_rx_tx()
        return tx if self.reverse else rx

    def tx_frequency(self) -> int:
        """Effective transmit frequency (swapped with RX while Reverse is active)."""
        rx, tx = self._base_rx_tx()
        return rx if self.reverse else tx

    def set_tx_frequency(self, freq_hz: int) -> None:
        """Set transmit frequency directly (enables Split if different from RX)."""
        freq_hz = max(FREQ_FLOOR_HZ, int(freq_hz))
        if self.split:
            self.inactive_slot.frequency = freq_hz
        else:
            self.inactive_slot.frequency = freq_hz
            self.split = True

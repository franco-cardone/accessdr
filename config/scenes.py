"""
config/scenes.py — Band scene model and JSON persistence.

A *scene* is a band-exploration preset for VFO mode: a named region of
spectrum with a demodulation setup, but no specific channels.  Loading a
scene configures the radio to roam a band (FM broadcast, air band, …).

The built-in "Free / Full Range" scene has ``freq_start == freq_end == 0``,
meaning *unbounded* — it reproduces classic free-style VFO tuning.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from typing import List, Optional

from config.paths import app_data_dir

SCENES_FILE = os.path.join(app_data_dir(), "scenes.json")

# Name of the built-in unbounded scene (free-style VFO).
FREE_SCENE_NAME = N_("Free / Full Range")

_SCENE_FIELDS = frozenset({
    "name", "freq_start", "freq_end", "mode", "bandwidth", "step",
    "default_freq", "nfm_deviation", "nfm_ctcss_notch", "wfm_deemphasis",
    "wfm_stereo_mode", "wfm_hiblend_enabled", "wfm_rds_enabled",
    "squelch_sensitivity", "group",
})


def _atomic_write_json(path: str, payload) -> None:
    """Write JSON atomically via temp file + os.replace()."""
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".accessdr_", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        raise


@dataclass
class Scene:
    name: str
    freq_start: int = 0              # Hz; 0,0 == unbounded (free tuning)
    freq_end: int = 0               # Hz
    mode: str = "WFM"
    bandwidth: int = 200_000        # Hz
    step: int = 0                   # Hz; 0 == follow the user's tuning step
    default_freq: Optional[int] = None  # where to land on load; None = band start
    # Optional demod overrides — None leaves the global setting untouched.
    # Attribute names match config.mode_params / Settings.
    nfm_deviation: Optional[int] = None
    nfm_ctcss_notch: Optional[bool] = None
    wfm_deemphasis: Optional[str] = None
    wfm_stereo_mode: Optional[str] = None
    wfm_hiblend_enabled: Optional[bool] = None
    wfm_rds_enabled: Optional[bool] = None
    squelch_sensitivity: Optional[int] = None  # 0–10; None = keep global
    # Service category, used to group bands in the Bands tree.
    group: str = ""

    @property
    def unbounded(self) -> bool:
        """True when the scene has no band edges (free-style VFO)."""
        return self.freq_start == 0 and self.freq_end == 0

    def landing_freq(self) -> Optional[int]:
        """Frequency to tune to when this scene is loaded."""
        if self.default_freq is not None:
            return self.default_freq
        if not self.unbounded:
            return self.freq_start
        return None

    @classmethod
    def from_dict(cls, data: dict) -> "Scene":
        """Construct a Scene ignoring unknown JSON keys for forward compatibility."""
        filtered = {k: v for k, v in data.items() if k in _SCENE_FIELDS}
        return cls(**filtered)


def default_scenes(region: Optional[str] = None) -> List[Scene]:
    """Ship a default band plan: the free scene plus one scene per known band.

    When *region* is ``None``, uses the base ``config.bands.BANDS`` table
    (preserving full backward compatibility).  When *region* is provided
    (e.g. ``"auto"``, ``"itu2_latam"``, ``"itu3_jp"``), builds the band
    plan tailored to that ITU radio region.
    """
    if region is None:
        from config.bands import BANDS
        band_table = BANDS
    else:
        from config.regions import bands_for_region
        band_table = bands_for_region(region)

    scenes: List[Scene] = [Scene(FREE_SCENE_NAME, group="General")]
    for name, entry in band_table.items():
        # entry is (lo, hi, mode, bandwidth, step, group) with an optional
        # trailing dict of per-mode overrides.
        lo, hi, mode, bandwidth, step, group, *rest = entry
        overrides = rest[0] if rest else {}
        scenes.append(Scene(
            name=name,
            freq_start=lo,
            freq_end=hi,
            mode=mode,
            bandwidth=bandwidth,
            step=step,
            default_freq=(lo + hi) // 2,
            group=group,
            **overrides,
        ))
    return scenes


@dataclass
class SceneStore:
    scenes: List[Scene] = field(default_factory=list)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def load(self, path: str = SCENES_FILE, region: Optional[str] = None) -> None:
        """Load scenes from JSON (seeds defaults when file is missing).

        Any newly-shipped default bands not already present (by name) are
        merged in, so app updates add new bands without losing the user's
        own bands or edits.
        """
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if not isinstance(data, list):
                raise TypeError("scenes JSON root must be a list")
            self.scenes = [Scene.from_dict(item) for item in data if isinstance(item, dict)]
            self._merge_new_defaults(region=region)
        except FileNotFoundError:
            self.scenes = default_scenes(region=region)
        except (json.JSONDecodeError, TypeError, KeyError, AttributeError) as exc:
            print(f"[scenes] Could not load {path}: {exc}")
            self.scenes = default_scenes(region=region)

    def _merge_new_defaults(self, region: Optional[str] = None) -> None:
        """Append default bands whose names aren't already in the plan."""
        have = {s.name for s in self.scenes}
        for d in default_scenes(region=region):
            if d.name not in have:
                self.scenes.append(d)

    def apply_region(self, region: str, previous_region: Optional[str] = None) -> None:
        """Replace built-in bands with the plan for *region*, preserving custom bands."""
        from config.regions import all_builtin_band_names, bands_for_region
        if previous_region is not None:
            builtin = set(bands_for_region(previous_region).keys()) | {FREE_SCENE_NAME}
        else:
            builtin = all_builtin_band_names() | {FREE_SCENE_NAME}
        custom = [s for s in self.scenes if s.name not in builtin]
        custom_names = {s.name for s in custom}
        new_defaults = [
            d for d in default_scenes(region=region) if d.name not in custom_names
        ]
        self.scenes = new_defaults + custom

    def save(self, path: str = SCENES_FILE) -> None:
        """Persist scenes to JSON file atomically."""
        _atomic_write_json(path, [asdict(s) for s in self.scenes])

    # ------------------------------------------------------------------
    # Lookup / CRUD helpers
    # ------------------------------------------------------------------

    def add(self, scene: Scene) -> Scene:
        self.scenes.append(scene)
        return scene

    def remove(self, index: int) -> None:
        del self.scenes[index]

    def get_all(self) -> List[Scene]:
        return list(self.scenes)

    def by_name(self, name: str) -> Optional[Scene]:
        for s in self.scenes:
            if s.name == name:
                return s
        return None

    def free_scene(self) -> Scene:
        """Return the free/unbounded scene, creating one if absent."""
        s = self.by_name(FREE_SCENE_NAME)
        if s is None:
            s = Scene(FREE_SCENE_NAME, group="General")
            self.scenes.insert(0, s)
        return s

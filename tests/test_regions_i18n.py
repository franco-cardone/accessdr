"""tests/test_regions_i18n.py — Tests for international radio regions and i18n catalogues."""
from __future__ import annotations

import os
import re
from pathlib import Path

import pytest
from babel.messages.pofile import read_po

from config.channels import Channel, ChannelMapStore, default_maps
from config.locale_utils import detect_deemphasis_tau, detect_region
from config.regions import (
    PROFILES,
    REGION_AUTO,
    bands_for_region,
    get_profile,
    resolve_region,
)
from config.scenes import Scene, SceneStore, default_scenes
from i18n import load_translation, resolve_language_candidates

REPO_ROOT = Path(__file__).resolve().parent.parent
LOCALE_DIR = REPO_ROOT / "locale"


class TestRegionDetection:
    @pytest.mark.parametrize(
        "locale_str,expected",
        [
            ("es_AR", "itu2_latam"),
            ("pt_BR", "itu2_latam"),
            ("es_MX", "itu2_latam"),
            ("es_CL", "itu2_latam"),
            ("es_UY", "itu2_latam"),
            ("en_US", "itu2_na"),
            ("fr_CA", "itu2_na"),
            ("es_ES", "itu1_eu"),
            ("pt_PT", "itu1_eu"),
            ("fr_FR", "itu1_eu"),
            ("de_DE", "itu1_eu"),
            ("en_GB", "itu1_eu"),
            ("ja_JP", "itu3_jp"),
            ("ko_KR", "itu3_kr"),
            ("en_AU", "itu3_apac"),
            ("en_NZ", "itu3_apac"),
            ("zh_CN", "itu3_apac"),
        ],
    )
    def test_detect_region_by_locale(self, locale_str: str, expected: str) -> None:
        assert detect_region(locale_str) == expected

    def test_deemphasis_by_region(self) -> None:
        assert detect_deemphasis_tau(region="itu1_eu") == 50e-6
        assert detect_deemphasis_tau(region="itu2_na") == 75e-6
        assert detect_deemphasis_tau(region="itu2_latam") == 75e-6
        assert detect_deemphasis_tau(region="itu3_apac") == 50e-6
        assert detect_deemphasis_tau(region="itu3_jp") == 50e-6
        assert detect_deemphasis_tau(region="itu3_kr") == 75e-6

    def test_all_profiles_have_valid_bands_and_maps(self) -> None:
        for code in PROFILES:
            prof = get_profile(code)
            assert prof.code == code
            assert prof.fm_start_hz < prof.fm_end_hz
            assert prof.am_step_hz in (9_000, 10_000)
            assert prof.deemphasis_us in (50, 75)

            bands = bands_for_region(code)
            assert "FM Radio" in bands
            assert "AM Radio" in bands
            fm = bands["FM Radio"]
            assert fm[0] == prof.fm_start_hz
            assert fm[1] == prof.fm_end_hz

            maps = default_maps(code)
            assert maps[0].name == "My Channels"
            assert len(maps) >= 2

    def test_japan_fm_band_and_latam_am_step(self) -> None:
        jp_fm = next(b for b in default_scenes("itu3_jp") if b.name == "FM Radio")
        assert jp_fm.freq_start == 76_000_000
        assert jp_fm.freq_end == 95_000_000

        latam_am = next(b for b in default_scenes("itu2_latam") if b.name == "AM Radio")
        assert latam_am.step == 10_000
        assert latam_am.freq_start == 530_000
        assert latam_am.freq_end == 1_710_000

    def test_apply_region_preserves_custom_bands_and_maps(self, tmp_path) -> None:
        scenes_file = str(tmp_path / "scenes.json")
        store = SceneStore()
        store.load(scenes_file, region="itu1_eu")
        custom = Scene("My Local Repeater", 146_000_000, 147_000_000, "NFM", 12_500, 25_000, group="Amateur")
        store.add(custom)
        store.apply_region("itu2_latam")
        assert store.by_name("My Local Repeater") is not None
        am = store.by_name("AM Radio")
        assert am is not None and am.step == 10_000
        assert store.by_name("LW Radio") is None  # EU-only band removed on switch

        maps_file = str(tmp_path / "channels.json")
        mstore = ChannelMapStore()
        mstore.load(maps_file, region="itu1_eu")
        mstore.maps[0].channels.append(Channel(1, "Local FM", 99_900_000, "WFM", 200_000))
        mstore.apply_region("itu2_na")
        assert mstore.maps[0].name == "My Channels"
        assert len(mstore.maps[0].channels) == 1
        map_names = [m.name for m in mstore.maps]
        assert "FRS / GMRS" in map_names
        assert "NOAA Weather" in map_names

    def test_apply_region_preserves_custom_band_matching_other_region(self, tmp_path) -> None:
        scenes_file = str(tmp_path / "scenes.json")
        store = SceneStore()
        store.load(scenes_file, region="itu1_eu")
        # User creates a custom band whose name happens to exist in itu2_na
        custom = Scene("MURS", 151_820_000, 154_600_000, "NFM", 12_500, 12_500, group="Personal")
        store.add(custom)
        store.apply_region("itu1_eu", previous_region="itu1_eu")
        assert store.by_name("MURS") is not None
        store.apply_region("itu2_latam", previous_region="itu1_eu")
        assert store.by_name("MURS") is not None
        assert store.by_name("LW Radio") is None  # itu1_eu built-in removed
        # Switching into itu2_na (which also ships a built-in MURS) must preserve user's custom MURS
        store.apply_region("itu2_na", previous_region="itu2_latam")
        murs_matches = [s for s in store.scenes if s.name == "MURS"]
        assert len(murs_matches) == 1
        assert murs_matches[0].group == "Personal"

    def test_uhf_cb_au_interleaved_channel_plan(self) -> None:
        maps = {m.name: m for m in default_maps("itu3_apac")}
        uhf = maps["UHF CB (AU/NZ)"]
        by_num = {c.number: c.frequency for c in uhf.channels}
        assert len(by_num) == 80
        # Channels 1–40: 25 kHz spacing starting at 476.425 MHz
        assert by_num[1] == 476_425_000
        assert by_num[2] == 476_450_000
        assert by_num[40] == 477_400_000
        # Channels 41–80: interleaved +12.5 kHz above channels 1–40
        assert by_num[41] == 476_437_500
        assert by_num[42] == 476_462_500
        assert by_num[80] == 477_412_500

    def test_language_env_does_not_override_region_detection(self, monkeypatch) -> None:
        monkeypatch.setenv("LANGUAGE", "es:fr:en")
        monkeypatch.setenv("LANG", "en_US.UTF-8")
        monkeypatch.delenv("LC_ALL", raising=False)
        assert detect_region() == "itu2_na"
        # UI translation candidates still preserve the ordered LANGUAGE list
        assert resolve_language_candidates() == ["es", "fr"]

    def test_from_dict_ignores_unknown_fields(self) -> None:
        s = Scene.from_dict({"name": "Test", "freq_start": 1, "freq_end": 2, "future_field": 123})
        assert s.name == "Test"
        c = Channel.from_dict({"number": 1, "label": "Ch1", "frequency": 100_000_000, "future_key": True})
        assert c.label == "Ch1"


class TestI18nCatalogues:
    def test_language_candidate_resolution(self) -> None:
        assert resolve_language_candidates("es_AR") == ["es_AR", "es"]
        assert resolve_language_candidates("pt_BR") == ["pt_BR", "pt", "pt_PT"]
        assert resolve_language_candidates("fr_CA") == ["fr_CA", "fr"]
        assert resolve_language_candidates("en_US") == []

    @pytest.mark.parametrize(
        "lang,sample_src,expected",
        [
            ("es", "Radio started.", "Radio iniciada."),
            ("es_AR", "Language & Region", "Idioma y región"),
            ("pt_PT", "Language & Region", "Idioma e Região"),
            ("pt_BR", "Language & Region", "Idioma e Região"),
            ("fr", "Language & Region", "Langue et Région"),
        ],
    )
    def test_compiled_mo_loads_and_translates(self, lang: str, sample_src: str, expected: str) -> None:
        tr = load_translation(lang, locale_dir=str(LOCALE_DIR))
        assert tr.gettext(sample_src) == expected

    @pytest.mark.parametrize("lang", ["es", "pt_PT", "fr"])
    def test_plural_translation_works(self, lang: str) -> None:
        tr = load_translation(lang, locale_dir=str(LOCALE_DIR))
        singular = tr.ngettext("{count} channel.", "{count} channels.", 1).format(count=1)
        plural = tr.ngettext("{count} channel.", "{count} channels.", 5).format(count=5)
        assert singular != "{count} channel.".format(count=1)
        assert plural != "{count} channels.".format(count=5)
        assert singular != plural

    @pytest.mark.parametrize("lang", ["es", "pt_PT", "fr"])
    def test_po_completeness_and_placeholder_parity(self, lang: str) -> None:
        po_path = LOCALE_DIR / lang / "LC_MESSAGES" / "accessdr.po"
        assert po_path.is_file()
        with open(po_path, "rb") as fh:
            cat = read_po(fh, locale=lang)

        ph_re = re.compile(r"\{[^{}]+\}")
        for msg in cat:
            if not msg.id:
                continue
            assert not msg.fuzzy, f"[{lang}] fuzzy message: {msg.id!r}"
            if msg.pluralizable:
                assert isinstance(msg.string, (tuple, list))
                assert all(msg.string), f"[{lang}] missing plural form: {msg.id!r}"
                src_ph = sorted(ph_re.findall(msg.id[0]))
                for form in msg.string:
                    assert sorted(ph_re.findall(form)) == src_ph
            else:
                assert msg.string, f"[{lang}] untranslated: {msg.id!r}"
                assert sorted(ph_re.findall(msg.string)) == sorted(ph_re.findall(msg.id))

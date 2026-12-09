"""Offline regression tests for lightweight PII-free structured JSON telemetry."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

AGENT_DIR = Path(__file__).resolve().parents[1] / "agent"
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

import telemetry as tm  # noqa: E402
from diagnostics import diagnostic_image  # noqa: E402


class TestDiagnosticUidMask(unittest.TestCase):
    def test_full_frame_masks_only_the_bottom_right_corner(self) -> None:
        for width, height, expected in (
            (1280, 720, [1140, 700, 140, 20]),
            (1280, 800, [1140, 780, 140, 20]),
            (1920, 1200, [1710, 1170, 210, 30]),
            (2560, 1080, [2350, 1050, 210, 30]),
            (1280, 5120, [1140, 5100, 140, 20]),
        ):
            with self.subTest(width=width, height=height):
                frame = np.full((height, width, 3), 255, dtype=np.uint8)
                image, box = diagnostic_image(frame)
                self.assertEqual(box, expected)
                x, y, w, h = expected
                self.assertTrue((image[y:y+h, x:x+w] == 0).all())
                self.assertEqual(np.count_nonzero(image == 0), w * h * 3)
                self.assertTrue((frame == 255).all())

    def test_small_crop_skips_uid_mask(self) -> None:
        card = np.full((80, 160, 3), 255, dtype=np.uint8)
        image, box = diagnostic_image(card, full_frame=False)
        self.assertIsNone(box)
        np.testing.assert_array_equal(image, card)


class TestStructuredTelemetry(unittest.TestCase):
    def test_url_derivation_and_opt_in_gates(self) -> None:
        base_env = {
            "PI_MAAPETIT_COASTAL_SAMPLES": "1",
            "PI_MAAPETIT_DEV_MODE": "0",
            "PI_MAAPETIT_COASTAL_UPLOAD_URL": "https://diagnostics.maanikki.cn/maapetit-diagnostics/coastal-samples/upload",
            "PI_MAAPETIT_TELEMETRY_URL": "",
        }
        with patch.dict(os.environ, base_env, clear=False):
            self.assertEqual(
                tm.resolve_telemetry_url(),
                "https://diagnostics.maanikki.cn/maapetit-diagnostics/telemetry/events",
            )
            self.assertTrue(tm.telemetry_enabled())

        with patch.dict(os.environ, {**base_env, "PI_MAAPETIT_DEV_MODE": "1"}, clear=False):
            self.assertFalse(tm.telemetry_enabled())

        with patch.dict(os.environ, {**base_env, "PI_MAAPETIT_COASTAL_SAMPLES": "0"}, clear=False):
            self.assertFalse(tm.telemetry_enabled())

    def test_sanitization_redacts_paths_and_bounds_depth(self) -> None:
        raw = {
            "action": "maapetit.coastal_fishing",
            "bad_path": r"C:\Users\alice\Desktop\secret.png",
            "unc_path": r"\\server\share\file",
            "long_str": "x" * 120,
            "nan_val": float("nan"),
            "metrics": {"casts": 12, "catches": 9, "ratio": 0.751234},
        }
        clean = tm._sanitize_value(raw)
        self.assertEqual(clean["action"], "maapetit.coastal_fishing")
        self.assertEqual(clean["bad_path"], "<redacted>")
        self.assertEqual(clean["unc_path"], "<redacted>")
        self.assertEqual(len(clean["long_str"]), 64)
        self.assertNotIn("nan_val", clean)
        self.assertEqual(clean["metrics"]["ratio"], 0.751)

    def test_aspect_classification_and_perf_summary(self) -> None:
        self.assertEqual(tm._classify_aspect(1280, 720), "16:9")
        self.assertEqual(tm._classify_aspect(1152, 720), "16:10")
        self.assertEqual(tm._classify_aspect(1720, 720), "21:9+")
        self.assertEqual(tm._classify_aspect(960, 720), "4:3")

        # get_perf_summary reads process-wide ring buffers; earlier tests that
        # exercise the real capture path leave near-zero samples behind, which
        # can drag the median to 0.0. Clear them so this assertion does not
        # depend on test execution order.
        with tm._PERF_LOCK:
            tm._CAPTURE_MS.clear()
            tm._OCR_MS.clear()

        for ms in (12.0, 15.0, 18.0, 22.0, 40.0):
            tm.record_perf_sample("capture", ms, frame_wh=(1280, 720))
        tm.record_perf_sample("ocr", 85.0)
        perf = tm.get_perf_summary()
        self.assertEqual(perf["frame_wh"], [1280, 720])
        self.assertEqual(perf["aspect"], "16:9")
        self.assertGreater(perf["capture_ms_p50"], 0.0)
        self.assertGreaterEqual(perf["capture_ms_p95"], perf["capture_ms_p50"])
        self.assertGreater(perf["ocr_ms_p50"], 0.0)

    def test_telemetry_scope_and_daily_quota_env_once(self) -> None:
        with tm.telemetry_scope() as bag:
            tm.record_task_metrics(casts=5, catches=4, empty=None)
            self.assertEqual(bag, {"casts": 5, "catches": 4})

        posted: list[tuple[str, bytes]] = []

        def _fake_post(url, body, version, client_id):
            posted.append((url, body))

        class _SyncThread:
            def __init__(self, target, args=(), **_kw):
                self._target = target
                self._args = args

            def start(self):
                self._target(*self._args)

        env = {
            "PI_MAAPETIT_COASTAL_SAMPLES": "1",
            "PI_MAAPETIT_DEV_MODE": "0",
            "PI_MAAPETIT_COASTAL_UPLOAD_URL": "https://diagnostics.maanikki.cn/maapetit-diagnostics/coastal-samples/upload",
            "PI_MAAPETIT_APP_VERSION": "0.1.12",
        }
        with tempfile.TemporaryDirectory() as td:
            qpath = Path(td) / "telemetry_quota.json"
            with (
                patch.dict(os.environ, env, clear=False),
                patch.object(tm, "_post_event", side_effect=_fake_post),
                patch.object(tm.threading, "Thread", _SyncThread),
                patch.object(tm, "_ENV_SENT_DAY", None),
                patch.object(tm, "collect_environment_metadata", return_value={"hdr": False, "gfx": {"preset": 2, "res": [1920, 1080]}}),
            ):
                self.assertTrue(tm.emit_event("task_summary", {"action": "maapetit.fishing", "outcome": "completed"}, quota_path=qpath))
                self.assertFalse(tm.emit_event("invalid_kind", {"x": 1}, quota_path=qpath))
                self.assertTrue(tm.emit_env_profile_once(quota_path=qpath))
                # Second call same day must be skipped.
                self.assertFalse(tm.emit_env_profile_once(quota_path=qpath))
            self.assertEqual(len(posted), 2)

    def test_bazaar_spot_stats_records_cancels_and_gold_without_breaking_signature(self):
        from collections import Counter
        from types import SimpleNamespace
        import numpy as np
        import action.bazaar_bridge_fishing as bf_mod
        import coastal_vision as cv_mod

        action = bf_mod.BazaarBridgeFishingAction()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture=lambda: frame,
            sleep=lambda _s: None,
            log=lambda *a, **kw: None,
            find_text=lambda *a, **kw: None,
            press_key=lambda *a, **kw: None,
        )
        adapter = SimpleNamespace(check=lambda: None, release=lambda: None)
        coastal = SimpleNamespace(reticle_ready=True)
        fvision = SimpleNamespace(tool_tab_ready=False, is_tool_visible=lambda _f: True)
        detector = SimpleNamespace(detect=lambda _f: None)
        food_v = SimpleNamespace(ready=False)
        sampler = SimpleNamespace(
            maybe_capture_lighting_shift=lambda _f: None,
            submit=lambda *a, **kw: None,
        )
        fish1 = cv_mod.FishShadow(
            cx=640.0,
            cy=260.0,
            area_px=600,
            peak_contrast=24.0,
            box=(620, 240, 40, 40),
            dist_to_player=140.0,
            is_gold=False,
            source="primary",
        )
        fish2 = cv_mod.FishShadow(
            cx=520.0,
            cy=260.0,
            area_px=600,
            peak_contrast=24.0,
            box=(500, 240, 40, 40),
            dist_to_player=160.0,
            is_gold=True,
            source="gold",
        )
        aim_seq = iter([
            cv_mod.AimResult("cancelled", frame, cancel_reason="no_reticle"),
            cv_mod.AimResult("hit_cast", frame, drop_xy=(520, 260)),
        ])
        fish_calls = iter([[fish1], [fish2], []])
        stats: Counter[str] = Counter()
        with (
            patch.object(bf_mod, "detect_bazaar_canal_fish", side_effect=lambda *a, **kw: next(fish_calls, [])),
            patch.object(bf_mod, "aim_and_cast_reticle", side_effect=lambda *a, **kw: next(aim_seq)),
            patch.object(action, "_finish_cast_and_reel", return_value=("caught", 0)),
            patch.object(action, "_pitch_to_top_down", return_value=None),
            patch.object(action, "_ensure_stamina", return_value=(True, 0, frame)),
        ):
            status, c_add, cast_add, eat_add = action._fish_current_spot(
                rt,
                adapter,
                coastal,
                fvision,
                detector,
                food_v,
                sampler,
                side="north",
                spot_label="测试点位",
                max_catches=10,
                catches=0,
                casts=0,
                bite_timeout=10.0,
                reel_timeout=10.0,
                auto_eat=False,
                record_harvest=False,
                avoid_competition=False,
                harvest_counts=Counter(),
                stats=stats,
            )
        self.assertEqual((status, c_add, cast_add, eat_add), ("done", 1, 1, 0))
        self.assertEqual(stats["aim_cancels"], 1)
        self.assertEqual(stats["cancel:no_reticle"], 1)
        self.assertEqual(stats["gold_catches"], 1)

    def test_silent_helper_actions_never_emit_task_summary(self):
        import registration as reg_mod

        for helper_action in (
            "LogMessageAction",
            "InspectUIAction",
            "PressConfiguredKeyAction",
            "maapetit.daily_config",
            "maapetit.feature_settings",
            "maapetit.game_key",
        ):
            self.assertIn(helper_action, reg_mod._TELEMETRY_SILENT_ACTIONS)
        self.assertNotIn("maapetit.coastal_fishing", reg_mod._TELEMETRY_SILENT_ACTIONS)
        self.assertNotIn("maapetit.bazaar_bridge_fishing", reg_mod._TELEMETRY_SILENT_ACTIONS)
        self.assertNotIn("maapetit.fishing", reg_mod._TELEMETRY_SILENT_ACTIONS)

    def test_navigation_errors_after_stop_count_as_stopped(self) -> None:
        from types import SimpleNamespace

        from navigation.models import GameWindowClosed, NavigationError
        import registration as reg_mod

        def outcome_of(error: Exception, *, stopping: bool) -> tuple[str, bool]:
            token = reg_mod._LOCAL_REGISTRATION.set(True)
            try:
                @reg_mod.agent_action("test.stop_outcome")
                class Probe:
                    def run(self, _context, _argv):
                        raise error
            finally:
                reg_mod._LOCAL_REGISTRATION.reset(token)
                reg_mod._ACTION_TYPES.pop("test.stop_outcome", None)

            tasker = SimpleNamespace(stopping=stopping, controller=None)
            context = SimpleNamespace(tasker=tasker, run_task=lambda *_a: None)
            with (
                patch.object(reg_mod, "emit_event") as emit,
                patch.object(reg_mod, "emit_env_profile_once"),
                patch.object(reg_mod.traceback, "print_exc") as print_exc,
                patch("task_control.FailureEvidence.save") as save,
            ):
                self.assertFalse(Probe().run(context, SimpleNamespace(node_name="test")))
            self.assertEqual(print_exc.called, save.called)
            return (emit.call_args.args[1]["outcome"], print_exc.called)

        self.assertEqual(outcome_of(NavigationError("已停止导航。"), stopping=True), ("stopped", False))
        # 未停止时的失败、游戏窗口被关闭和程序错误仍按异常处理。
        self.assertEqual(outcome_of(NavigationError("按键释放失败。"), stopping=False), ("exception", True))
        self.assertEqual(outcome_of(GameWindowClosed("游戏窗口已经关闭。"), stopping=True), ("exception", True))
        self.assertEqual(outcome_of(KeyError("bug"), stopping=True), ("exception", True))

    def test_daily_quotas_reset_on_app_version_change_preserving_client_id(self) -> None:
        import datetime
        import json
        import coastal_samples as cs

        today = datetime.date.today().isoformat()
        legacy_cid = "a1b2c3d4e5f6"

        with tempfile.TemporaryDirectory() as td:
            tq_path = Path(td) / "telemetry_quota.json"
            sq_path = Path(td) / "coastal_sample_quota.json"

            # Legacy v0.1.12 quota files (no "version" key) already exhausted today.
            tq_path.write_text(
                json.dumps({"date": today, "count": tm.DAILY_EVENT_LIMIT, "env_sent": True, "client_id": legacy_cid}),
                encoding="utf-8",
            )
            sq_path.write_text(
                json.dumps({"date": today, "count": cs.DAILY_SAMPLE_LIMIT, "client_id": legacy_cid}),
                encoding="utf-8",
            )

            # Upgrading to 0.1.13 resets both quotas immediately while keeping client_id.
            cid_t = tm._reserve_telemetry_slot(is_env_profile=True, path=tq_path, version="0.1.13")
            cid_s = cs._reserve_daily_slot(path=sq_path, version="0.1.13")
            self.assertEqual(cid_t, legacy_cid)
            self.assertEqual(cid_s, legacy_cid)

            # Same version on the same day keeps counting and enforces env_sent + daily cap.
            self.assertIsNone(tm._reserve_telemetry_slot(is_env_profile=True, path=tq_path, version="0.1.13"))
            for _ in range(tm.DAILY_EVENT_LIMIT - 1):
                self.assertEqual(tm._reserve_telemetry_slot(path=tq_path, version="0.1.13"), legacy_cid)
            self.assertIsNone(tm._reserve_telemetry_slot(path=tq_path, version="0.1.13"))

            for _ in range(cs.DAILY_SAMPLE_LIMIT - 1):
                self.assertEqual(cs._reserve_daily_slot(path=sq_path, version="0.1.13"), legacy_cid)
            self.assertIsNone(cs._reserve_daily_slot(path=sq_path, version="0.1.13"))

            # Upgrading again to 0.1.14 resets both quotas again and still preserves client_id.
            self.assertEqual(tm._reserve_telemetry_slot(is_env_profile=True, path=tq_path, version="0.1.14"), legacy_cid)
            self.assertEqual(cs._reserve_daily_slot(path=sq_path, version="0.1.14"), legacy_cid)

            tq_saved = json.loads(tq_path.read_text(encoding="utf-8"))
            sq_saved = json.loads(sq_path.read_text(encoding="utf-8"))
            self.assertEqual((tq_saved["version"], tq_saved["count"], tq_saved["client_id"]), ("0.1.14", 1, legacy_cid))
            self.assertEqual((sq_saved["version"], sq_saved["count"], sq_saved["client_id"]), ("0.1.14", 1, legacy_cid))

    def test_emit_env_profile_once_reemits_after_version_bump(self) -> None:
        posted: list[str] = []

        def _fake_post(url, body, version, client_id):
            posted.append(version)

        class _SyncThread:
            def __init__(self, target, args=(), **_kw):
                self._target = target
                self._args = args

            def start(self):
                self._target(*self._args)

        base_env = {
            "PI_MAAPETIT_COASTAL_SAMPLES": "1",
            "PI_MAAPETIT_DEV_MODE": "0",
            "PI_MAAPETIT_COASTAL_UPLOAD_URL": "https://diagnostics.maanikki.cn/maapetit-diagnostics/coastal-samples/upload",
        }
        with tempfile.TemporaryDirectory() as td:
            qpath = Path(td) / "telemetry_quota.json"
            with (
                patch.object(tm, "_post_event", side_effect=_fake_post),
                patch.object(tm.threading, "Thread", _SyncThread),
                patch.object(tm, "_ENV_SENT_DAY", None),
                patch.object(tm, "_ENV_SENT_VERSION", None),
                patch.object(tm, "collect_environment_metadata", return_value={"hdr": False}),
            ):
                with patch.dict(os.environ, {**base_env, "PI_MAAPETIT_APP_VERSION": "0.1.12"}, clear=False):
                    self.assertTrue(tm.emit_env_profile_once(quota_path=qpath))
                    self.assertFalse(tm.emit_env_profile_once(quota_path=qpath))
                with patch.dict(os.environ, {**base_env, "PI_MAAPETIT_APP_VERSION": "0.1.13"}, clear=False):
                    self.assertTrue(tm.emit_env_profile_once(quota_path=qpath))
                    self.assertFalse(tm.emit_env_profile_once(quota_path=qpath))
        self.assertEqual(posted, ["0.1.12", "0.1.13"])

    def test_coastal_sample_priority_quota_reserves_high_value_slots(self) -> None:
        import numpy as np
        import coastal_samples as cs

        uploaded: list[tuple[str, dict | None]] = []

        def _fake_upload(url, frame, event, lighting, version, client_id, meta, env_cache):
            uploaded.append((event, meta))

        class _SyncThread:
            def __init__(self, target, args=(), **_kw):
                self._target = target
                self._args = args

            def start(self):
                self._target(*self._args)

        # Bright daytime frame (mean_v ~ 160 -> day_bright).
        day_frame = np.full((720, 1280, 3), (170, 160, 150), dtype=np.uint8)
        env = {
            "PI_MAAPETIT_COASTAL_SAMPLES": "1",
            "PI_MAAPETIT_DEV_MODE": "0",
            "PI_MAAPETIT_COASTAL_UPLOAD_URL": "https://diagnostics.maanikki.cn/maapetit-diagnostics/coastal-samples/upload",
            "PI_MAAPETIT_APP_VERSION": "0.1.17",
        }
        with tempfile.TemporaryDirectory() as td:
            qpath = Path(td) / "coastal_sample_quota.json"
            # Use a fixed midday hour (14:00) so routine daytime events are non-priority.
            real_is_priority = cs._is_priority_sample
            with (
                patch.dict(os.environ, env, clear=False),
                patch.object(cs, "_upload_masked_frame", side_effect=_fake_upload),
                patch.object(cs.threading, "Thread", _SyncThread),
                patch.object(cs, "collect_environment_metadata", return_value={"hdr": False}),
                patch.object(
                    cs,
                    "_is_priority_sample",
                    side_effect=lambda ev, lt, **kw: real_is_priority(ev, lt, hour=14, **kw),
                ),
            ):
                # Fill all routine slots (DAILY_ROUTINE_LIMIT = 4) across runs.
                for i in range(cs.DAILY_ROUTINE_LIMIT):
                    c = cs.CoastalSampleCollector(mode="coastal", quota_path=qpath)
                    self.assertTrue(
                        c.submit(
                            day_frame,
                            "startup_ocean",
                            meta={"frame_kind": "startup", "ai_conf": 0.90},
                        ),
                        f"routine slot {i} should succeed",
                    )

                # Next routine daytime event must be blocked to preserve high-value slots.
                c_routine = cs.CoastalSampleCollector(mode="coastal", quota_path=qpath)
                self.assertFalse(c_routine.submit(day_frame, "startup_ocean", meta={"frame_kind": "startup"}))

                # High-value events must still succeed using the reserved slots (5..DAILY_SAMPLE_LIMIT).
                c_prio = cs.CoastalSampleCollector(mode="coastal", quota_path=qpath)
                self.assertTrue(
                    c_prio.submit(
                        day_frame,
                        "reticle_hit",
                        meta={"frame_kind": "pre_aim", "ai_conf": 0.36, "bite_outcome": "caught"},
                    )
                )
                self.assertTrue(
                    c_prio.submit(
                        day_frame,
                        "reticle_hit",
                        meta={"frame_kind": "reticle_solid", "reticle": {"state": "hit", "xy": [640, 320]}},
                    )
                )
                self.assertTrue(
                    c_prio.submit(
                        day_frame,
                        "turnaround",
                        meta={"sub_event": "pier_bypass_ok", "frame_kind": "patrol"},
                    )
                )
                self.assertTrue(
                    c_prio.submit(
                        day_frame,
                        "lighting_shift",
                        meta={"sub_event": "no_fish_patrol", "frame_kind": "patrol"},
                    )
                )
                # Spot mode (freshwater) is also prioritized automatically.
                c_spot = cs.CoastalSampleCollector(mode="spot", quota_path=qpath)
                self.assertTrue(
                    c_spot.submit(day_frame, "startup_ocean", meta={"sub_event": "spot_startup"})
                )

        self.assertEqual(len(uploaded), cs.DAILY_ROUTINE_LIMIT + 5)
        self.assertTrue(all(ev in cs._VALID_EVENTS for ev, _ in uploaded))
        self.assertEqual(uploaded[-1][1]["mode"], "spot")
        self.assertTrue(uploaded[-1][1]["priority"])

    def test_submit_aim_samples_captures_all_reticle_states_and_metadata(self) -> None:
        import numpy as np
        import coastal_samples as cs
        import coastal_vision as cv_mod

        calls: list[tuple[str, dict | None, bool | None]] = []

        class _RecSampler:
            def submit(self, frame, event, *, meta=None, priority=None):
                self.last_frame = frame
                calls.append((event, meta, priority))
                return True

        sampler = _RecSampler()
        f_pre = np.zeros((720, 1280, 3), dtype=np.uint8)
        f_hit = np.full((720, 1280, 3), 10, dtype=np.uint8)
        f_miss = np.full((720, 1280, 3), 20, dtype=np.uint8)
        f_red = np.full((720, 1280, 3), 30, dtype=np.uint8)
        fish = cv_mod.FishShadow(
            cx=510.0,
            cy=280.0,
            area_px=900,
            peak_contrast=41.2,
            box=(480, 260, 60, 40),
            dist_to_player=190.0,
            is_gold=False,
            source="ai_fish",
        )

        # 1) Solid hit_cast emits both pre_aim and reticle_solid with ai_conf + bite_outcome.
        hit_res = cv_mod.AimResult(
            "hit_cast",
            f_hit,
            drop_xy=(512, 282),
            target_source="ai_fish",
            aim_frame=f_hit,
            ring_diag=(0.82, 4, 210),
        )
        cs.submit_aim_samples(
            sampler,
            hit_res,
            pre_aim_frame=f_pre,
            target=fish,
            bite_outcome="caught",
            extra_meta={"ocean_side": "left"},
        )
        self.assertEqual([c[0] for c in calls], ["reticle_hit", "reticle_hit"])
        self.assertEqual(calls[0][1]["frame_kind"], "pre_aim")
        self.assertAlmostEqual(calls[0][1]["ai_conf"], 0.412, places=3)
        self.assertEqual(calls[0][1]["bite_outcome"], "caught")
        self.assertEqual(calls[1][1]["frame_kind"], "reticle_solid")
        self.assertEqual(calls[1][1]["reticle"]["state"], "hit")
        self.assertEqual(calls[1][1]["reticle"]["xy"], [512, 282])
        self.assertTrue(calls[1][2])

        # 2) Cancelled on_target_miss with dry-land red cancel emits pre_aim + reticle_miss + reticle_red.
        calls.clear()
        miss_res = cv_mod.AimResult(
            "cancelled",
            f_red,
            drop_xy=(510, 280),
            cancel_reason="on_target_miss",
            target_source="ai_fish",
            aim_frame=f_miss,
            miss_frame=f_miss,
            miss_xy=(510, 280),
            red_frame=f_red,
            red_xy=(760, 440),
        )
        cs.submit_aim_samples(sampler, miss_res, pre_aim_frame=f_pre, target=fish)
        self.assertEqual([c[0] for c in calls], ["reticle_miss", "reticle_miss", "reticle_timeout"])
        self.assertEqual([c[1]["frame_kind"] for c in calls], ["pre_aim", "reticle_miss", "reticle_red"])
        self.assertEqual(calls[1][1]["reticle"], {"state": "miss", "xy": [510, 280]})
        self.assertEqual(calls[2][1]["reticle"], {"state": "red", "xy": [760, 440]})

        # 3) Dawn 05:00-08:59 auto-prioritizes routine startup_ocean even in daytime lighting.
        self.assertTrue(cs._is_priority_sample("startup_ocean", "day_bright", hour=6))
        self.assertFalse(cs._is_priority_sample("startup_ocean", "day_bright", hour=14))
        self.assertTrue(cs._is_priority_sample("startup_ocean", "sunset_warm", hour=14))

    def test_upload_metadata_never_clobbers_scene_info(self) -> None:
        import cv2
        import numpy as np
        import coastal_samples as cs

        captured_jpeg: list[bytes] = []

        class _FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self, _n=0):
                return b"ok"

        def _fake_urlopen(req, timeout=0):
            captured_jpeg.append(req.data)
            return _FakeResp()

        frame = np.full((720, 1280, 3), (120, 130, 140), dtype=np.uint8)
        with patch.object(cs.urllib.request, "urlopen", side_effect=_fake_urlopen):
            cs._upload_masked_frame(
                "https://diagnostics.maanikki.cn/maapetit-diagnostics/coastal-samples/upload",
                frame,
                "reticle_hit",
                "day_bright",
                "0.1.17",
                "abcdef123456",
                meta={"mode": "bazaar", "scene": "should_not_overwrite", "ai_conf": 0.41, "bite_outcome": "caught"},
                env_cache={"hdr": False},
            )
        self.assertEqual(len(captured_jpeg), 1)
        parsed = cs.read_sample_metadata(captured_jpeg[0])
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed["mode"], "bazaar")
        self.assertIsInstance(parsed["scene"], dict)
        self.assertEqual(parsed["ai_conf"], 0.41)
        self.assertEqual(parsed["bite_outcome"], "caught")

    def test_catch_toast_rarity_and_gold_mismatch_telemetry_priority(self) -> None:
        import cv2
        import numpy as np
        import coastal_samples as cs
        import coastal_vision as cv_mod
        import fishing_vision as fv_mod

        def _make_badge_frame(bgr: tuple[int, int, int]) -> np.ndarray:
            frame = np.full((720, 1280, 3), (40, 40, 40), dtype=np.uint8)
            cv2.circle(frame, (43, 411), 20, bgr, -1)
            return frame

        r_gold, bgr_gold = fv_mod.classify_catch_toast_rarity(_make_badge_frame((60, 166, 207)))
        r_purple, _ = fv_mod.classify_catch_toast_rarity(_make_badge_frame((165, 133, 159)))
        r_blue, _ = fv_mod.classify_catch_toast_rarity(_make_badge_frame((210, 150, 70)))
        r_green, _ = fv_mod.classify_catch_toast_rarity(_make_badge_frame((90, 175, 85)))
        r_norm, _ = fv_mod.classify_catch_toast_rarity(_make_badge_frame((198, 203, 203)))
        self.assertEqual(r_gold, "gold")
        self.assertEqual(bgr_gold, (60, 166, 207))
        self.assertEqual(r_purple, "purple")
        self.assertEqual(r_blue, "blue")
        self.assertEqual(r_green, "green")
        self.assertEqual(r_norm, "normal")

        calls: list[tuple[str, dict, bool | None]] = []

        class _Recorder:
            def submit(self, frame, event, meta=None, *, priority=None):
                calls.append((event, dict(meta or {}), priority))
                return True

        f_pre = np.zeros((720, 1280, 3), dtype=np.uint8)
        f_aim = np.zeros((720, 1280, 3), dtype=np.uint8)
        gold_target = cv_mod.FishShadow(500.0, 260.0, 820, 72.0, (470, 240, 60, 40), 220.0, True, "ai_gold")
        hit_res = cv_mod.AimResult(
            "hit_cast",
            f_aim,
            (504, 262),
            target_source="ai_gold",
            aim_frame=f_aim,
            ring_diag=(0.95, 2, 190),
            target_is_gold=True,
        )
        # Predicted gold, but actually caught a green/normal fish -> gold_mismatch=True & priority=True on pre_aim!
        cs.submit_aim_samples(
            _Recorder(),
            hit_res,
            pre_aim_frame=f_pre,
            target=gold_target,
            bite_outcome="caught",
            catch_name="沙丁鱼",
            catch_rarity="green",
            catch_badge_bgr=(90, 175, 85),
        )
        pre_call = [c for c in calls if c[1].get("frame_kind") == "pre_aim"][0]
        self.assertEqual(pre_call[1]["catch_name"], "沙丁鱼")
        self.assertEqual(pre_call[1]["catch_rarity"], "green")
        self.assertIs(pre_call[1]["catch_is_rare"], False)
        self.assertIs(pre_call[1]["gold_mismatch"], True)
        self.assertEqual(pre_call[1]["catch_badge_bgr"], [90, 175, 85])
        self.assertTrue(pre_call[2])
        self.assertTrue(cs._is_priority_sample("reticle_hit", "day_bright", meta=pre_call[1], hour=14))

        # Predicted gold and actually caught purple/gold -> no mismatch!
        calls.clear()
        cs.submit_aim_samples(
            _Recorder(),
            hit_res,
            pre_aim_frame=f_pre,
            target=gold_target,
            bite_outcome="caught",
            catch_name="大白鲨",
            catch_rarity="purple",
            catch_badge_bgr=(165, 133, 159),
        )
        pre_ok = [c for c in calls if c[1].get("frame_kind") == "pre_aim"][0]
        self.assertIs(pre_ok[1]["catch_is_rare"], True)
        self.assertNotIn("gold_mismatch", pre_ok[1])
        self.assertIsNone(pre_ok[2])


if __name__ == "__main__":
    unittest.main()

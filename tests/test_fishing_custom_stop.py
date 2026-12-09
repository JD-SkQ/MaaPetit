from __future__ import annotations

from contextlib import ExitStack
import json
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from tests._support import ROOT, ensure_runtime_stubs

ensure_runtime_stubs()
if str(ROOT / "ai") not in sys.path:
    sys.path.insert(0, str(ROOT / "ai"))

import fishing_stop
import fishing_vision as fv_mod
import mcp_server
import task_control
from action import coastal_fishing as cf_mod
from action import fishing as f_mod


class _FakeClock:
    """Deterministic active clock simulating task_time.monotonic() with focus-loss pauses."""

    def __init__(self, start: float = 100.0) -> None:
        self.wall = start
        self.paused = 0.0

    def advance_active(self, seconds: float) -> None:
        self.wall += seconds

    def advance_paused(self, seconds: float) -> None:
        self.wall += seconds
        self.paused += seconds

    def monotonic(self) -> float:
        return self.wall - self.paused


class _FakeAdapter:
    capture_requires_foreground = False
    bindings = {"forward": SimpleNamespace(kind="key", code=87)}

    def __init__(self) -> None:
        self.released = 0
        self.up_calls: list[object] = []
        self.events: list[str] = []

    def check(self) -> None:
        pass

    def wait(self, _seconds: float, *, restore: bool = False) -> None:
        pass

    def release(self) -> None:
        self.released += 1
        self.events.append("release")

    def release_key(self, code: int) -> None:
        self.up_calls.append(code)

    def _down(self, binding) -> None:
        pass

    def _up(self, binding) -> None:
        self.up_calls.append(binding)

    def window_alive(self) -> bool:
        return True

    def foreground(self) -> bool:
        return True

    def capturable(self) -> bool:
        return True


class _FakeRuntime:
    display_profile = f_mod.DisplayProfile.WINDOWED
    capture_vertical_scale = 1.0

    def __init__(
        self,
        adapter: _FakeAdapter,
        *,
        clock: _FakeClock | None = None,
        find_text_fn=None,
    ) -> None:
        self._adapter = adapter
        self.clock = clock
        self._find_text_fn = find_text_fn
        self.stopped = False
        self.logs: list[str] = []
        self.diagnostics: list[tuple[str, str]] = []
        self.controller = SimpleNamespace()
        self._frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    def _foreground_input(self) -> _FakeAdapter:
        return self._adapter

    def capture(self):
        return self._frame

    def sleep(self, seconds: float) -> None:
        if self.clock is not None and seconds > 0:
            self.clock.advance_active(seconds)

    def press_key(self, _key: str, *, post_delay: float = 0.0) -> None:
        if self.clock is not None and post_delay > 0:
            self.clock.advance_active(post_delay)

    def find_text(self, keywords, *, roi=None, frame=None, ignore_case=False):
        if self._find_text_fn is not None:
            return self._find_text_fn(keywords, roi=roi, frame=frame)
        return None

    def log(self, text: str, *, detail: bool = False, ui_text=None, after_stop: bool = False) -> None:
        self.logs.append(text)

    def diagnostic(self, kind: str, msg: str) -> None:
        self.diagnostics.append((kind, msg))


class _FakeStatsTracker:
    fish_rarity: dict[str, str] = {}

    def __init__(self, mode: str, *, record_harvest: bool = True, meta=None) -> None:
        self.mode = mode
        self.record_harvest = record_harvest
        self.new_catches = 0
        self.finished_kwargs: dict | None = None

    def record_catch(self, *args, **kwargs) -> None:
        pass

    def note_catch_rarity(self, *args, **kwargs) -> None:
        pass

    def note_catch_radiant(self, *args, **kwargs) -> None:
        pass

    def sync(self, *args, **kwargs) -> None:
        pass

    def flush(self, *, force: bool = False) -> None:
        pass

    def finish(self, **kwargs) -> None:
        self.finished_kwargs = kwargs


class _FakeSampler:
    def __init__(self, *args, **kwargs) -> None:
        pass

    def submit(self, *args, **kwargs) -> None:
        pass

    def maybe_capture_lighting_shift(self, *args, **kwargs) -> None:
        pass


class _FakeFishingVision:
    bite_ready = True
    tool_tab_ready = True
    rod_action_ready = True

    def __init__(self, *args, bite_fn=None, tool_visible_fn=None, **kwargs) -> None:
        self._bite_fn = bite_fn
        self._tool_visible_fn = tool_visible_fn

    def is_tool_visible(self, frame, *args, **kwargs) -> bool:
        if self._tool_visible_fn is not None:
            return bool(self._tool_visible_fn(frame))
        return False

    def is_fishing_rod_active(self, _frame) -> bool:
        return True

    def detect_bite(self, frame):
        if self._bite_fn is not None:
            return self._bite_fn(frame)
        return SimpleNamespace(scale=1.0, cc_score=0.9, sq_score=0.1)


class _FakeCoastalVision:
    reticle_ready = True


class _FakeFoodVision:
    ready = False


class _FakeDialogueDetector:
    def __init__(self, *args, **kwargs) -> None:
        pass

    def detect(self, _frame):
        return None


class FishingStopPolicyUnitTests(unittest.TestCase):
    def test_parse_legacy_and_custom_policies(self) -> None:
        legacy_spot = fishing_stop.parse_fishing_stop_policy({"max_casts": 50}, mode="spot")
        self.assertFalse(legacy_spot.custom_enabled)
        self.assertTrue(legacy_spot.uses_legacy_cast_cap)
        self.assertEqual(legacy_spot.legacy_max_casts, 50)
        self.assertEqual(legacy_spot.effective_target_catches, 0)

        custom_spot = fishing_stop.parse_fishing_stop_policy(
            {
                "max_casts": 20,
                "custom_stop": True,
                "custom_target_catches": "13",
                "custom_max_duration_minutes": "25",
            },
            mode="spot",
        )
        self.assertTrue(custom_spot.custom_enabled)
        self.assertFalse(custom_spot.uses_legacy_cast_cap)
        self.assertEqual(custom_spot.effective_target_catches, 13)
        self.assertEqual(custom_spot.max_duration_minutes, 25)
        self.assertFalse(custom_spot.is_invalid_custom)

        invalid_custom = fishing_stop.parse_fishing_stop_policy(
            {"custom_stop": True, "custom_target_catches": "", "custom_max_duration_minutes": 0},
            mode="coastal",
        )
        self.assertTrue(invalid_custom.is_invalid_custom)

        bool_rejected = fishing_stop.parse_fishing_stop_policy(
            {"custom_stop": True, "custom_target_catches": True, "custom_max_duration_minutes": False},
            mode="spot",
        )
        self.assertTrue(bool_rejected.is_invalid_custom)

        patrol_only = fishing_stop.parse_fishing_stop_policy(
            {"custom_stop": True, "custom_target_catches": 10, "custom_max_duration_minutes": 5},
            mode="coastal",
            patrol_only=True,
        )
        self.assertFalse(patrol_only.custom_enabled)
        self.assertFalse(patrol_only.is_invalid_custom)
        self.assertEqual(patrol_only.effective_target_catches, 0)

    def test_controller_excludes_focus_loss_pause_and_supports_readonly_elapsed(self) -> None:
        clock = _FakeClock(start=500.0)
        policy = fishing_stop.parse_fishing_stop_policy(
            {"custom_stop": True, "custom_target_catches": 0, "custom_max_duration_minutes": 25},
            mode="spot",
        )
        ctrl = fishing_stop.FishingStopController(policy, now_fn=clock.monotonic)
        ctrl.start()

        # Active 10 minutes
        clock.advance_active(10 * 60)
        self.assertIsNone(ctrl.check(0))

        # Focus-lost pause 5 minutes: must NOT count toward 25-minute limit
        clock.advance_paused(5 * 60)
        self.assertAlmostEqual(ctrl.elapsed_seconds(), 600.0)
        self.assertIsNone(ctrl.check(0))

        # Active another 14m59s -> still running
        clock.advance_active(14 * 60 + 59)
        self.assertIsNone(ctrl.check(0))

        # Active 1 more second -> reaches 25 minutes
        clock.advance_active(1)
        self.assertEqual(ctrl.check(0), "已达到 25 分钟")



class SpotFishingCustomStopTests(unittest.TestCase):
    def _run_spot(
        self,
        params: dict,
        *,
        clock: _FakeClock,
        reel_outcomes: list[str],
        bite_fn=None,
        find_text_fn=None,
        per_reel_active_s: float = 0.0,
        pause_after_reel: dict[int, float] | None = None,
        stop_after_reel: int | None = None,
    ):
        adapter = _FakeAdapter()
        runtime = _FakeRuntime(adapter, clock=clock, find_text_fn=find_text_fn)
        stats_holder: list[_FakeStatsTracker] = []
        retract_calls: list[int] = []
        reel_idx = 0

        def _make_stats(mode, *, record_harvest=True, meta=None):
            st = _FakeStatsTracker(mode, record_harvest=record_harvest, meta=meta)
            stats_holder.append(st)
            return st

        def _fake_run_reel_loop(*args, **kwargs):
            nonlocal reel_idx
            outcome = reel_outcomes[min(reel_idx, len(reel_outcomes) - 1)]
            reel_idx += 1
            if per_reel_active_s > 0:
                clock.advance_active(per_reel_active_s)
            if pause_after_reel and reel_idx in pause_after_reel:
                clock.advance_paused(pause_after_reel[reel_idx])
            if stop_after_reel is not None and reel_idx == stop_after_reel:
                runtime.stopped = True
            return fv_mod.ReelResult(outcome=outcome, red_events=0, used_background=False, catch_toast_frames=(runtime._frame,), toast_detected=False)

        def _fake_retract(*args, **kwargs):
            retract_calls.append(1)
            return True

        fake_task_time = SimpleNamespace(monotonic=clock.monotonic, sleep=lambda s: clock.advance_active(s))

        with (
            patch.object(f_mod, "Runtime", return_value=runtime),
            patch.object(f_mod, "FishingVision", side_effect=lambda *a, **kw: _FakeFishingVision(bite_fn=bite_fn)),
            patch.object(f_mod, "CoastalVision", return_value=_FakeCoastalVision()),
            patch.object(f_mod, "DialogueDetector", return_value=_FakeDialogueDetector()),
            patch.object(f_mod, "FoodVision", return_value=_FakeFoodVision()),
            patch.object(f_mod, "CoastalSampleCollector", return_value=_FakeSampler()),
            patch.object(f_mod, "FishingSessionTracker", side_effect=_make_stats),
            patch.object(f_mod, "run_reel_loop", side_effect=_fake_run_reel_loop),
            patch.object(f_mod, "retract_cast_and_wait", side_effect=_fake_retract),
            patch.object(f_mod, "is_cast_line_active", return_value=False),
            patch.object(f_mod, "_set_left_hold", lambda *_a, **_kw: True),
            patch.object(f_mod, "ensure_fishing_rod_equipped", return_value=True),
            patch.object(f_mod, "task_time", fake_task_time),
            patch.object(fishing_stop, "task_time", fake_task_time),
            patch("telemetry.record_task_metrics", lambda **kw: None),
        ):
            argv = SimpleNamespace(custom_action_param=json.dumps(params), node_name="MaaPetit_Fishing")
            result = f_mod.FishingAction().run(SimpleNamespace(), argv)

        return result, runtime, adapter, stats_holder[0] if stats_holder else None, retract_calls

    def test_spot_catch_limit_wins_over_duration(self) -> None:
        # 20 catches, 30 min -> 20th catch at ~18 min -> stop immediately, no 21st cast
        clock = _FakeClock()
        result, runtime, adapter, stats, _ = self._run_spot(
            {
                "max_casts": 20,
                "auto_aim": False,
                "record_harvest": False,
                "custom_stop": True,
                "custom_target_catches": 20,
                "custom_max_duration_minutes": 30,
            },
            clock=clock,
            reel_outcomes=["caught"],
            per_reel_active_s=53.0,
        )
        self.assertTrue(result)
        self.assertGreaterEqual(adapter.released, 1)
        self.assertEqual(stats.finished_kwargs["casts"], 20)
        self.assertEqual(stats.finished_kwargs["catches"], 20)
        self.assertEqual(stats.finished_kwargs["stop_reason"], "已钓够 20 条")
        self.assertTrue(any("已钓够 20 条" in line for line in runtime.logs))

    def test_spot_duration_wins_over_catch_limit(self) -> None:
        # 20 catches, 30 min -> 12 catches reach 30 min -> stop by duration, log shows 12 catches
        clock = _FakeClock()
        result, runtime, adapter, stats, _ = self._run_spot(
            {
                "max_casts": 20,
                "auto_aim": False,
                "record_harvest": False,
                "custom_stop": True,
                "custom_target_catches": 20,
                "custom_max_duration_minutes": 30,
            },
            clock=clock,
            reel_outcomes=["caught"],
            per_reel_active_s=150.0,  # 12 * 150s = 1800s = 30 min
        )
        self.assertTrue(result)
        self.assertEqual(stats.finished_kwargs["catches"], 12)
        self.assertEqual(stats.finished_kwargs["stop_reason"], "已达到 30 分钟")
        summary_logs = [line for line in runtime.logs if "定点自动钓鱼结束" in line]
        self.assertTrue(any("已达到 30 分钟" in line and "完成收竿 12 次" in line for line in summary_logs))

    def test_spot_catches_only_excludes_empty_casts_and_line_snaps_past_20_casts(self) -> None:
        # Target 13 catches only, with empty casts (bite_timeout) + line snaps + record_harvest=False
        # Total casts exceed 20, must NOT stop at legacy max_casts=20!
        clock = _FakeClock()
        cast_seq = iter(
            ["empty", "snap", "catch"] * 10 + ["catch"] * 10
        )
        current_kind = ["catch"]

        def _bite_fn(_frame):
            kind = next(cast_seq)
            current_kind[0] = kind
            if kind == "empty":
                clock.advance_active(20.0)
                return None
            return SimpleNamespace(scale=1.0, cc_score=0.9, sq_score=0.1)

        def _find_text(keywords, *, roi=None, frame=None):
            if keywords is fv_mod.LINE_SNAP_KEYWORDS and current_kind[0] == "snap":
                return SimpleNamespace(text="鱼线断了")
            return None

        result, runtime, _adapter, stats, _ = self._run_spot(
            {
                "max_casts": 20,
                "auto_aim": False,
                "record_harvest": False,
                "custom_stop": True,
                "custom_target_catches": 13,
                "custom_max_duration_minutes": 0,
            },
            clock=clock,
            reel_outcomes=["caught"],
            bite_fn=_bite_fn,
            find_text_fn=_find_text,
        )
        self.assertTrue(result)
        self.assertEqual(stats.finished_kwargs["catches"], 13)
        self.assertGreater(stats.finished_kwargs["casts"], 20)
        self.assertEqual(stats.finished_kwargs["stop_reason"], "已钓够 13 条")

    def test_spot_duration_only_excludes_focus_loss_pause(self) -> None:
        # 25 min limit: 10 min active + 5 min focus-lost pause -> still runs 15 more active min
        clock = _FakeClock()
        result, _runtime, _adapter, stats, _ = self._run_spot(
            {
                "max_casts": 20,
                "auto_aim": False,
                "record_harvest": False,
                "custom_stop": True,
                "custom_target_catches": 0,
                "custom_max_duration_minutes": 25,
            },
            clock=clock,
            reel_outcomes=["caught"],
            per_reel_active_s=300.0,  # 5 min per catch -> needs 5 catches for 25 active min
            pause_after_reel={2: 300.0},  # 5 min focus-lost pause after 10 min active
        )
        self.assertTrue(result)
        self.assertEqual(stats.finished_kwargs["catches"], 5)
        self.assertEqual(stats.finished_kwargs["stop_reason"], "已达到 25 分钟")

    def test_spot_duration_expires_while_waiting_for_bite_retracts_cleanly(self) -> None:
        clock = _FakeClock()

        def _bite_fn(_frame):
            clock.advance_active(70.0)
            return None

        result, runtime, _adapter, stats, retract_calls = self._run_spot(
            {
                "max_casts": 20,
                "auto_aim": False,
                "record_harvest": False,
                "custom_stop": True,
                "custom_target_catches": 0,
                "custom_max_duration_minutes": 1,
            },
            clock=clock,
            reel_outcomes=["caught"],
            bite_fn=_bite_fn,
        )
        self.assertTrue(result)
        self.assertEqual(len(retract_calls), 1)
        self.assertEqual(stats.finished_kwargs["catches"], 0)
        self.assertEqual(stats.finished_kwargs["timeouts"], 0)
        self.assertEqual(stats.finished_kwargs["stop_reason"], "已达到 1 分钟")
        self.assertEqual(runtime.diagnostics, [])

    def test_spot_legacy_config_and_invalid_custom_stop(self) -> None:
        clock = _FakeClock()
        result, _runtime, _adapter, stats, _ = self._run_spot(
            {"max_casts": 3, "auto_aim": False, "record_harvest": False},
            clock=clock,
            reel_outcomes=["caught"],
        )
        self.assertTrue(result)
        self.assertEqual(stats.finished_kwargs["casts"], 3)
        self.assertEqual(stats.finished_kwargs["catches"], 3)

        # Invalid custom stop (both 0) must fail fast without creating stats or calling clock
        bad_clock = _FakeClock()
        result_bad, runtime_bad, _adapter_bad, stats_bad, _ = self._run_spot(
            {"custom_stop": True, "custom_target_catches": 0, "custom_max_duration_minutes": 0},
            clock=bad_clock,
            reel_outcomes=["caught"],
        )
        self.assertFalse(result_bad)
        self.assertIsNone(stats_bad)
        self.assertTrue(any("未设置有效" in line for line in runtime_bad.logs))


class CoastalFishingCustomStopTests(unittest.TestCase):
    def _run_coastal(
        self,
        params: dict,
        *,
        clock: _FakeClock,
        outcomes: list[str],
        per_outcome_active_s: float = 0.0,
        pause_after_outcome: dict[int, float] | None = None,
    ):
        adapter = _FakeAdapter()
        runtime = _FakeRuntime(adapter, clock=clock)
        stats_holder: list[_FakeStatsTracker] = []
        action = cf_mod.CoastalFishingAction()
        call_idx = 0

        def _make_stats(mode, *, record_harvest=True, meta=None):
            st = _FakeStatsTracker(mode, record_harvest=record_harvest, meta=meta)
            stats_holder.append(st)
            return st

        fish_shadow = SimpleNamespace(
            cx=640.0,
            cy=360.0,
            dist_to_player=200.0,
            area_px=120,
            box=(620, 340, 40, 40),
            source="cv",
            is_gold=False,
            peak_contrast=50.0,
        )

        def _fake_finish_cast_and_reel(*args, **kwargs):
            nonlocal call_idx
            outcome = outcomes[min(call_idx, len(outcomes) - 1)]
            call_idx += 1
            if per_outcome_active_s > 0:
                clock.advance_active(per_outcome_active_s)
            if pause_after_outcome and call_idx in pause_after_outcome:
                clock.advance_paused(pause_after_outcome[call_idx])
            action._last_catch_info = (None, None, None)
            action._last_catch_radiant = False
            action._last_catch_new = False
            return (outcome, None)

        fake_task_time = SimpleNamespace(monotonic=clock.monotonic, sleep=lambda s: clock.advance_active(s))
        fake_aim_res = SimpleNamespace(status="hit_cast", drop_xy=(640, 360), cancel_reason=None, frame=None, rejected_sources=(), target_is_gold=False, target_source="cv", target_box=None, target_conf=None)

        patches = [
            patch.object(cf_mod, "Runtime", return_value=runtime),
            patch.object(cf_mod, "FishingVision", return_value=_FakeFishingVision(tool_visible_fn=lambda _f: True)),
            patch.object(cf_mod, "CoastalVision", return_value=_FakeCoastalVision()),
            patch.object(cf_mod, "DialogueDetector", return_value=_FakeDialogueDetector()),
            patch.object(cf_mod, "FoodVision", return_value=_FakeFoodVision()),
            patch.object(cf_mod, "CoastalSampleCollector", return_value=_FakeSampler()),
            patch.object(cf_mod, "FishingSessionTracker", side_effect=_make_stats),
            patch.object(cf_mod, "ensure_fishing_rod_equipped", return_value=True),
            patch.object(cf_mod, "segment_open_ocean", return_value=np.zeros((720, 1280), dtype=np.uint8)),
            patch.object(cf_mod, "detect_ocean_side", return_value="right"),
            patch.object(cf_mod, "segment_coastal_scene", return_value=(np.pad(np.full((720, 640), 255, dtype=np.uint8), ((0, 0), (640, 0))), None)),
            patch.object(cf_mod, "extend_ocean_with_surf", side_effect=lambda _f, oc, **_kw: oc),
            patch.object(cf_mod, "detect_fish_shadows", return_value=[fish_shadow]),
            patch.object(cf_mod, "select_fish_shadows", side_effect=lambda fishes, **_kw: fishes),
            patch.object(cf_mod, "detect_incoming_call_popup", return_value=None),
            patch.object(cf_mod, "is_idle_hud", return_value=True),
            patch.object(cf_mod, "aim_and_cast_reticle", return_value=fake_aim_res),
            patch.object(cf_mod, "submit_aim_samples", lambda *a, **kw: None),
            patch.object(cf_mod, "relative_camera", lambda *a, **kw: None),
            patch.object(cf_mod, "task_time", fake_task_time),
            patch.object(fishing_stop, "task_time", fake_task_time),
            patch.object(action, "_pitch_to_top_down", lambda *a, **kw: None),
            patch.object(action, "_verify_fish_multi_angle", return_value=(fish_shadow, 0)),
            patch.object(action, "_finish_cast_and_reel", side_effect=_fake_finish_cast_and_reel),
            patch.object(action, "_ensure_stamina", return_value=(True, 0, runtime._frame)),
            patch("telemetry.record_task_metrics", lambda **kw: None),
        ]
        with ExitStack() as stack:
            for ctx in patches:
                stack.enter_context(ctx)
            argv = SimpleNamespace(custom_action_param=json.dumps(params), node_name="MaaPetit_CoastalFishing")
            result = action.run(SimpleNamespace(), argv)

        return result, runtime, adapter, stats_holder[0] if stats_holder else None

    def test_coastal_catch_limit_wins_over_duration(self) -> None:
        clock = _FakeClock()
        result, runtime, adapter, stats = self._run_coastal(
            {
                "max_catches": 0,
                "record_harvest": False,
                "custom_stop": True,
                "custom_target_catches": 20,
                "custom_max_duration_minutes": 30,
            },
            clock=clock,
            outcomes=["caught"],
            per_outcome_active_s=50.0,
        )
        self.assertTrue(result)
        self.assertGreaterEqual(adapter.released, 1)
        self.assertEqual(stats.finished_kwargs["catches"], 20)
        self.assertEqual(stats.finished_kwargs["stop_reason"], "已钓够 20 条")
        self.assertTrue(any("已钓够 20 条" in line for line in runtime.logs))

    def test_coastal_duration_wins_over_catch_limit_and_logs_actual_catches(self) -> None:
        clock = _FakeClock()
        result, runtime, _adapter, stats = self._run_coastal(
            {
                "max_catches": 0,
                "record_harvest": False,
                "custom_stop": True,
                "custom_target_catches": 20,
                "custom_max_duration_minutes": 30,
            },
            clock=clock,
            outcomes=["caught"],
            per_outcome_active_s=150.0,
        )
        self.assertTrue(result)
        self.assertEqual(stats.finished_kwargs["catches"], 12)
        self.assertEqual(stats.finished_kwargs["stop_reason"], "已达到 30 分钟")
        summary_logs = [line for line in runtime.logs if "海岸巡逻自动钓鱼结束" in line]
        self.assertTrue(any("已达到 30 分钟" in line and "完成收竿 12 次" in line for line in summary_logs))

    def test_coastal_catches_only_excludes_misses_and_escapes(self) -> None:
        clock = _FakeClock()
        result, _runtime, _adapter, stats = self._run_coastal(
            {
                "max_catches": 0,
                "record_harvest": False,
                "custom_stop": True,
                "custom_target_catches": 13,
                "custom_max_duration_minutes": 0,
            },
            clock=clock,
            outcomes=["miss", "escaped", "caught"] * 15,
        )
        self.assertTrue(result)
        self.assertEqual(stats.finished_kwargs["catches"], 13)
        self.assertGreater(stats.finished_kwargs["casts"], 20)
        self.assertEqual(stats.finished_kwargs["stop_reason"], "已钓够 13 条")

    def test_coastal_duration_only_excludes_focus_loss_pause(self) -> None:
        clock = _FakeClock()
        result, _runtime, _adapter, stats = self._run_coastal(
            {
                "max_catches": 0,
                "record_harvest": False,
                "custom_stop": True,
                "custom_target_catches": 0,
                "custom_max_duration_minutes": 25,
            },
            clock=clock,
            outcomes=["caught"],
            per_outcome_active_s=300.0,
            pause_after_outcome={2: 300.0},
        )
        self.assertTrue(result)
        self.assertEqual(stats.finished_kwargs["catches"], 5)
        self.assertEqual(stats.finished_kwargs["stop_reason"], "已达到 25 分钟")

    def test_coastal_legacy_max_catches_preserved(self) -> None:
        clock = _FakeClock()
        result, _runtime, _adapter, stats = self._run_coastal(
            {"max_catches": 2, "record_harvest": False},
            clock=clock,
            outcomes=["caught"],
        )
        self.assertTrue(result)
        self.assertEqual(stats.finished_kwargs["catches"], 2)
        self.assertEqual(stats.finished_kwargs["stop_reason"], "已钓够 2 条")


class FishingCustomStopSchemaAndMcpTests(unittest.TestCase):
    def test_only_spot_and_coastal_expose_custom_stop_options(self) -> None:
        data = json.loads((ROOT / "tasks/Fishing.json").read_text(encoding="utf-8"))
        tasks = {t["name"]: t for t in data["task"]}
        self.assertIn("Fishing_CustomStop", tasks["fishing_spot"]["option"])
        self.assertIn("CoastalFishing_CustomStop", tasks["fishing_coastal"]["option"])
        self.assertNotIn("Fishing_CustomStop", tasks["fishing_bazaar_bridge"]["option"])
        self.assertNotIn("CoastalFishing_CustomStop", tasks["fishing_bazaar_bridge"]["option"])
        self.assertFalse(any("CustomStop" in opt for opt in tasks["fishing_bazaar_bridge"]["option"]))

    def test_mcp_checked_value_validates_custom_stop_limits(self) -> None:
        interface = mcp_server.load_interface()
        defn = interface["options"]["Fishing_CustomStopLimits"]
        self.assertEqual(defn.get("min_filled"), 1)
        self.assertTrue(defn.get("min_filled_msg") and not str(defn["min_filled_msg"]).startswith("$"))

        # Single field filled -> valid
        val1 = mcp_server.checked_value(
            "Fishing_CustomStopLimits",
            defn,
            {"target_catches": "13", "max_duration_minutes": ""},
        )
        self.assertEqual(val1, {"type": "input", "values": {"target_catches": "13", "max_duration_minutes": ""}})

        # Both fields filled -> valid
        val2 = mcp_server.checked_value(
            "Fishing_CustomStopLimits",
            defn,
            {"target_catches": "20", "max_duration_minutes": "30"},
        )
        self.assertEqual(val2, {"type": "input", "values": {"target_catches": "20", "max_duration_minutes": "30"}})

        # Both empty -> rejected
        with self.assertRaises(mcp_server.ToolError):
            mcp_server.checked_value(
                "Fishing_CustomStopLimits",
                defn,
                {"target_catches": "", "max_duration_minutes": ""},
            )

        # Invalid positive integer values -> rejected
        for bad in ("0", "-5", "1.5", "abc"):
            with self.assertRaises(mcp_server.ToolError):
                mcp_server.checked_value(
                    "Fishing_CustomStopLimits",
                    defn,
                    {"target_catches": bad, "max_duration_minutes": "30"},
                )

        # Existing required verify input without min_filled (StartGameTimeout) must STILL reject empty string
        start_timeout_def = interface["options"]["StartGameTimeout"]
        with self.assertRaises(mcp_server.ToolError):
            mcp_server.checked_value("StartGameTimeout", start_timeout_def, {"seconds": ""})


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from _support import ROOT, ensure_runtime_stubs

ensure_runtime_stubs()

from daily.runtime import OCRHit
from daily.ui import GameUI
import fishing_vision as fv_mod
from network_recovery import (
    NETWORK_MODAL_ROI,
    NETWORK_RECONNECT_NODE,
    NetworkReconnectConfig,
    NetworkReconnectGuard,
    POPUP_DISMISS_ROI,
    TITLE_BTN_ROI,
    TOP_RIGHT_HUD_ROI,
    CENTER_DIALOG_ROI,
    classify_network_disconnect_hits,
    detect_center_prompt_modal,
    load_network_reconnect_config,
    network_reconnect_override_from_mxu_config,
)


def _synth_network_modal_frame(
    *,
    brightness: float = 1.0,
    vertical_scale: float = 1.0,
    single_button: bool = False,
) -> np.ndarray:
    """Synthesize a 1280x720 frame matching the in-game centered network disconnect modal."""
    frame = np.full((720, 1280, 3), (120, 145, 195), dtype=np.uint8)
    # Ocean & beach background bands
    frame[:220, :] = (210, 165, 95)
    frame[220:, :420] = (155, 165, 105)
    # Modal rounded box (cream body + dark charcoal header + dark bottom button pills)
    frame[168:502, 372:908] = (214, 235, 237)
    frame[168:215, 372:908] = (76, 81, 80)
    # Simulated centered white title text & dark body text
    frame[186:202, 615:665] = (240, 240, 240)
    frame[322:342, 490:790] = (65, 70, 72)
    if single_button:
        frame[429:479, 535:745] = (55, 62, 68)
    else:
        frame[429:479, 423:632] = (55, 62, 68)
        frame[429:479, 647:856] = (55, 62, 68)
    if brightness != 1.0:
        frame = np.clip(frame.astype(np.float32) * brightness, 0, 255).astype(np.uint8)
    if vertical_scale != 1.0:
        M = np.float32([[1.0, 0.0, 0.0], [0.0, vertical_scale, 360.0 * (1.0 - vertical_scale)]])
        frame = cv2.warpAffine(frame, M, (1280, 720), borderMode=cv2.BORDER_REPLICATE)
    return frame


def _make_stub_runtime(
    *,
    frames_fn,
    ocr_map: dict[str, dict[tuple[int, int, int, int], list[OCRHit]]],
    clock: dict[str, float],
    clicks: list[tuple[int, int, bool]],
    logs: list[str],
    diagnostics: list[tuple[str, str]],
    vertical_scale: float = 1.0,
):
    class _StubRuntime:
        stopped = False
        capture_vertical_scale = vertical_scale

        def capture(self):
            return frames_fn()

        def ocr(self, *, roi=(0, 0, 1280, 720), frame=None, **_kwargs):
            key = frame if isinstance(frame, str) else getattr(frame, "_tag", "array")
            return list(ocr_map.get(key, {}).get(tuple(roi), []))

        def find_text(self, patterns, *, roi=(0, 0, 1280, 720), frame=None, **_kwargs):
            pats = [patterns] if isinstance(patterns, str) else list(patterns)
            for hit in self.ocr(roi=roi, frame=frame):
                if any(p in hit.text for p in pats):
                    return hit
            return None

        def click(self, x: int, y: int, *, post_delay: float = 0.0, hold_alt: bool = False) -> bool:
            clicks.append((int(x), int(y), bool(hold_alt)))
            clock["t"] += max(0.0, float(post_delay))
            return True

        def sleep(self, seconds: float) -> None:
            clock["t"] += max(0.0, float(seconds))

        def log(self, text: str, **_kwargs) -> None:
            logs.append(text)

        def diagnostic(self, category: str, reason: str, **_kwargs) -> None:
            diagnostics.append((category, reason))

    return _StubRuntime()


class TestNetworkReconnectConfigAndVisual(unittest.TestCase):
    def test_runtime_option_manifest_and_config_loading(self) -> None:
        manifest = json.loads((ROOT / "options" / "Runtime.json").read_text(encoding="utf-8"))
        pipeline = json.loads((ROOT / "resource" / "pipeline" / "runtime_options.json").read_text(encoding="utf-8"))

        self.assertIn("NetworkReconnect", manifest["global_option"])
        self.assertIn("NetworkReconnect", manifest["setting"][0]["option"])
        opt = manifest["option"]["NetworkReconnect"]
        self.assertEqual(opt["type"], "switch")
        self.assertEqual(opt["default_case"], "Yes")
        yes_case = next(c for c in opt["cases"] if c["name"] == "Yes")
        self.assertEqual(yes_case["option"], ["NetworkReconnectLimits"])

        limits = manifest["option"]["NetworkReconnectLimits"]
        input_names = [item["name"] for item in limits["inputs"]]
        self.assertEqual(input_names, ["max_retries", "max_wait_seconds"])
        self.assertEqual(limits["inputs"][0]["default"], "3")
        self.assertEqual(limits["inputs"][1]["default"], "90")

        node = pipeline[NETWORK_RECONNECT_NODE]["custom_action_param"]
        self.assertEqual(node, {"enabled": True, "max_retries": 3, "max_wait_seconds": 90})

        default_cfg = load_network_reconnect_config(None)
        self.assertTrue(default_cfg.enabled)
        self.assertEqual(default_cfg.max_retries, 3)
        self.assertEqual(default_cfg.max_wait_seconds, 90.0)

        custom_ctx = SimpleNamespace(
            get_node_data=lambda name: (
                {
                    "action": {
                        "param": {
                            "custom_action_param": {
                                "enabled": False,
                                "max_retries": 5,
                                "max_wait_seconds": 120,
                            }
                        }
                    }
                }
                if name == NETWORK_RECONNECT_NODE
                else None
            )
        )
        custom_cfg = load_network_reconnect_config(custom_ctx)
        self.assertFalse(custom_cfg.enabled)
        self.assertEqual(custom_cfg.max_retries, 5)
        self.assertEqual(custom_cfg.max_wait_seconds, 120.0)

        # Verify standalone startup pretask MXU config extraction
        mxu_override = network_reconnect_override_from_mxu_config(
            {
                "globalOptionValues": {
                    "NetworkReconnect": {"type": "switch", "value": False},
                    "NetworkReconnectLimits": {
                        "type": "input",
                        "values": {"max_retries": "6", "max_wait_seconds": "150"},
                    },
                }
            }
        )
        self.assertEqual(mxu_override, {"enabled": False, "max_retries": 6, "max_wait_seconds": 150})

    def test_detect_center_prompt_modal_positive_variants_and_negatives(self) -> None:
        modal = _synth_network_modal_frame()
        self.assertTrue(detect_center_prompt_modal(modal))
        self.assertTrue(detect_center_prompt_modal(_synth_network_modal_frame(brightness=0.75)))
        self.assertTrue(detect_center_prompt_modal(_synth_network_modal_frame(single_button=True)))
        modal_1610 = _synth_network_modal_frame(vertical_scale=0.9)
        self.assertTrue(detect_center_prompt_modal(modal_1610, vertical_scale=0.9))
        self.assertTrue(detect_center_prompt_modal(modal_1610))

        # Negatives: uniform dark, uniform bright, outdoor beach scene, bottom dialogue bubble
        self.assertFalse(detect_center_prompt_modal(np.zeros((720, 1280, 3), dtype=np.uint8)))
        self.assertFalse(detect_center_prompt_modal(np.full((720, 1280, 3), 235, dtype=np.uint8)))
        beach = np.full((720, 1280, 3), (120, 145, 195), dtype=np.uint8)
        beach[:220, :] = (220, 175, 100)
        beach[520:685, 350:938] = (214, 235, 237)
        self.assertFalse(detect_center_prompt_modal(beach))

    def test_classifier_clicks_only_reconnect_and_rejects_exit_modal(self) -> None:
        hits = [
            OCRHit("提示", (610, 180, 60, 28)),
            OCRHit("网络异常，请重新登录(2001/4)", (470, 318, 340, 32)),
            OCRHit("退出游戏", (485, 440, 110, 28)),
            OCRHit("重新连接", (700, 440, 110, 28)),
        ]
        matched = classify_network_disconnect_hits(hits)
        self.assertIsNotNone(matched)
        self.assertEqual(matched.click_xy, (755, 454))

        # Garbled right-button OCR with confirmed network body + left exit pill falls back to right pill
        garbled_hits = [
            OCRHit("提示", (610, 180, 60, 28)),
            OCRHit("网络异常，请重新登录(2001/4)", (470, 318, 340, 32)),
            OCRHit("退出游戏", (485, 440, 110, 28)),
        ]
        matched_fb = classify_network_disconnect_hits(garbled_hits, frame=_synth_network_modal_frame())
        self.assertIsNotNone(matched_fb)
        self.assertGreaterEqual(matched_fb.click_xy[0], 700)

        # Pure exit confirmation modal must NEVER match
        pure_exit = [
            OCRHit("提示", (610, 180, 60, 28)),
            OCRHit("确定退出游戏吗？", (500, 318, 280, 32)),
            OCRHit("取消", (485, 440, 90, 28)),
            OCRHit("退出游戏", (700, 440, 110, 28)),
        ]
        self.assertIsNone(classify_network_disconnect_hits(pure_exit))

        # Payment button "确认支付" must NEVER match generic "确认" fallback
        payment_modal = [
            OCRHit("网络异常导致订单中断", (470, 318, 340, 32)),
            OCRHit("确认支付", (700, 440, 110, 28)),
        ]
        self.assertIsNone(classify_network_disconnect_hits(payment_modal))

        # Right-pill fallback must NEVER click when right pill itself says "离开"
        dual_exit_modal = [
            OCRHit("网络异常，请稍后再试", (470, 318, 340, 32)),
            OCRHit("退出游戏", (485, 440, 110, 28)),
            OCRHit("离开", (700, 440, 110, 28)),
        ]
        self.assertIsNone(classify_network_disconnect_hits(dual_exit_modal, frame=_synth_network_modal_frame()))

        # GameUI._dismiss_exit_dialog must NOT press Esc on a network disconnect modal
        ui_rt = SimpleNamespace(click_box=Mock(), press_key=Mock())
        ui = GameUI(ui_rt)
        self.assertFalse(ui._dismiss_exit_dialog(hits))
        ui_rt.press_key.assert_not_called()

        # GameUI.dismiss_popups must NEVER click "确认续费" or "确认支付"
        pay_rt = SimpleNamespace(
            stopped=False,
            capture=Mock(return_value="pay"),
            ocr=Mock(return_value=[OCRHit("确认续费", (600, 450, 120, 30)), OCRHit("确认支付", (600, 500, 120, 30))]),
            click_box=Mock(),
            click=Mock(),
            press_key=Mock(),
        )
        self.assertEqual(GameUI(pay_rt).dismiss_popups(max_attempts=1), 0)
        pay_rt.click_box.assert_not_called()


class TestNetworkReconnectStateMachine(unittest.TestCase):
    def _disconnect_ocr(self) -> dict[tuple[int, int, int, int], list[OCRHit]]:
        return {
            NETWORK_MODAL_ROI: [
                OCRHit("提示", (610, 180, 60, 28)),
                OCRHit("网络异常，请重新登录(2001/4)", (470, 318, 340, 32)),
                OCRHit("退出游戏", (485, 440, 110, 28)),
                OCRHit("重新连接", (700, 440, 110, 28)),
            ]
        }

    def test_disabled_setting_aborts_immediately_without_clicking(self) -> None:
        clock = {"t": 100.0}
        clicks, logs, diags = [], [], []
        rt = _make_stub_runtime(
            frames_fn=lambda: "disconnect",
            ocr_map={"disconnect": self._disconnect_ocr()},
            clock=clock,
            clicks=clicks,
            logs=logs,
            diagnostics=diags,
        )
        adapter = SimpleNamespace(release=Mock())
        guard = NetworkReconnectGuard(
            NetworkReconnectConfig(enabled=False, max_retries=3, max_wait_seconds=90.0),
            now_fn=lambda: clock["t"],
        )
        res = guard.check_and_recover(rt, "disconnect", adapter=adapter)
        self.assertEqual(res.status, "disabled")
        self.assertTrue(res.fatal)
        self.assertEqual(clicks, [])
        adapter.release.assert_called_once()
        self.assertEqual(len(diags), 1)

    def test_reconnect_clicks_with_alt_through_title_and_dismisses_monthly_card(self) -> None:
        clock = {"t": 0.0}
        clicks, logs, diags = [], [], []
        dismiss_called = {"n": 0}
        seq = [
            "title_start",
            "loading",     # let 2.0s title click cooldown settle naturally
            "loading",
            "title_enter",
            "monthly_card",
            "world",
            "world",
            "world",
        ]
        ocr_map = {
            "disconnect": self._disconnect_ocr(),
            "title_start": {TITLE_BTN_ROI: [OCRHit("开始游戏", (580, 575, 120, 30))]},
            "title_enter": {TITLE_BTN_ROI: [OCRHit("进入游戏", (580, 575, 120, 30))]},
            "monthly_card": {POPUP_DISMISS_ROI: [OCRHit("点击空白处领取奖励", (500, 620, 280, 36))]},
            "world": {TOP_RIGHT_HUD_ROI: [OCRHit("活动中心", (950, 25, 80, 26))]},
        }
        rt = _make_stub_runtime(
            frames_fn=lambda: seq.pop(0) if seq else "world",
            ocr_map=ocr_map,
            clock=clock,
            clicks=clicks,
            logs=logs,
            diagnostics=diags,
        )
        guard = NetworkReconnectGuard(
            NetworkReconnectConfig(enabled=True, max_retries=3, max_wait_seconds=90.0),
            now_fn=lambda: clock["t"],
        )

        def _dismiss(fr) -> bool:
            if fr == "monthly_card":
                dismiss_called["n"] += 1
                clock["t"] += 0.5
                return True
            return False

        res = guard.check_and_recover(rt, "disconnect", dismiss_overlay_fn=_dismiss)
        self.assertEqual(res.status, "recovered")
        self.assertTrue(res.recovered)
        self.assertFalse(res.fatal)
        self.assertEqual(res.retries_in_window, 1)
        self.assertEqual(dismiss_called["n"], 1)
        # Click 1: hold_alt reconnect (counts strictly against max_retries); Click 2: title_start; Click 3: title_enter
        self.assertEqual(clicks[0], (755, 454, True))
        self.assertEqual(clicks[1][:2], (640, 590))
        self.assertEqual(clicks[2][:2], (640, 590))
        self.assertEqual(diags, [])

    def test_short_window_more_than_3_disconnects_aborts_with_error(self) -> None:
        clock = {"t": 10.0}
        clicks, logs, diags = [], [], []
        state = {"seq": []}
        ocr_map = {
            "disconnect": self._disconnect_ocr(),
            "world": {TOP_RIGHT_HUD_ROI: [OCRHit("活动中心", (950, 25, 80, 26))]},
        }
        rt = _make_stub_runtime(
            frames_fn=lambda: state["seq"].pop(0) if state["seq"] else "world",
            ocr_map=ocr_map,
            clock=clock,
            clicks=clicks,
            logs=logs,
            diagnostics=diags,
        )
        guard = NetworkReconnectGuard(
            NetworkReconnectConfig(enabled=True, max_retries=3, max_wait_seconds=60.0, window_seconds=600.0),
            now_fn=lambda: clock["t"],
        )

        for idx in (1, 2, 3):
            clock["t"] += 30.0
            state["seq"] = ["loading", "world", "world", "world"]
            res = guard.check_and_recover(rt, "disconnect")
            self.assertEqual(res.status, "recovered")
            self.assertEqual(res.retries_in_window, idx)

        # 4th disconnect within 10-minute window (> 3) must give up and report fatal error!
        clicks_before = len(clicks)
        clock["t"] += 20.0
        res4 = guard.check_and_recover(rt, "disconnect")
        self.assertEqual(res4.status, "too_many_disconnects")
        self.assertTrue(res4.fatal)
        self.assertEqual(len(clicks), clicks_before)
        self.assertEqual(diags[-1][0], "network_disconnect_limit")

        # After sliding window expires (> 600s later), retries work again
        clock["t"] += 650.0
        state["seq"] = ["loading", "world", "world", "world"]
        res5 = guard.check_and_recover(rt, "disconnect")
        self.assertEqual(res5.status, "recovered")
        self.assertEqual(res5.retries_in_window, 1)

    def test_consecutive_repops_inside_single_recovery_hit_retry_cap(self) -> None:
        clock = {"t": 0.0}
        clicks, logs, diags = [], [], []
        # Persistent modal (plus a single OCR-miss flicker) must strictly obey 2.2s cooldown and cap at 3 clicks!
        seq = ["ocr_miss"] + ["disconnect"] * 30
        rt = _make_stub_runtime(
            frames_fn=lambda: seq.pop(0) if seq else "disconnect",
            ocr_map={"disconnect": self._disconnect_ocr(), "ocr_miss": {}},
            clock=clock,
            clicks=clicks,
            logs=logs,
            diagnostics=diags,
        )
        guard = NetworkReconnectGuard(
            NetworkReconnectConfig(enabled=True, max_retries=3, max_wait_seconds=90.0),
            now_fn=lambda: clock["t"],
        )
        res = guard.check_and_recover(rt, "disconnect")
        self.assertEqual(res.status, "too_many_disconnects")
        self.assertTrue(res.fatal)
        self.assertEqual(len(clicks), 3)
        self.assertEqual(diags[-1][0], "network_disconnect_limit")

    def test_recovery_cannot_succeed_after_deadline_even_if_capture_returns_world(self) -> None:
        clock = {"t": 0.0}
        clicks, logs, diags = [], [], []

        def _slow_capture():
            # Simulate a slow capture finishing past the 10.0s deadline
            clock["t"] += 10.5
            return "world"

        rt = _make_stub_runtime(
            frames_fn=_slow_capture,
            ocr_map={
                "disconnect": self._disconnect_ocr(),
                "world": {TOP_RIGHT_HUD_ROI: [OCRHit("活动中心", (950, 25, 80, 26))]},
            },
            clock=clock,
            clicks=clicks,
            logs=logs,
            diagnostics=diags,
        )
        guard = NetworkReconnectGuard(
            NetworkReconnectConfig(enabled=True, max_retries=3, max_wait_seconds=10.0),
            now_fn=lambda: clock["t"],
        )
        res = guard.check_and_recover(rt, "disconnect")
        self.assertEqual(res.status, "reconnect_timeout")
        self.assertTrue(res.fatal)

    def test_reconnect_timeout_aborts_when_main_screen_never_loads(self) -> None:
        clock = {"t": 0.0}
        clicks, logs, diags = [], [], []
        rt = _make_stub_runtime(
            frames_fn=lambda: "loading",
            ocr_map={"disconnect": self._disconnect_ocr(), "loading": {}},
            clock=clock,
            clicks=clicks,
            logs=logs,
            diagnostics=diags,
        )
        guard = NetworkReconnectGuard(
            NetworkReconnectConfig(enabled=True, max_retries=3, max_wait_seconds=12.0),
            now_fn=lambda: clock["t"],
        )
        res = guard.check_and_recover(rt, "disconnect")
        self.assertEqual(res.status, "reconnect_timeout")
        self.assertTrue(res.fatal)
        self.assertGreaterEqual(clock["t"], 12.0)
        self.assertEqual(diags[-1][0], "network_reconnect_timeout")

    def test_manual_login_modal_fails_immediately(self) -> None:
        clock = {"t": 0.0}
        clicks, logs, diags = [], [], []
        rt = _make_stub_runtime(
            frames_fn=lambda: "login_modal",
            ocr_map={
                "disconnect": self._disconnect_ocr(),
                "login_modal": {CENTER_DIALOG_ROI: [OCRHit("验证码登录", (560, 320, 140, 30))]},
            },
            clock=clock,
            clicks=clicks,
            logs=logs,
            diagnostics=diags,
        )
        guard = NetworkReconnectGuard(
            NetworkReconnectConfig(enabled=True, max_retries=3, max_wait_seconds=90.0),
            now_fn=lambda: clock["t"],
        )
        res = guard.check_and_recover(rt, "disconnect")
        self.assertEqual(res.status, "manual_login_required")
        self.assertTrue(res.fatal)
        self.assertEqual(diags[-1][0], "network_reconnect_manual_login")


class TestFishingAndStartGameNetworkIntegration(unittest.TestCase):
    def test_reel_loop_does_not_misreport_caught_when_blurred_tab_behind_network_modal(self) -> None:
        modal_frame = _synth_network_modal_frame()
        normal_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        clock = {"t": 0.0}
        frames = [normal_frame, normal_frame, modal_frame, modal_frame]
        net_calls = {"n": 0}

        class _FakeAdapter:
            def __init__(self):
                self.buttons = set()
                ok_job = SimpleNamespace(wait=lambda: SimpleNamespace(succeeded=True))
                self.controller = SimpleNamespace(
                    post_mouse_down=lambda _b: ok_job,
                    post_mouse_up=lambda _b: ok_job,
                )

            def window_alive(self) -> bool:
                return True

            def foreground(self) -> bool:
                return True

            def down(self, _k):
                return True

            def up(self, _k):
                return True

            def mouse_down(self, btn):
                self.buttons.add(btn)
                return True

            def mouse_up(self, btn):
                self.buttons.discard(btn)
                return True

            def release_mouse(self, btn):
                self.buttons.discard(btn)
                return True

            def release(self):
                self.buttons.clear()

        class _BlurredTabVision:
            tool_tab_ready = True
            rod_action_ready = True

            def is_tool_visible(self, fr) -> bool:
                # Simulate blurred Tab icon still matching on the network disconnect modal!
                return fr is modal_frame

            def is_fishing_rod_equipped(self, _fr) -> bool:
                return False

            def is_fishing_rod_active(self, _fr) -> bool:
                return False

            def detect_red_line(self, _fr, **_kwargs):
                return None

        def _capture():
            return frames.pop(0) if frames else modal_frame

        def _sleep(dt: float):
            clock["t"] += max(0.05, float(dt))

        def _check_net(_fr):
            net_calls["n"] += 1
            return "failed"

        res = fv_mod.run_reel_loop(
            _FakeAdapter(),
            _BlurredTabVision(),
            capture_frame=_capture,
            sleep_fn=_sleep,
            is_stopped=lambda: False,
            now_fn=lambda: clock["t"],
            reel_timeout=10.0,
            initial_lift_s=0.1,
            hdr_guard=False,
            check_network_disconnect=_check_net,
        )
        self.assertEqual(net_calls["n"], 1)
        self.assertEqual(res.outcome, "network_failed")

    def test_start_game_aborts_and_returns_false_on_fatal_network_error(self) -> None:
        import action.start_game as sg_mod

        modal_frame = _synth_network_modal_frame()
        fake_tasker = SimpleNamespace(stopping=False, post_stop=Mock())
        fake_ctx = SimpleNamespace(
            tasker=fake_tasker,
            get_node_data=lambda name: (
                {"action": {"param": {"custom_action_param": {"enabled": False}}}}
                if name == NETWORK_RECONNECT_NODE
                else None
            ),
        )
        fake_rt = SimpleNamespace(
            stopped=False,
            capture_vertical_scale=1.0,
            capture=Mock(return_value=modal_frame),
            ocr=Mock(
                return_value=[
                    OCRHit("提示", (610, 180, 60, 28)),
                    OCRHit("网络异常，请重新登录(2001/4)", (470, 318, 340, 32)),
                    OCRHit("退出游戏", (485, 440, 110, 28)),
                    OCRHit("重新连接", (700, 440, 110, 28)),
                ]
            ),
            find_text=Mock(return_value=None),
            click=Mock(),
            sleep=Mock(),
            log=Mock(),
            diagnostic=Mock(),
        )
        action = sg_mod.StartGameAction()
        argv = SimpleNamespace(node_name="MaaPetit_StartGame", custom_action_param='{"timeout": 60}')
        t_val = {"t": 100.0}
        with (
            patch.object(sg_mod, "Runtime", return_value=fake_rt),
            patch.object(sg_mod.time, "monotonic", side_effect=lambda: t_val["t"]),
            patch.object(sg_mod.time, "sleep", side_effect=lambda dt: t_val.__setitem__("t", t_val["t"] + dt)),
        ):
            ok = action.run(fake_ctx, argv)
        self.assertFalse(ok)
        self.assertGreaterEqual(fake_tasker.post_stop.call_count, 1)
        fake_rt.click.assert_not_called()
        fake_rt.diagnostic.assert_called_once()
        self.assertEqual(fake_rt.diagnostic.call_args[0][0], "network_disconnect_disabled")


if __name__ == "__main__":
    unittest.main()

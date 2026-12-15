"""Offline audio and controller regression tests using synthetic signals."""
from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from maapetit.agent import rhythm_audio as audio, rhythm_vision as vision
from maapetit.agent.rhythm_audio import AudioCue, RhythmAudioReplay


class TestReplay(unittest.TestCase):
    def test_dance_cue_replays_the_recorded_offsets(self):
        state = RhythmAudioReplay()
        start = 10.0
        state.accept(AudioCue(start, "remember", .99))
        for t, key in ((.2, "A"), (.49, "D"), (1.73, "D"), (3.21, "W")):
            state.accept(AudioCue(start + t, key, .99))
        action = start + 3.65
        state.accept(AudioCue(action, "dance", .99))
        self.assertEqual([key for _, key in state.pending], ["A", "D", "D", "W"])
        self.assertEqual([round(t - action, 2) for t, _ in state.pending], [.2, .49, 1.73, 3.21])
        self.assertAlmostEqual(state.avg_demo_sec, 3.65)
        state.accept(AudioCue(action + .2, "W", .99))
        self.assertEqual(len(state.notes), 4)
        state.accept(AudioCue(action + .3, "end", .99))
        self.assertTrue(state.finished)
        self.assertFalse(state.pending)
        state.accept(AudioCue(action + 3.2, "remember", .99))
        self.assertEqual(state.rounds, 1)

    def test_a_dance_cue_before_any_demonstration_does_not_schedule_keys(self):
        state = RhythmAudioReplay()
        state.accept(AudioCue(20, "dance", .99))
        state.accept(AudioCue(20.3, "A", .99))
        self.assertFalse(state.pending)
        state.accept(AudioCue(22, "remember", .99))
        state.accept(AudioCue(22.5, "D", .99))
        state.accept(AudioCue(24, "dance", .99))
        self.assertEqual(list(state.pending), [(24.5, "D")])

    def test_a_short_opening_demo_restores_the_missing_rest_only_once(self):
        state = RhythmAudioReplay()
        for timestamp in (10.0, 10.4, 10.8):
            state.accept(AudioCue(timestamp, "opening_tick", .9))
        state.accept(AudioCue(11.2, "remember", .9))
        state.accept(AudioCue(11.6, "A", .9))
        state.accept(AudioCue(14.0, "dance", .9))
        self.assertAlmostEqual(state.pending[0][0], 14.8)
        state.accept(AudioCue(17.2, "remember", .9))
        state.accept(AudioCue(18.0, "A", .9))
        state.accept(AudioCue(20.4, "dance", .9))
        self.assertAlmostEqual(state.pending[0][0], 21.2)

    def test_delayed_remember_keeps_early_key_and_ignores_second_peak(self):
        state = RhythmAudioReplay()
        for timestamp, kind in ((0.0, "remember"), (1.8, "dance"), (3.6, "remember"), (5.4, "dance")):
            state.accept(AudioCue(timestamp, kind, .93))
        state.accept(AudioCue(7.45, "A", .9))
        state.accept(AudioCue(7.53, "remember", .71))
        state.accept(AudioCue(7.62, "remember", .76))
        self.assertAlmostEqual(state.remember_time, 7.20)
        state.accept(AudioCue(9.0, "dance", .9))
        self.assertEqual(state.pending[0][1], "A")
        self.assertAlmostEqual(state.pending[0][0], 9.25)

    def test_missed_prompt_does_not_join_rounds(self):
        for lost in ("dance", "remember", "both"):
            with self.subTest(lost=lost):
                state = RhythmAudioReplay()
                for timestamp, kind in [(0, "remember"), (.3, "D"), (2, "dance"),
                                        (4, "remember"), (4.2, "A"), (6, "dance"),
                                        (6.2, "A"), (8, "remember"), (8.3, "W"), (10, "dance")]:
                    if timestamp in (4, 6) and lost in (kind, "both"):
                        continue
                    state.accept(AudioCue(timestamp, kind, .95))
                self.assertEqual(list(state.pending), [(10.3, "W")])
                self.assertEqual(state.rounds, 2)
                self.assertEqual(state.avg_demo_sec, 2)

    def test_missed_prompt_followed_by_shifted_remember_recovers_next_bar(self):
        for missing, shift in [("dance", -.26), ("remember", .27)]:
            with self.subTest(missing=missing):
                state = RhythmAudioReplay()
                for t, kind in [(0, "remember"), (.35, "A"), (2, "dance"),
                                (4, "remember"), (4.4, "D"), (6, "dance"),
                                (8 + shift, "remember"), (8.4, "W"), (10, "dance")]:
                    if t in (4, 6) and kind == missing:
                        continue
                    state.accept(AudioCue(t, kind, .95))
                self.assertEqual(state.rounds, 2)
                self.assertEqual(list(state.pending), [(10.4, "W")])

    def test_previous_dance_cycle_rejects_early_echo_after_missed_prompt(self):
        state = RhythmAudioReplay()
        for t, kind in [(0, "remember"), (2, "dance"), (3.95, "remember"), (6, "dance"),
                        (11.9, "remember"), (12.25, "D"), (13.73, "dance"), (14, "dance")]:
            state.accept(AudioCue(t, kind, .95))
        self.assertEqual(state.rounds, 3)
        self.assertEqual(state.dance_time, 14)
        self.assertEqual([k for _, k in state.pending], ["D"])

    def test_lost_first_dance_in_fast_song(self):
        state = RhythmAudioReplay()
        for timestamp, kind in [(0, "remember"), (.4, "A"), (1.8, "A"),
                                (2.8, "remember"), (3.2, "D"), (4.2, "dance")]:
            state.accept(AudioCue(timestamp, kind, .95))
        self.assertEqual([k for _, k in state.pending], ["D"])
        self.assertAlmostEqual(state.first_bar_sec, 1.4)

    def test_countdown_rejects_early_noise_and_preserves_full_second_bar(self):
        state = RhythmAudioReplay()
        for timestamp, kind in [(0, "opening_tick"), (.5, "opening_tick"), (1, "opening_tick"),
                                (1.1, "remember"), (1.5, "remember"), (2, "A"), (3.1, "remember"), (5, "dance"),
                                (9, "remember"), (10, "W"), (13, "dance")]:
            state.accept(AudioCue(timestamp, kind, .95))
        self.assertEqual(state.rounds, 2)
        self.assertEqual(list(state.pending), [(14, "W")])

    def test_weak_music_and_player_bar_feedback_never_add_keys(self):
        state = RhythmAudioReplay()
        state.accept(AudioCue(0, "remember", .9))
        state.accept(AudioCue(.2, "W", .58))
        for stamp, kind in [(.4, "A"), (.8, "A"), (1.3, "D"), (2, "dance")]:
            state.accept(AudioCue(stamp, kind, .9))
        self.assertEqual(state.pending.popleft(), (2.4, "A"))
        state.accept(AudioCue(2.44, "A", .88), observed_at=2.79, guard_sec=.012)
        self.assertEqual(list(state.pending), [(2.8, "A"), (3.32, "D")])

    def test_early_duplicate_dance_cannot_shift_the_next_player_bar(self):
        state = RhythmAudioReplay()
        for t, kind in [(0, "remember"), (2, "dance"), (4, "remember"), (4.25, "W"),
                        (5.73, "dance"), (6, "dance")]:
            state.accept(AudioCue(t, kind, .95))
        self.assertEqual(list(state.pending), [(6.25, "W")])


class TestStreaming(unittest.TestCase):
    def test_stream_is_independent_of_packet_splits_and_volume(self):
        # Learn a test-only fingerprint from white noise. No game sound or
        # production coefficients are needed to exercise the streaming filter.
        rng = np.random.default_rng(1)
        pcm = rng.integers(-15000, 15000, size=8820, dtype=np.int16)
        filtered = np.convolve(pcm.astype(np.float32), audio._FILTER, mode="valid")[::4]
        pairs = np.random.default_rng(0).integers(round(.08 * 11025), size=(2, 512), dtype=np.int64)
        differences = filtered[pairs[0]] - filtered[pairs[1]]
        mask = np.abs(differences) >= np.sort(np.abs(differences))[-176]
        pattern = ("A", .8, 0, 80, np.packbits(mask).tobytes().hex(),
                   np.packbits(differences > 0).tobytes().hex())
        stereo = np.repeat(np.pad(pcm, (440, 0))[:, None], 2, axis=1)
        for size, gain in [(7, 1), (441, 2), (1571, 5), (len(stereo), 10)]:
            with self.subTest(size=size), patch.object(audio, "FINGERPRINTS", (pattern,)):
                detector = audio.StreamingCueDetector()
                hits = []
                for pos in range(0, len(stereo), size):
                    hits.extend(detector.feed(4 + pos / audio.SAMPLE_RATE, stereo[pos:pos + size] // gain))
                self.assertEqual([cue.kind for cue in hits], ["A"])
                self.assertAlmostEqual(hits[0].time, 4 + 440 / audio.SAMPLE_RATE, places=5)

    def test_silence_and_time_jump(self):
        detector = audio.StreamingCueDetector()
        frames = np.zeros((8820, 2), np.int16)
        self.assertEqual(detector.feed(0, frames), [])
        with self.assertRaises(OSError):
            detector.feed(.4, frames)


class TestAudioSession(unittest.TestCase):
    def setUp(self):
        self.now = 0.
        self.stop = False
        self.connected = True
        self.silent = False
        self.until = 5.
        self.stage_exit = False
        self.cues = [(0, "remember"), (.25, "A"), (.48, "D"), (1., "dance"), (1.8, "end")]
        self.entered = self.enterContext(patch.object(audio, "ProcessLoopback"))
        self.stream = self.entered.return_value.__enter__.return_value
        self.stream.packets.side_effect = self.packets
        detector = self.enterContext(patch.object(audio, "StreamingCueDetector"))
        detector.return_value.feed.side_effect = self.feed
        self.adapter = SimpleNamespace(hwnd=42, window_alive=lambda: self.connected,
                                       foreground=lambda: True, capture_requires_foreground=False,
                                       capturable=lambda: True, click_window_key=Mock(return_value=True))
        self.controller = Mock()
        self.actions = []
        self.controller.post_key_down.side_effect = lambda vk: self.record(vk)
        self.controller.post_key_up.side_effect = lambda vk: self.record(-vk)

    def record(self, vk):
        self.actions.append((round(self.now, 6), vk))
        return Mock()

    def packets(self):
        if self.now < self.until:
            yield self.now, np.full((132, 2), int(not self.silent), dtype=np.int16)

    def feed(self, timestamp, frames):
        while self.cues and self.cues[0][0] + .12 <= self.now:
            t, kind = self.cues.pop(0)
            yield AudioCue(t, kind, .99)

    def sleep(self, duration):
        self.now += duration
        return not self.stop

    def session(self):
        return vision.run_rhythm_session(
            self.adapter, self.controller, Mock(), initial_phase="START",
            capture_frame=Mock(), overworld_visible=lambda frame: self.stage_exit,
            now_fn=lambda: self.now, sleep_fn=self.sleep, is_stopped=lambda: self.stop,
        )

    def test_key_deadlines_and_release(self):
        result = self.session()
        self.assertEqual(result, vision.RhythmSessionResult(1, 2, 1., "completed"))
        self.assertEqual(self.actions, [(1.25, 65), (1.272, -65), (1.48, 68), (1.502, -68)])
        self.entered.return_value.__exit__.assert_called_once()

    def test_background_uses_only_the_window_adapter(self):
        self.adapter.foreground = lambda: False
        self.assertEqual(self.session().notes_played, 2)
        self.assertEqual(self.actions, [])
        self.assertEqual([c.args[0] for c in self.adapter.click_window_key.call_args_list], [65, 68])

    def test_stop_while_holding_key_always_releases_it(self):
        def down(vk):
            self.stop = True
            return self.record(vk)
        self.controller.post_key_down.side_effect = down
        self.assertEqual(self.session().outcome, "stopped")
        self.assertEqual(self.actions, [(1.25, 65), (1.25, -65)])
        self.entered.return_value.__exit__.assert_called_once()

    def test_controller_error_is_not_a_capture_error(self):
        self.controller.post_key_down.side_effect = OSError("controller")
        with self.assertRaisesRegex(OSError, "controller"):
            self.session()
        self.entered.return_value.__exit__.assert_called_once()

    def test_dead_capture_discards_pending_input(self):
        self.until = 1.13
        self.assertEqual(self.session().outcome, "audio_unavailable")
        self.assertEqual(self.actions, [])
        self.entered.return_value.__exit__.assert_called_once()

    def test_window_lost(self):
        self.connected = False
        self.assertEqual(self.session().outcome, "window_lost")
        self.entered.assert_not_called()

    def test_overworld_hud_ends_session(self):
        self.stage_exit = True
        self.assertEqual(self.session().outcome, "completed")
        self.assertEqual(self.actions, [])
        self.entered.return_value.__exit__.assert_called_once()

    def test_missing_hwnd_or_failed_activation(self):
        self.adapter.hwnd = None
        self.assertEqual(self.session().outcome, "audio_unavailable")
        self.entered.assert_not_called()
        self.adapter.hwnd = 42
        self.entered.return_value.__enter__.side_effect = OSError("unsupported")
        self.assertEqual(self.session().outcome, "audio_unavailable")
        self.assertFalse(self.actions)

    def test_silent_audio_releases_loopback(self):
        self.cues = []
        self.silent = True
        self.assertEqual(self.session().outcome, "audio_unavailable")
        self.assertAlmostEqual(self.now, 2., delta=.01)
        self.entered.return_value.__exit__.assert_called_once()

    def test_background_music_cannot_keep_session_alive_forever(self):
        self.cues = []
        self.until = 30.
        self.assertEqual(self.session().outcome, "audio_unavailable")
        self.assertAlmostEqual(self.now, 15., delta=.01)
        self.entered.return_value.__exit__.assert_called_once()

    def test_drop_when_stream_expires_during_final_wait(self):
        self.until = 1.148
        self.cues[1] = (.256, "A")
        self.assertEqual(self.session().outcome, "audio_unavailable")
        self.assertEqual(self.actions, [])


class TestResidentRhythm(unittest.TestCase):
    def run_mode(self, config, platform="win32"):
        from maapetit.agent.daily import exploration as exp
        from maapetit.agent.game_keys import Binding

        assist = object.__new__(exp.Exploration)
        assist.context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        assist.controller = Mock()
        assist._input = Mock(capture_requires_foreground=False)
        assist._input.minimized.return_value = False
        assist._foreground_input = lambda: assist._input
        assist._fishing_vision = None
        assist._load_tool_tab_template = Mock()
        assist._feature_enabled = lambda node, default: node == "MaaPetit_Assist_Rhythm"
        assist.game_keys = Mock()
        assist.game_keys.get.return_value = Binding("key", 32)
        assist.log = Mock()
        assist._choice_mode = lambda: "first"
        assist._choice_blacklist_config = lambda: (True, (), ())
        assist._capture_assist = Mock(side_effect=[object(), object()])
        detector = Mock(ready=True)
        detector.detect_start.return_value = True
        detector.detect_banner.return_value = vision.BannerHit("LISTEN")
        calls = []

        def run(*args, initial_phase, initial_frame, **kwargs):
            calls.append((initial_phase, initial_frame))
            if initial_phase == "START":
                return vision.RhythmSessionResult(0, 0, 0., "audio_unavailable")
            assist.context.tasker.stopping = True
            return vision.RhythmSessionResult(0, 0, 0., "stopped")

        with (
            patch.object(exp, "sys", SimpleNamespace(platform=platform)),
            patch.object(exp, "node_action_params", return_value=config),
            patch.object(exp, "active_session", return_value=None),
            patch.object(vision, "RhythmVision", return_value=detector),
            patch.object(vision, "run_rhythm_session", side_effect=run),
            patch("maapetit.agent.telemetry.emit_event"),
        ):
            assist.run_assist()
        return calls, detector, assist

    def test_invalid_or_missing_or_unsupported_uses_only_vision(self):
        for config, platform in [({}, "win32"), ({"value": "false"}, "win32"),
                                 ({"value": False}, "win32"), ({"value": True}, "linux")]:
            with self.subTest(config=config, platform=platform):
                calls, detector, assist = self.run_mode(config, platform)
                self.assertEqual([phase for phase, _ in calls], ["LISTEN"])
                detector.detect_start.assert_not_called()
                assist._load_tool_tab_template.assert_not_called()

    def test_audio_alone_loads_exit_template_and_falls_back_on_a_fresh_frame(self):
        calls, detector, assist = self.run_mode({"value": True})
        self.assertEqual([phase for phase, _ in calls], ["START", "LISTEN"])
        self.assertIsNot(calls[0][1], calls[1][1])
        detector.detect_start.assert_called_once()
        assist._load_tool_tab_template.assert_called_once()

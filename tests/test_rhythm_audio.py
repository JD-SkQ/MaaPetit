"""Regression coverage for audio-gated beat detection and replay timing."""
from __future__ import annotations

import unittest

import numpy as np

from _support import ensure_runtime_stubs

ensure_runtime_stubs()

from rhythm_audio import AudioCue, AudioProfile, RhythmAudioReplay, StreamingCueDetector, _Template


class RhythmAudioTests(unittest.TestCase):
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

    def test_weak_remember_cue_needs_an_observed_play_duration(self):
        state = RhythmAudioReplay()
        for timestamp, kind in ((10.0, "remember"), (12.1, "dance"), (14.1, "remember"), (16.2, "dance")):
            state.accept(AudioCue(timestamp, kind, .93))
        state.accept(AudioCue(17.5, "remember_candidate", .61))
        self.assertEqual(state.remember_time, 14.1)
        state.accept(AudioCue(18.21, "remember_candidate", .61))
        state.accept(AudioCue(18.6, "W", .91))
        state.accept(AudioCue(20.21, "dance", .95))
        self.assertEqual(state.rounds, 3)
        time, key = state.pending[0]
        self.assertEqual(key, "W")
        self.assertAlmostEqual(time, 20.60)

    def test_match_crosses_audio_packet_boundary_without_duplicate_emission(self):
        profile = AudioProfile(44100, ())
        rng = np.random.default_rng(775)
        samples = rng.normal(0, .07, size=2400).astype(np.float32)
        from scipy import signal

        reference = signal.sosfilt(profile.filter, samples)[::profile.factor].astype(np.float32)
        clip = reference[72:432]
        profile.templates = (_Template("A", 72, clip, float(np.linalg.norm(clip)), .9),)
        detector = StreamingCueDetector(profile)
        test_data = np.zeros(15000, dtype=np.float32)
        starts = [2896, 7540]
        for begin in starts:
            test_data[begin:begin + len(samples)] = samples
        found = []
        for i in range(0, len(test_data), 441):
            chunk = test_data[i:i + 441]
            found.extend(detector.feed(30.0 + i / 44100, chunk))
        self.assertEqual([cue.kind for cue in found], ["A", "A"])
        for cue, begin in zip(found, starts):
            self.assertAlmostEqual(cue.time, 30.0 + begin / 44100, delta=.0002)


if __name__ == "__main__":
    unittest.main()

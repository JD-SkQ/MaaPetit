"""Identify A/D/W and phase cues on the game's audio clock, without recording audio."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from statistics import median
import time

import numpy as np
from numpy.typing import NDArray

from maapetit.agent.rhythm_fingerprints import FINGERPRINTS
from maapetit.agent.rhythm_vision import RhythmSessionResult
from maapetit.agent.windows_loopback import ProcessLoopback, SAMPLE_RATE

KEYS = frozenset(("A", "D", "W"))
_DECIMATION = 4
_RATE = SAMPLE_RATE / _DECIMATION
# Difference of two 9-sample moving averages. Removes DC and attenuates
# background bass; the same filter is used when constructing the fingerprints.
_FILTER = np.r_[np.ones(9), np.zeros(5), -np.ones(9)].astype(np.float32) / 9
_SETTLE = round(.018 * _RATE)
MAX_PLAYBACK_CUE_ERROR = .070


@dataclass(frozen=True)
class AudioCue:
    time: float
    kind: str
    score: float


@dataclass(frozen=True)
class _Fingerprint:
    kind: str
    threshold: float
    higher: NDArray[np.int64]
    lower: NDArray[np.int64]

    @classmethod
    def decode(cls, kind: str, threshold: float, offset_ms: int, width_ms: int,
               mask_hex: str, direction_hex: str) -> _Fingerprint:
        keep = np.unpackbits(np.frombuffer(bytes.fromhex(mask_hex), np.uint8)).astype(bool)
        direction = np.unpackbits(np.frombuffer(bytes.fromhex(direction_hex), np.uint8)).astype(bool)
        start = round(offset_ms * _RATE / 1000)
        width = round(width_ms * _RATE / 1000)
        rng = np.random.Generator(np.random.PCG64(0))
        a, b = rng.integers(width, size=(2, len(keep)), dtype=np.int64) + start
        return cls(kind, threshold, np.where(direction, a, b)[keep], np.where(direction, b, a)[keep])

    def score(self, windows: NDArray[np.float32]) -> NDArray[np.float32]:
        # Cosine similarity of the selected differences to the expected ordering.
        # Normalize per candidate so changing the game volume preserves the score.
        d = windows[:, self.higher] - windows[:, self.lower]
        energy = np.einsum("ij,ij->i", d, d)
        return d.sum(axis=1) / np.sqrt(np.maximum(d.shape[1] * energy, .001))


class StreamingCueDetector:
    """Retain only a filter tail and the overlap needed for the next match."""

    def __init__(self) -> None:
        self.patterns = tuple(_Fingerprint.decode(*row) for row in FINGERPRINTS)
        self.width = max(int(max(p.higher.max(), p.lower.max())) for p in self.patterns) + 1
        self.origin: float | None = None
        self.received = 0
        self.position = 0
        self.tail = np.empty(0, dtype=np.float32)
        self.buffer = np.empty(0, dtype=np.float32)
        self.pending: dict[str, list[AudioCue]] = {}
        self.last: dict[str, float] = {}

    def feed(self, timestamp: float, frames: NDArray[np.int16]) -> list[AudioCue]:
        if not len(frames):
            return []
        if self.origin is None:
            self.origin = timestamp
        if abs(timestamp - self.origin - self.received / SAMPLE_RATE) > .065:
            # Joining unrelated packets can manufacture notes and replay stale keys.
            raise OSError("游戏音频时间戳不连续")
        self.received += len(frames)
        mono = frames.mean(axis=1, dtype=np.float32) / 32768
        data = np.concatenate((self.tail, mono))
        self.tail = data
        if len(data) < len(_FILTER):
            return []
        filtered = np.convolve(data, _FILTER, mode="valid")[::_DECIMATION]
        self.tail = data[len(filtered) * _DECIMATION:].copy()
        self.buffer = np.concatenate((self.buffer, filtered))
        if len(self.buffer) < self.width:
            return []
        windows = np.lib.stride_tricks.sliding_window_view(self.buffer, self.width)
        for pattern in self.patterns:
            category = "key" if pattern.kind in KEYS else pattern.kind
            scores = pattern.score(windows)
            # Collapse adjacent matches in this packet, then arbitrate across
            # packet boundaries and competing keys on the same sample clock.
            indices = np.flatnonzero(scores >= pattern.threshold)
            if not indices.size:
                continue
            for group in np.split(indices, np.flatnonzero(np.diff(indices) > _SETTLE) + 1):
                i = int(group[scores[group].argmax()])
                at = self.origin + (self.position + i) / _RATE
                self.pending.setdefault(category, []).append(AudioCue(at, pattern.kind, float(scores[i])))
        self.position += len(windows)
        self.buffer = self.buffer[len(windows):].copy()
        until = self.origin + (self.position - _SETTLE) / _RATE
        result = []
        for category, group in self.pending.items():
            group.sort(key=lambda c: c.time)
            while group and group[0].time <= until:
                limit = group[0].time + _SETTLE / _RATE
                best = max((c for c in group if c.time < limit), key=lambda c: c.score)
                group[:] = [c for c in group if c.time >= limit]
                cooldown = .070 if category == "key" else .25
                if best.time - self.last.get(category, float("-inf")) >= cooldown:
                    self.last[category] = best.time
                    result.append(best)
        return sorted(result, key=lambda cue: cue.time)


class RhythmAudioReplay:
    """Only demo-bar key cues schedule input; feedback from our presses is ignored."""

    def __init__(self) -> None:
        self.play_durations: deque[float] = deque(maxlen=5)
        self.opening_ticks: deque[float] = deque(maxlen=3)
        self.total_demo_sec = 0.0
        self.first_bar_sec = 0.0
        self.last_dance: float | None = None
        self.cycles: deque[float] = deque(maxlen=5)
        self.remember_time: float | None = None
        self.dance_time: float | None = None
        self.notes: list[tuple[float, str]] = []
        self.early_keys: deque[AudioCue] = deque(maxlen=12)
        self.pending: deque[tuple[float, str]] = deque()
        self.boundaries: deque[tuple[float, float]] = deque(maxlen=5)
        self.cue_targets: tuple[tuple[float, str], ...] = ()
        self.playback_targets: tuple[tuple[float, str], ...] = ()
        self.playback_cues: dict[int, AudioCue] = {}
        self.rounds = 0
        self.finished = False
        self.last_boundary: float | None = None

    @property
    def avg_demo_sec(self) -> float:
        return self.total_demo_sec / self.rounds if self.rounds else 0.0

    def _opening_delay(self, duration: float) -> float:
        # Some charts announce the first demonstration one tick into an eight-tick
        # phrase. Restore that opening rest using the recorded countdown interval.
        if self.rounds or len(self.opening_ticks) != 3:
            return 0.0
        if self.remember_time is None:
            return 0.0
        gaps = np.diff([*self.opening_ticks, self.remember_time])
        interval = float(np.mean(gaps))
        if .29 <= interval <= .8 and max(abs(gaps - interval)) <= .05 and abs(duration - 7 * interval) <= .09:
            return interval
        return 0.0

    def _bar_length(self) -> float:
        return median(self.play_durations) if self.play_durations else self.first_bar_sec

    def _next_remember_time(self) -> float | None:
        if self.dance_time is not None:
            return self.dance_time + self._bar_length()
        return None

    def _remember_timestamp(self, cue: AudioCue) -> float | None:
        stamp = cue.time
        minimum = 1.5  # Two short bars minus tolerance before the first complete cycle.
        if not self.rounds and len(self.opening_ticks) == 3:
            first, second, third = self.opening_ticks
            step = (third - first) / 2
            if .29 <= step <= .8 and abs(second - first - step) < .03:
                if stamp < third + step - .12:
                    return None
                minimum = max(minimum, 8 * step - .40)
        # Do not restart a live demonstration on an echo. Constrain later
        # prompts to the expected player-bar boundary, allowing jitter.
        if self.remember_time is not None and self.dance_time is None:
            # A lost dance cue must not join consecutive demonstrations.
            elapsed = stamp - self.remember_time
            if self.rounds:
                minimum = 2 * self._bar_length() - .40
            if elapsed < minimum:
                return None
            self.boundaries.clear()
            if self.rounds:
                return self._resync_after_gap(stamp, self.remember_time)
        expected = self._next_remember_time()
        if expected is not None:
            if stamp >= expected + 1.5 * self._bar_length():
                # Missed the previous demonstration. Resynchronise only on
                # a fresh prompt, discarding keys and timing from the gap.
                self.boundaries.clear()
                self.early_keys.clear()
                return self._resync_after_gap(stamp, expected)
            error = abs(stamp - expected)
            if error > .40:
                return None
            if error > .055:
                return expected
        return stamp

    def _resync_after_gap(self, stamp: float, missed: float) -> float:
        # A missing prompt may be followed by an early or late echo in the
        # next demo. Apply the same jitter correction as an ordinary boundary
        # only when the new prompt is close to one complete cycle later.
        expected = missed + 2 * self._bar_length()
        return expected if .055 < abs(stamp - expected) <= .40 else stamp

    def _record_key(self, cue: AudioCue) -> None:
        # Sustained high notes in the music may resemble a weak W. A weak
        # player-bar match may refine timing but must never generate a press.
        if self.remember_time is None or (cue.kind == "W" and cue.score < .60):
            return
        offset = cue.time - self.remember_time
        if offset >= .11 and (not self.notes or offset - self.notes[-1][0] >= .06):
            self.notes.append((offset, cue.kind))

    def _playback_interval(self, duration: float, remember: float, dance: float) -> float:
        # A complete cycle between like prompts spans two bars. Averaging these
        # observations avoids inheriting a late prompt's error in every note.
        pairs = [*self.boundaries, (remember, dance)]
        self.boundaries.append((remember, dance))
        if len(pairs) < 2:
            # A regular count-in also gives an independent measure of an ordinary
            # four-pulse opening. Only blend small differences in cue timestamps.
            if len(self.opening_ticks) != 3:
                return duration
            beats = np.diff([*self.opening_ticks, remember])
            estimate = 4 * float(np.mean(beats))
            delta = estimate - duration
            if max(beats) - min(beats) <= .065 and .005 < abs(delta) <= .045:
                return duration + delta / 2
            return duration
        spans = [(new - old) / 2 for earlier, later in zip(pairs, pairs[1:])
                 for old, new in zip(earlier, later)]
        stable = median(spans)
        spans = [span for span in spans if abs(span - stable) < .05]
        if len(spans) < 2 or abs(stable - duration) > .09:
            return duration
        return stable

    def _align_remaining(self, cue: AudioCue, observed_at: float, guard_sec: float) -> None:
        # The game also emits the scheduled key tones during the player's bar.
        # A tone can only correct later, still-pending notes.
        if not self.pending:
            return
        pressed = len(self.playback_targets) - len(self.pending)
        matches = [(abs(cue.time - target), index)
                   for index, (target, key) in enumerate(self.playback_targets[:pressed])
                   if key == cue.kind and abs(cue.time - target) <= MAX_PLAYBACK_CUE_ERROR]
        if not matches:
            return
        _, index = min(matches)
        best = self.playback_cues.get(index)
        if best is not None and best.score >= cue.score:
            return
        self.playback_cues[index] = cue
        shift = median(ref.time - self.playback_targets[i][0] for i, ref in self.playback_cues.items()) / 2
        previous = float("-inf")
        for index, (base, key) in enumerate(self.playback_targets[pressed:]):
            adjusted = max(base + shift, previous + .035)
            if min(self.pending[index][0], adjusted) > observed_at + guard_sec:
                self.pending[index] = (adjusted, key)
            previous = self.pending[index][0]

    def accept(self, cue: AudioCue, *, observed_at: float | None = None, guard_sec: float = 0.) -> None:
        if self.finished:
            return
        t, kind = cue.time, cue.kind
        if kind == "end" and (self.remember_time is not None or self.last_boundary is not None):
            self.finished = True
            self.pending.clear()
            return
        if kind == "opening_tick" and self.remember_time is None:
            self.opening_ticks.append(t)
        elif kind == "remember":
            stamp = self._remember_timestamp(cue)
            if stamp is None:
                return
            if self.dance_time is not None:
                elapsed = stamp - self.dance_time
                if abs(elapsed - self._bar_length()) <= .40:
                    self.play_durations.append(elapsed)
            self.remember_time = self.last_boundary = stamp
            self.dance_time = None
            self.notes.clear()
            self.pending.clear()
            while self.early_keys:
                self._record_key(self.early_keys.popleft())
        elif kind in KEYS:
            if self.dance_time is None:
                self._record_key(cue)
            else:
                if observed_at is not None:
                    self._align_remaining(cue, observed_at, guard_sec)
                expected = self._next_remember_time()
                if expected is not None and expected + .11 <= t <= expected + .55:
                    self.early_keys.append(cue)
        elif kind == "dance" and self.remember_time is not None and self.dance_time is None:
            duration = t - self.remember_time
            if not .85 <= duration <= 7.0:
                return
            if self.last_dance is not None:
                # Compare like prompts to avoid accumulating timing errors
                # when a missed bar is followed by a shifted remember cue.
                cycle = median(self.cycles) if self.cycles else self.first_bar_sec + self._bar_length()
                elapsed = t - self.last_dance
                spans = max(1, round(elapsed / cycle))
                if abs(duration - self._bar_length()) > .40 or abs(elapsed - spans * cycle) > 0.2:
                    return
                self.cycles.append(elapsed / spans)
            self.last_dance = t
            opening_delay = self._opening_delay(duration)
            if not self.rounds:
                self.first_bar_sec = duration + opening_delay
            interval = self._playback_interval(duration + opening_delay, self.remember_time, t)
            self.total_demo_sec += duration
            self.dance_time = self.last_boundary = t
            self.rounds += 1
            self.early_keys.clear()
            self.playback_cues.clear()
            self.cue_targets = tuple((t + opening_delay + offset, key) for offset, key in self.notes
                                     if offset < duration)
            shift = interval - duration - opening_delay
            self.playback_targets = tuple((target + shift, key) for target, key in self.cue_targets)
            self.pending.clear()
            self.pending.extend(self.playback_targets)


# Stop polling the capture briefly near a key deadline. Windows packet timestamps
# and perf_counter share QPC. Never mix these with frame capture timestamps.
_DISPATCH_GUARD = .012
_STALE_KEY = .075
_CUE_TIMEOUT = 15.0


def run_audio_session(
    *,
    hwnd: int | None,
    window_alive: Callable[[], bool],
    tap_key: Callable[[str], bool],
    is_stopped: Callable[[], bool],
    sleep_fn: Callable[[float], bool],
    left_stage: Callable[[], bool] = lambda: False,
    now_fn: Callable[[], float] = time.perf_counter,
    log_fn: Callable[[str], None] | None = None,
) -> RhythmSessionResult:
    """Listen only while this game is active. A failed stream ends audio ownership."""
    replay = RhythmAudioReplay()
    played = 0

    def result(outcome: str) -> RhythmSessionResult:
        return RhythmSessionResult(replay.rounds, played, replay.avg_demo_sec, outcome)

    if is_stopped():
        return result("stopped")
    if not window_alive():
        return result("window_lost")
    if not hwnd:
        return result("audio_unavailable")

    def unavailable(exc: Exception) -> RhythmSessionResult:
        if log_fn is not None:
            log_fn(f"节奏挑战音频监听中断（{exc}）。")
        return result("audio_unavailable")

    real_clock = now_fn is time.perf_counter
    with ExitStack() as stack:
        try:
            detector = StreamingCueDetector()
            capture = stack.enter_context(ProcessLoopback(hwnd, is_stopped=is_stopped))
        except (OSError, ValueError) as exc:
            return unavailable(exc)
        started = last_signal = now_fn()
        packet_end: float | None = None
        next_screen_check = started + .5
        while not is_stopped():
            if not window_alive():
                return result("window_lost")
            now = now_fn()
            last_cue = replay.last_boundary if replay.last_boundary is not None else started
            if now - last_signal > 2.0 or now - last_cue > _CUE_TIMEOUT:
                return result("audio_unavailable")
            if packet_end is not None and now - packet_end > .100:
                # Do not dispatch cached keys after a dead stream or a stall.
                return result("audio_unavailable")

            if replay.pending and replay.pending[0][0] <= now + _DISPATCH_GUARD:
                due, key = replay.pending.popleft()
                while (remaining := due - now_fn()) > 0:
                    if is_stopped():
                        return result("stopped")
                    if real_clock and remaining < .001:
                        continue
                    delay = max(.0001, remaining - .001) if real_clock else remaining
                    if not sleep_fn(delay):
                        return result("stopped")
                if is_stopped():
                    return result("stopped")
                if not window_alive():
                    return result("window_lost")
                # A stalled OS or controller must not cause a burst of old keys.
                now = now_fn()
                if packet_end is not None and now - packet_end > .100:
                    return result("audio_unavailable")
                if now - due <= _STALE_KEY and tap_key(key):
                    played += 1
                continue

            # The game may stay open after the player leaves the stage.
            # Check for its normal HUD only away from key deadlines.
            if now >= next_screen_check and (not replay.pending or replay.pending[0][0] > now + .100):
                if left_stage():
                    return result("completed")
                next_screen_check = now + .5
                continue

            try:
                for timestamp, frames in capture.packets():
                    if is_stopped():
                        return result("stopped")
                    packet_end = timestamp + len(frames) / SAMPLE_RATE
                    if np.any(frames):
                        last_signal = now_fn()
                    for cue in detector.feed(timestamp, frames):
                        replay.accept(cue, observed_at=now_fn(), guard_sec=_DISPATCH_GUARD)
                        if replay.finished:
                            return result("completed")
                    if replay.pending and replay.pending[0][0] <= now_fn() + _DISPATCH_GUARD:
                        break
            except OSError as exc:
                return unavailable(exc)
            if replay.pending and replay.pending[0][0] <= now_fn() + _DISPATCH_GUARD:
                continue
            if not sleep_fn(.003):
                return result("stopped")
    return result("stopped")

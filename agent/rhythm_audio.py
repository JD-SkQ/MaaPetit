"""Streaming audio recognition and bar replay for the Galactic Bazaar rhythm game."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from fractions import Fraction
import os
from pathlib import Path
from statistics import median
import time
import wave

import numpy as np
from scipy import signal

from windows_loopback import ProcessLoopback, SAMPLE_RATE


# Runtime templates are local recordings/extracts. There is no song-specific timing table.
PROFILE_FILES = {
    "opening_tick": ("countdown_2.wav",),
    "remember": ("round.wav",),
    "dance": ("action.wav",),
    "A": ("key_a.wav",),
    "D": ("key_b.wav",),
    "W": ("key_c.wav",),
    "end": ("end.wav",),
}
KEYS = frozenset(("A", "D", "W"))
REMEMBER_MATCH_THRESHOLD = 0.67

# Short leading windows keep the action-cue recognition delay below the first tap.
# Values are (window length, limit on where the window can end, minimum correlation).
MATCH_WINDOWS = {
    "opening_tick": (0.042, 0.075, 0.72),
    "remember": (0.080, 0.14, 0.55),
    "dance": (0.047, 0.10, 0.65),
    "A": (0.065, 0.16, 0.61),
    "D": (0.065, 0.14, 0.64),
    "W": (0.075, 0.13, 0.54),
    "end": (0.12, 0.13, 0.88),
}


@dataclass(frozen=True)
class _Template:
    kind: str
    offset: int
    clip: np.ndarray
    norm: float
    threshold: float


@dataclass(frozen=True)
class AudioCue:
    time: float
    kind: str
    score: float


class AudioProfile:
    def __init__(self, sample_rate: int, templates: tuple[_Template, ...]):
        self.sample_rate = sample_rate
        self.factor = max(1, round(sample_rate / 11000))
        self.rate = sample_rate / self.factor
        self.filter = signal.butter(5, (170, min(2500, self.rate * 0.45)),
                                    btype="bandpass", fs=sample_rate, output="sos")
        self.templates = templates
        self.remember_tail: _Template | None = None

    @classmethod
    def load(cls, directory: Path, *, sample_rate: int = SAMPLE_RATE) -> AudioProfile:
        profile = cls(sample_rate, ())
        templates = []
        for kind, files in PROFILE_FILES.items():
            seconds, attack, threshold = MATCH_WINDOWS[kind]
            for file in files:
                path = directory / file
                if kind == "opening_tick" and not path.is_file():
                    continue
                with wave.open(str(path), "rb") as source:
                    if source.getsampwidth() != 2 or not source.getnframes():
                        raise ValueError(f"{file} 需要 16 位 PCM WAV")
                    channels, rate = source.getnchannels(), source.getframerate()
                    pcm = source.readframes(min(source.getnframes(), 2 * rate))
                raw = np.frombuffer(pcm, dtype="<i2").reshape(-1, channels)
                mono = raw.mean(axis=1) / 32768.0
                ratio = Fraction(sample_rate, rate)
                if ratio != 1:
                    mono = signal.resample_poly(mono, ratio.numerator, ratio.denominator)
                filtered = signal.sosfilt(profile.filter, mono)[::profile.factor]
                width = round(seconds * profile.rate)
                end = min(len(filtered), round(attack * profile.rate))
                if end < width:
                    raise ValueError(f"{file} 的有效音频太短")
                squares = np.r_[0.0, np.cumsum(filtered[:end] ** 2)]
                offset = int(np.argmax(squares[width:] - squares[:-width]))
                clip = filtered[offset:offset + width].astype(np.float32)
                norm = float(np.linalg.norm(clip))
                if norm <= .01:
                    raise ValueError(f"{file} 没有有效音量")
                templates.append(_Template(kind, offset, clip, norm, threshold))
                if kind == "remember" and len(filtered) >= round(.155 * profile.rate):
                    # Recover the first cue if loopback opens a few packets into it.
                    tail_start = round(.103 * profile.rate)
                    tail = filtered[tail_start:tail_start + round(.045 * profile.rate)].astype(np.float32)
                    tail_norm = float(np.linalg.norm(tail))
                    if tail_norm > .025:
                        profile.remember_tail = _Template(kind, tail_start, tail, tail_norm, .76)
        profile.templates = tuple(templates)
        return profile

    @classmethod
    def local(cls) -> AudioProfile:
        override = os.environ.get("MAAPETIT_RHYTHM_AUDIO_DIR")
        default = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "MaaPetit" / "rhythm_audio"
        return cls.load(Path(override) if override else default)


class StreamingCueDetector:
    """Detect attack waveforms on a shared sample clock, including across packet boundaries."""

    def __init__(self, profile: AudioProfile):
        self.profile = profile
        self.latency = max(len(t.clip) + t.offset for t in profile.templates)
        self.settle = round(0.028 * profile.rate)
        self.origin: float | None = None
        self._reset()

    def _reset(self):
        self.samples_in = self.buffer_start = self.next_onset = 0
        self.filter_state = np.zeros((len(self.profile.filter), 2))
        self.buffer = np.empty(0, dtype=np.float32)
        self.pending: list[tuple[int, str, float]] = []
        self.last_emitted: dict[str, int] = {}
        self.entry_prefix = np.empty(0, dtype=np.float32) if self.profile.remember_tail else None

    @staticmethod
    def _score(audio: np.ndarray, template: _Template) -> tuple[np.ndarray, np.ndarray]:
        body = signal.correlate(audio, template.clip, mode="valid")
        squares = np.r_[0.0, np.cumsum(audio.astype(np.float64) ** 2)]
        width = len(template.clip)
        energy = np.sqrt(np.maximum(squares[width:] - squares[:-width], 1e-10))
        return body / (np.maximum(energy, template.norm * .06) * template.norm), body

    def feed(self, timestamp: float, frames: np.ndarray) -> list[AudioCue]:
        if not len(frames):
            return []
        profile = self.profile
        if self.origin is None or abs(timestamp - self.origin - self.samples_in / profile.sample_rate) > .065:
            self._reset()
            self.origin = timestamp
        mono = frames.astype(np.float32)
        if np.issubdtype(frames.dtype, np.integer):
            mono /= 32768.0
        if mono.ndim == 2:
            mono = mono.mean(axis=1)
        filtered, self.filter_state = signal.sosfilt(profile.filter, mono, zi=self.filter_state)
        data = filtered[(-self.samples_in % profile.factor)::profile.factor].astype(np.float32)
        self.samples_in += len(frames)
        self.buffer = np.concatenate((self.buffer, data))
        if self.entry_prefix is not None and profile.remember_tail is not None:
            tail = profile.remember_tail
            extent = tail.offset + len(tail.clip)
            remaining = extent - len(self.entry_prefix)
            self.entry_prefix = np.concatenate((self.entry_prefix, data[:remaining]))
            if len(self.entry_prefix) >= extent:
                score, dot = self._score(self.entry_prefix, tail)
                self.entry_prefix = None
                at = int(np.argmax(score))
                # An onset before the initial packet can only belong to the opening bar.
                if at < tail.offset and score[at] >= tail.threshold and dot[at] > .18 * tail.norm ** 2:
                    self.pending.append((at - tail.offset, "remember", float(score[at])))

        end = self.buffer_start + len(self.buffer) - self.latency - 1
        if end <= self.next_onset:
            return []
        # Include adjacent scores so a peak on either side of a packet boundary is tested.
        lo = max(0, self.next_onset - 1)
        for t in profile.templates:
            start = lo + t.offset - self.buffer_start
            stop = end + t.offset + len(t.clip) + 1 - self.buffer_start
            score, body = self._score(self.buffer[start:stop], t)
            peaks = signal.find_peaks(score, height=t.threshold)[0]
            for i in peaks:
                when = lo + int(i)
                if self.next_onset <= when < end and body[i] > .03 * t.norm ** 2:
                    confidence = float(score[i])
                    kind = "remember_candidate" if t.kind == "remember" and confidence < REMEMBER_MATCH_THRESHOLD else t.kind
                    self.pending.append((when, kind, confidence))
        self.next_onset = end
        trim = max(0, self.next_onset - 1 - self.buffer_start)
        self.buffer = self.buffer[trim:].copy()
        self.buffer_start += trim

        # Competing key matches share one group. Strong and weak matches of the
        # remember cue also compete so a nearby weaker peak cannot restart a round.
        groups: dict[str, list[tuple[int, str, float]]] = {}
        for item in self.pending:
            kind = item[1]
            category = "key" if kind in KEYS else kind.removesuffix("_candidate")
            groups.setdefault(category, []).append(item)
        self.pending.clear()
        result = []
        for category, candidates in groups.items():
            candidates.sort()
            while candidates:
                when, _, _ = candidates[0]
                if end - when < self.settle:
                    self.pending.extend(candidates)
                    break
                near = [item for item in candidates if item[0] - when < self.settle]
                candidates = candidates[len(near):]
                at, kind, score = max(near, key=lambda item: item[2])
                cooldown = round((.065 if category == "key" else .20) * profile.rate)
                if category not in self.last_emitted or at - self.last_emitted[category] >= cooldown:
                    self.last_emitted[category] = at
                    result.append(AudioCue(self.origin + at / profile.rate, kind, score))
        return sorted(result, key=lambda e: e.time)


class RhythmAudioReplay:
    """Only demo-bar key cues schedule input; feedback from our presses is ignored."""

    def __init__(self):
        self.play_durations: deque[float] = deque(maxlen=5)
        self.opening_ticks: deque[float] = deque(maxlen=3)
        self.total_demo_sec = 0.0
        self.remember_time: float | None = None
        self.dance_time: float | None = None
        self.notes: list[tuple[float, str]] = []
        self.pending: deque[tuple[float, str]] = deque()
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
        gaps = np.diff([*self.opening_ticks, self.remember_time])
        interval = float(np.mean(gaps))
        if .29 <= interval <= .8 and max(abs(gaps - interval)) <= .05 and abs(duration - 7 * interval) <= .09:
            return interval
        return 0.0

    def accept(self, cue: AudioCue) -> None:
        if self.finished:
            return
        t, kind = cue.time, cue.kind
        if kind == "end" and (self.remember_time is not None or self.last_boundary is not None):
            self.finished = True
            self.pending.clear()
            return
        if kind == "opening_tick" and self.remember_time is None:
            self.opening_ticks.append(t)
        elif kind in ("remember", "remember_candidate"):
            if kind == "remember_candidate":
                # Only use weaker matches near the observed end of the player's turn.
                if self.dance_time is None or not self.play_durations:
                    return
                if abs(t - self.dance_time - median(self.play_durations)) > .10:
                    return
            if self.remember_time is not None and t - self.remember_time < .20:
                return
            if self.dance_time is not None:
                self.play_durations.append(t - self.dance_time)
            self.remember_time = self.last_boundary = t
            self.dance_time = None
            self.notes.clear()
            self.pending.clear()
        elif kind in KEYS and self.remember_time is not None and self.dance_time is None:
            offset = t - self.remember_time
            if offset >= .11 and (not self.notes or offset - self.notes[-1][0] >= .06):
                self.notes.append((offset, kind))
        elif kind == "dance" and self.remember_time is not None and self.dance_time is None:
            duration = t - self.remember_time
            opening_delay = self._opening_delay(duration)
            self.total_demo_sec += duration
            self.dance_time = self.last_boundary = t
            self.rounds += 1
            self.pending.extend((t + opening_delay + offset, key) for offset, key in self.notes if offset < duration)


def run_audio_rhythm_session(adapter, controller, profile: AudioProfile, *,
                             sleep_fn, is_stopped, log_fn=None):
    """Open the game's loopback when the opening caption appears."""
    from rhythm_vision import RhythmSessionResult, _precision_wait, tap_rhythm_key

    detector = StreamingCueDetector(profile)
    replay = RhythmAudioReplay()
    played = 0
    now = time.perf_counter
    capture = ProcessLoopback(adapter.hwnd)
    try:
        capture.__enter__()
    except OSError as error:
        if log_fn:
            log_fn(f"节奏挑战音频监听不可用，将沿用视觉识别（{error}）。")
        return None
    outcome = "stopped"
    try:
        started = now()
        if log_fn:
            log_fn("已开启游戏进程音频监听。")
        while not is_stopped():
            if not adapter.window_alive():
                outcome = "window_lost"
                break
            for timestamp, frames in capture.packets():
                for cue in detector.feed(timestamp, frames):
                    previous_rounds = replay.rounds
                    previous_remember = replay.remember_time
                    replay.accept(cue)
                    if log_fn and replay.remember_time != previous_remember:
                        log_fn("听到「记住当前动作」音效，开始记录示范键音。")
                    if log_fn and replay.rounds > previous_rounds:
                        sequence = "".join(key for _, key in replay.notes) or "(无)"
                        log_fn(f"听到「一起跳」音效，第 {replay.rounds} 轮回放键序 {sequence}。")
                if replay.finished:
                    break
            if replay.finished:
                outcome = "completed"
                if log_fn:
                    log_fn("已识别舞蹈结尾音，结束游戏音频监听。")
                break
            if now() - (replay.last_boundary or started) > 15.0:
                outcome = "audio_timeout"
                if log_fn:
                    log_fn("连续 15 秒未收到有效舞蹈提示音，结束游戏音频监听。")
                break
            wait = .007
            if replay.pending:
                target, key = replay.pending[0]
                remaining = target - now()
                if remaining <= .002:
                    replay.pending.popleft()
                    if remaining >= -.075 and tap_rhythm_key(
                        adapter, controller, key, now_fn=now, sleep_fn=sleep_fn,
                        is_stopped=is_stopped, real_clock=True,
                    ):
                        played += 1
                    continue
                if remaining <= .013:
                    if not _precision_wait(target, now_fn=now, sleep_fn=sleep_fn,
                                           is_stopped=is_stopped, real_clock=True):
                        break
                    continue
                wait = min(wait, remaining)
            if not sleep_fn(wait):
                break
    except OSError as error:
        outcome = "audio_error"
        if log_fn:
            log_fn(f"游戏音频监听已中断（{error}）。")
    finally:
        capture.__exit__(None, None, None)
    return RhythmSessionResult(replay.rounds, played, replay.avg_demo_sec, outcome)

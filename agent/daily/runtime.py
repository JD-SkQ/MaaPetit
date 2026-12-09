from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import time as _wall_time
from typing import Iterable, Sequence

from diagnostics import FailureEvidence
from game_keys import DEFAULTS, GameKeys, parse_key
from game_view import DisplayProfile, GameViewport, REFERENCE_VIEWPORT, display_profile, require_game_frame
from message_log import write_message
from navigation.controller import ForegroundInput, scroll_controller, swipe_controller
from task_control import active_session, task_time
from telemetry import record_perf_sample

ROOT = Path(__file__).resolve().parents[2]
RESOURCE = ROOT / "resource"
FULL_ROI = (0, 0, 1280, 720)


@dataclass(frozen=True)
class OCRHit:
    text: str
    box: tuple[int, int, int, int]
    score: float = 1.0

    @property
    def center(self) -> tuple[int, int]:
        x, y, w, h = self.box
        return (x + w // 2, y + h // 2)


def _normalize_box(box) -> tuple[int, int, int, int] | None:
    if box is None:
        return None
    if hasattr(box, "x") and hasattr(box, "y") and hasattr(box, "w") and hasattr(box, "h"):
        return (int(box.x), int(box.y), int(box.w), int(box.h))
    if isinstance(box, (list, tuple)) and len(box) == 4:
        return (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
    return None


def _extract_ocr_hits(detail) -> list[OCRHit]:
    if detail is None:
        return []
    hits: list[OCRHit] = []
    candidates = getattr(detail, "filtered_results", None) or getattr(detail, "all_results", None)
    if candidates:
        for item in candidates:
            text = getattr(item, "text", None)
            box = _normalize_box(getattr(item, "box", None))
            score = float(getattr(item, "score", 1.0) or 1.0)
            if isinstance(item, dict):
                text = item.get("text", text)
                box = _normalize_box(item.get("box")) or box
                score = float(item.get("score", score) or 1.0)
            if text and box and box[2] > 0 and box[3] > 0:
                hits.append(OCRHit(text=str(text).strip(), box=box, score=score))
        if hits:
            return hits
    best = getattr(detail, "best_result", None)
    if best is not None:
        text = getattr(best, "text", None)
        box = _normalize_box(getattr(best, "box", None))
        score = float(getattr(best, "score", 1.0) or 1.0)
        if text and box and box[2] > 0 and box[3] > 0:
            hits.append(OCRHit(text=str(text).strip(), box=box, score=score))
            return hits
    raw = getattr(detail, "raw_detail", None)
    if isinstance(raw, dict):
        for bucket_name in ("filtered", "all"):
            bucket = raw.get(bucket_name)
            if isinstance(bucket, list):
                for item in bucket:
                    if not isinstance(item, dict):
                        continue
                    text = item.get("text")
                    box = _normalize_box(item.get("box"))
                    score = float(item.get("score", 1.0) or 1.0)
                    if text and box and box[2] > 0 and box[3] > 0:
                        hits.append(OCRHit(text=str(text).strip(), box=box, score=score))
                if hits:
                    return hits
    return hits


class Runtime:
    display_profile = DisplayProfile.WINDOWED
    frame_viewport: GameViewport | None = None
    _viewport_generation: int | None = None

    def __init__(self, context, *, allow_background: bool = False):
        self.context = context
        session = active_session()
        self.display_profile = session.display_profile if session else display_profile(context)
        bg_setting = bool(session.background_mode()) if session is not None else False
        self.allow_background = bool(allow_background and bg_setting)
        if session is not None:
            session._allow_background = self.allow_background
        self.controller = session.controller if session else context.tasker.controller
        self.game_keys = GameKeys(context)
        self._evidence = session.evidence if session else FailureEvidence()
        self._input: ForegroundInput | None = None
        from .ui import GameUI
        self.ui = GameUI(self, RESOURCE)

    @property
    def stopped(self) -> bool:
        session = active_session()
        if session is not None:
            return session.stopped()
        return bool(self.context.tasker.stopping)

    def _sync_session_background(self) -> None:
        session = active_session()
        if session is not None:
            session._allow_background = self.allow_background

    def _foreground_guard(self, *, require_foreground: bool = False) -> None:
        session = active_session()
        if session is not None:
            session._allow_background = self.allow_background
            use_bg = self.allow_background and not require_foreground
            session.wait(require_foreground=not use_bg, allow_background=use_bg)

    def _use_background_input(self) -> bool:
        if not self.allow_background:
            return False
        adapter = self._foreground_input()
        return (not adapter.foreground()) and adapter.capturable()

    def _foreground_input(self) -> ForegroundInput:
        if self._input is None:
            self._input = ForegroundInput(
                self.controller,
                lambda: self.stopped,
                bindings=self.game_keys,
            )
        return self._input

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            self._sync_session_background()
            task_time.sleep(seconds)

    def log(self, text: str, *, detail: bool = False, ui_text: str | None = None, after_stop: bool = False) -> None:
        stopped = self.stopped
        display = None if detail or (stopped and not after_stop) else (text if ui_text is None else ui_text)
        saved = write_message(text, display)
        if stopped:
            # 停止后 run_task 不再执行，改走 agent 标准输出，客户端日志面板同样会显示。
            if display:
                print(display, flush=True)
        elif display or not saved:
            self.context.run_task(
                "MaaPetit_Daily_Message",
                {"MaaPetit_Daily_Message": {"focus": {"Node.Action.Starting": display if saved else text}}},
            )

    def capture(self, *, stop_on_bad_frame: bool = True):
        session = active_session()
        if session is not None:
            session._allow_background = self.allow_background
            session.wait(allow_background=self.allow_background)
        self.frame_viewport = None
        t0 = _wall_time.perf_counter()
        job = self.controller.post_screencap()
        job.wait()
        frame = self.controller.cached_image if job.succeeded else None
        elapsed_ms = (_wall_time.perf_counter() - t0) * 1000.0
        if session is not None and stop_on_bad_frame:
            viewport = session.validate_frame(frame)
        else:
            viewport = require_game_frame(frame, self.display_profile)
        normalized = viewport.normalize(frame)
        generation = session.generation if session is not None else None
        if session is not None:
            session.evidence.remember_frame(normalized, generation)
        self.frame_viewport = viewport
        self._viewport_generation = generation
        record_perf_sample("capture", elapsed_ms, frame_wh=viewport.frame_size)
        return normalized

    @property
    def capture_vertical_scale(self) -> float:
        return self.frame_viewport.vertical_scale if self.frame_viewport is not None else 1.0

    def _input_viewport(self) -> GameViewport:
        if self.display_profile == DisplayProfile.WINDOWED:
            return REFERENCE_VIEWPORT
        session = active_session()
        if self.frame_viewport is None or (session is not None and self._viewport_generation != session.generation):
            self.capture()
        assert self.frame_viewport is not None
        return self.frame_viewport

    def move(self, x: int, y: int) -> bool:
        self._foreground_guard(require_foreground=True)
        cx, cy = self._input_viewport().to_capture(x, y)
        return bool(self.controller.post_touch_move(cx, cy).wait().succeeded)

    def click(self, x: int, y: int, *, post_delay: float = 0.45, hold_alt: bool = False) -> bool:
        self._foreground_guard()
        viewport = self._input_viewport()
        cx, cy = viewport.to_capture(x, y)
        if self._use_background_input():
            succeeded = bool(
                self._foreground_input().click_window_pos(
                    cx, cy, with_cursor_pos=True, hold_alt=hold_alt, ref_size=viewport.frame_size,
                )
            )
        elif (
            hold_alt
            and callable(getattr(self.controller, "post_key_down", None))
            and callable(getattr(self.controller, "post_key_up", None))
        ):
            alt_vk = 0x12  # VK_MENU (18)
            gk = getattr(self, "game_keys", None)
            if gk is not None:
                try:
                    binding = gk.get("cursor")
                    if binding is not None and getattr(binding, "kind", "key") != "mouse":
                        alt_vk = int(binding.code)
                except Exception:
                    pass
            key_down_attempted = False
            raised = False
            try:
                key_down_attempted = True
                self.controller.post_key_down(alt_vk).wait()
                self.sleep(0.08)
                succeeded = bool(self.controller.post_click(cx, cy).wait().succeeded)
                self.sleep(0.03)
            except BaseException:
                raised = True
                raise
            finally:
                if key_down_attempted:
                    try:
                        self.controller.post_key_up(alt_vk).wait()
                    except Exception:
                        if not raised:
                            raise
        else:
            succeeded = bool(self.controller.post_click(cx, cy).wait().succeeded)
        if succeeded and post_delay > 0:
            self.sleep(post_delay)
        return succeeded

    def click_box(self, box: Sequence[int], *, post_delay: float = 0.45) -> bool:
        norm = _normalize_box(box)
        if norm is None:
            return False
        x, y, w, h = norm
        return self.click(x + w // 2, y + h // 2, post_delay=post_delay)

    def swipe(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        *,
        duration_ms: int = 160,
        end_hold_ms: int = 300,
        post_delay: float = 0.35,
    ) -> bool:
        self._foreground_guard()
        viewport = self._input_viewport()
        sx1, sy1 = viewport.to_capture(x1, y1)
        sx2, sy2 = viewport.to_capture(x2, y2)
        if self._use_background_input():
            succeeded = bool(
                self._foreground_input().swipe_window_pos(
                    (sx1, sy1),
                    (sx2, sy2),
                    duration_ms=max(80, int(duration_ms)),
                    end_hold_ms=max(0, int(end_hold_ms)),
                    ref_size=viewport.frame_size,
                )
            )
        else:
            adapter = self._input
            if adapter is None:
                try:
                    adapter = self._foreground_input()
                except Exception:
                    adapter = None
            succeeded = bool(
                swipe_controller(
                    self.controller,
                    (sx1, sy1),
                    (sx2, sy2),
                    duration_ms=max(80, int(duration_ms)),
                    end_hold_ms=max(0, int(end_hold_ms)),
                    stopped=lambda: self.stopped,
                    ready=(adapter.foreground if adapter is not None else None),
                    release_fallback=(lambda: adapter.force_release_mouse(0)) if adapter is not None else None,
                )
            )
        if succeeded and post_delay > 0:
            self.sleep(post_delay)
        return succeeded

    def scroll(
        self,
        x: int,
        y: int,
        *,
        dx: int = 0,
        dy: int = -120,
        steps: int = 1,
        step_interval: float = 0.025,
        post_delay: float = 0.25,
    ) -> bool:
        self._foreground_guard()
        viewport = self._input_viewport()
        sx, sy = viewport.to_capture(x, y)
        if self._use_background_input():
            succeeded = bool(
                self._foreground_input().scroll_window_pos(
                    sx,
                    sy,
                    int(dx),
                    int(dy),
                    steps=max(1, int(steps)),
                    step_interval=float(step_interval),
                    ref_size=viewport.frame_size,
                )
            )
        else:
            adapter = self._input
            if adapter is None:
                try:
                    adapter = self._foreground_input()
                except Exception:
                    adapter = None
            succeeded = bool(
                scroll_controller(
                    self.controller,
                    sx,
                    sy,
                    int(dx),
                    int(dy),
                    steps=max(1, int(steps)),
                    step_interval=float(step_interval),
                    stopped=lambda: self.stopped,
                    ready=(adapter.foreground if adapter is not None else None),
                )
            )
        if succeeded and post_delay > 0:
            self.sleep(post_delay)
        return succeeded

    def press_key(
        self,
        target: str | int,
        *,
        post_delay: float = 0.4,
        allow_brief_focus: bool = False,
    ) -> bool:
        self._foreground_guard()
        use_bg = self._use_background_input()
        if isinstance(target, int):
            if use_bg:
                adapter = self._foreground_input()
                succeeded = bool(
                    adapter.pulse_key_brief_focus(target)
                    if allow_brief_focus
                    else adapter.click_window_key(target)
                )
            else:
                succeeded = bool(self.controller.post_click_key(target).wait().succeeded)
        else:
            binding = self.game_keys.get(target) if target in DEFAULTS else parse_key(target)
            if binding.kind == "mouse":
                self._foreground_guard(require_foreground=True)
                succeeded = self._foreground_input().click_mouse(binding.code)
            elif use_bg:
                adapter = self._foreground_input()
                succeeded = bool(
                    adapter.pulse_key_brief_focus(binding.code)
                    if allow_brief_focus
                    else adapter.click_window_key(binding.code)
                )
            else:
                succeeded = bool(self.controller.post_click_key(binding.code).wait().succeeded)
        if succeeded and post_delay > 0:
            self.sleep(post_delay)
        return succeeded

    def hold_key(self, target: str, seconds: float) -> bool:
        self._sync_session_background()
        duration = float(seconds)
        if duration <= 0:
            return self.press_key(target, post_delay=0.0)
        adapter = self._foreground_input()
        if target in DEFAULTS:
            adapter.hold(target, duration)
            return True
        binding = parse_key(target)
        adapter._down(binding)
        try:
            adapter.wait(duration)
        finally:
            adapter._up(binding)
        return True

    def key(self, name: str, post_delay: float = 0.0) -> bool:
        return self.press_key(name, post_delay=post_delay)

    def hold(self, name: str, seconds: float) -> bool:
        return self.hold_key(name, seconds)

    def ocr(
        self,
        *,
        roi: Sequence[int] = FULL_ROI,
        expected: Sequence[str] | None = None,
        frame=None,
    ) -> list[OCRHit]:
        image = self.capture() if frame is None else frame
        override = {
            "MaaPetit_Daily_OCR": {
                "roi": [int(v) for v in roi],
                "expected": list(expected) if expected else [".*"],
            }
        }
        t0 = _wall_time.perf_counter()
        detail = self.context.run_recognition("MaaPetit_Daily_OCR", image, override)
        record_perf_sample("ocr", (_wall_time.perf_counter() - t0) * 1000.0)
        return _extract_ocr_hits(detail)

    def find_text(
        self,
        patterns: str | Iterable[str],
        *,
        roi: Sequence[int] = FULL_ROI,
        frame=None,
        exact: bool = False,
        regex: bool = False,
        ignore_case: bool = False,
    ) -> OCRHit | None:
        pattern_list = [patterns] if isinstance(patterns, str) else list(patterns)
        if not pattern_list:
            return None
        hits = self.ocr(roi=roi, frame=frame)
        flags = re.IGNORECASE if ignore_case else 0
        for pattern in pattern_list:
            if ignore_case and not regex:
                pattern = pattern.casefold()
            for hit in hits:
                if regex:
                    if re.search(pattern, hit.text, flags=flags):
                        return hit
                    continue
                text = hit.text.casefold() if ignore_case else hit.text
                matches = text == pattern if exact else pattern in text
                if matches:
                    return hit
        return None

    def click_text(
        self,
        patterns: str | Iterable[str],
        *,
        roi: Sequence[int] = FULL_ROI,
        post_delay: float = 0.65,
        frame=None,
        exact: bool = False,
        regex: bool = False,
    ) -> OCRHit | None:
        hit = self.find_text(patterns, roi=roi, frame=frame, exact=exact, regex=regex)
        if hit is None:
            return None
        if self.click_box(hit.box, post_delay=post_delay):
            return hit
        return None

    def wait_for_text(
        self,
        patterns: str | Iterable[str],
        *,
        roi: Sequence[int] = FULL_ROI,
        timeout: float = 5.0,
        interval: float = 0.45,
        exact: bool = False,
        regex: bool = False,
    ) -> OCRHit | None:
        self._sync_session_background()
        deadline = task_time.monotonic() + max(0.1, float(timeout))
        while not self.stopped:
            hit = self.find_text(patterns, roi=roi, exact=exact, regex=regex)
            if hit is not None:
                return hit
            self._sync_session_background()
            if task_time.monotonic() >= deadline:
                return None
            self.sleep(interval)
        return None

    def find_template(
        self,
        templates: str | Sequence[str],
        *,
        roi: Sequence[int] = FULL_ROI,
        threshold: float = 0.8,
        frame=None,
    ) -> tuple[int, int, int, int] | None:
        self._sync_session_background()
        tpl_list = [templates] if isinstance(templates, str) else list(templates)
        image_root = RESOURCE / "image"
        existing = [tpl for tpl in tpl_list if (image_root / tpl).is_file()]
        if not existing:
            return None
        image = self.capture() if frame is None else frame
        override = {
            "MaaPetit_UITemplate": {
                "custom_recognition_param": {
                    "roi": [int(v) for v in roi],
                    "template": existing,
                    "threshold": threshold,
                }
            }
        }
        detail = self.context.run_recognition("MaaPetit_UITemplate", image, override)
        if detail and detail.hit:
            return _normalize_box(getattr(detail, "box", None))
        return None

    def diagnostic(self, category: str, reason: str, image=None, details=None):
        return self._evidence.save(category, reason, image=image, details=details)


class Executors(Runtime):
    pass

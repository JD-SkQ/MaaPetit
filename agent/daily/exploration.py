"""Resident assist loop for 《星布谷地》(Petit Planet), starting with auto-dialogue.

Design follows MaaNikki's resident exploration architecture:
- Uses `ForegroundSession.coalesce_stop_queries()` and `background_observation()` so
  switching away from the game never triggers focus-loss popups or steals focus.
- Runs on a lightweight `PeriodicSchedule` (0.20s foreground / 0.50s background
  when idle, temporarily boosting to 0.05s foreground / 0.10s background once
  dialogue triggers until the dialogue bubble disappears).
- Detects 《星布谷地》's exact dialogue bubble (warm cream interior + text +
  top-right `”` watermark), pauses immediately whenever right-side charcoal
  dialogue choice pills or the bottom 3-dot waiting indicator (`○ ○ ○`) are
  present, and advances both:
  1. Ready lines (bouncing cream/gold teardrop), and
  2. Typing-in-progress lines (no bottom indicator yet) to speed up text reveal.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
import re
import time as wall_time

import cv2
import numpy as np

from client_config import node_action_params
from daily.runtime import RESOURCE, Runtime
from game_view import DisplayProfile, GameFrameSizeError, require_game_frame, scale_bottom_anchored_roi
from navigation.controller import ForegroundInput, scroll_controller, swipe_controller
from navigation.models import GameWindowClosed
from scheduling import PeriodicSchedule
from task_control import TaskStopped, active_session


# Normalized 1280x720 ROIs calibrated from launch-day 《星布谷地》 screenshots.
# Dialogue bubble interior: warm cream rounded box.
BUBBLE_INTERIOR_ROI = (360, 535, 560, 145)
# Subtle quotation mark watermark on the top-right shoulder of the dialogue bubble.
QUOTE_ROI = (890, 512, 52, 42)
# Right-side column where dialogue choice capsules appear (supports 1-6+ stacked options).
CHOICE_ROI = (820, 60, 420, 430)
# Bouncing teardrop indicator (cream hollow peak at y=690..705, golden dip at y=696..711).
ARROW_ROI = (615, 682, 50, 36)
# Closing-line 3 golden dots indicator (centered at x=618..664, y=669..685).
DOTS_ROI = (605, 662, 70, 33)

MIN_BUBBLE_CREAM_RATIO = 0.62
MIN_BUBBLE_TEXT_RATIO = 0.003

QUOTE_SQ_THRESHOLD = 0.95
QUOTE_CC_THRESHOLD = 0.88
ARROW_SQ_THRESHOLD = 0.91
ARROW_CC_THRESHOLD = 0.72
DOTS_SQ_THRESHOLD = 0.91
DOTS_CC_THRESHOLD = 0.75

# Calibrated 1280x720 ROIs for `[F]` interact prompt column (actual game labels from TagButtonInfoData).
INTERACT_F_ROI = (830, 340, 50, 180)
PICKUP_PILL_X = 865
PICKUP_PILL_W = 220
INTERACT_F_CC_THRESHOLD = 0.84
INTERACT_F_SQ_THRESHOLD = 0.86
PICKUP_TEXT_CC_THRESHOLD = 0.86
PICKUP_TEXT_SQ_THRESHOLD = 0.88
PICKUP_LABEL_PICK = "拾取"
PICKUP_LABEL_HARVEST = "采摘"
PICKUP_LABEL_SNOWBALL = "拾取雪球"
DEFAULT_PICKUP_EXACT_LABELS: tuple[str, ...] = (PICKUP_LABEL_PICK,)
DEFAULT_DIALOGUE_CHOICE_BLACKLIST: tuple[str, ...] = (
    # 友邻（邻居）日常互动菜单
    "聊一聊",
    "闲聊",
    "聊天",
    "送礼",
    "赠礼",
    "送礼物",
    "送份礼物",
    "赠送礼物",
    "友邻服饰",
    "换装",
    "搬家",
    "定居",
    "邀请入住",
    "一起散步",
    "邀你同行",
    "合影",
    # 功能 NPC / 商店 / 传送菜单
    "星海旅行",
    "星海航行",
    "去星海",
    "去星空街市",
    "星空街市",
    "返回星球",
    "逛街",
    "商店",
    "购买",
    "买点什么",
    "买东西",
    "出售",
    "卖东西",
    "菜价",
    "开石",
    "扩建",
    "改造",
    "兑换",
    # 友邻与功能菜单常见收尾项
    "没什么事",
    "有其他的事",
    "下次再说",
    "下次再来",
    "先不了",
    "再见",
    # 进食确认对话，避免自动对话误点继续食用浪费食物
    "继续食用",
    "确定食用",
    "确认食用",
)
_KEYWORD_SPLIT_RE = re.compile(r"[,，、;；\s]+")
_PICKUP_SEP_RE = re.compile(r"[\s·•:：]+")
_CHOICE_NORM_RE = re.compile(r"[\s·•:：，,。.!！?？~～…]+")


def _normalize_pickup_text(text: str) -> str:
    return _PICKUP_SEP_RE.sub("", text or "")


def _normalize_choice_text(text: str) -> str:
    return _CHOICE_NORM_RE.sub("", text or "")


def parse_pickup_keywords(raw: str | Iterable[str] | None) -> tuple[str, ...]:
    """Parse comma/space/顿号-separated pickup filter keywords into a deduplicated tuple."""
    if raw is None:
        return ()
    tokens = _KEYWORD_SPLIT_RE.split(raw) if isinstance(raw, str) else list(raw)
    result: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        if not isinstance(token, str):
            continue
        cleaned = _normalize_pickup_text(token)
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return tuple(result)


def parse_dialogue_choice_keywords(raw: str | Iterable[str] | None) -> tuple[str, ...]:
    """Parse comma/space/顿号-separated dialogue-choice blacklist keywords into a deduplicated tuple."""
    if raw is None:
        return ()
    tokens = _KEYWORD_SPLIT_RE.split(raw) if isinstance(raw, str) else list(raw)
    result: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        if not isinstance(token, str):
            continue
        cleaned = _normalize_choice_text(token)
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return tuple(result)


def match_dialogue_choice_blacklist(
    texts: Iterable[str],
    blacklist: Iterable[str],
) -> str | None:
    """Return the first blacklisted keyword hit by any visible choice text line, else None."""
    norm_rules = [(_normalize_choice_text(kw), kw) for kw in blacklist if isinstance(kw, str)]
    norm_rules = [(nkw, raw) for nkw, raw in norm_rules if nkw]
    if not norm_rules:
        return None
    for text in texts:
        if not isinstance(text, str):
            continue
        norm = _normalize_choice_text(text)
        if not norm:
            continue
        for nkw, raw in norm_rules:
            if nkw in norm:
                return raw
    return None


def choice_menu_roi(
    choice_boxes: Iterable[tuple[int, int, int, int]],
    fallback: tuple[int, int, int, int] = CHOICE_ROI,
    *,
    pad: int = 6,
) -> tuple[int, int, int, int]:
    """Build a tight 1280x720 OCR ROI spanning all detected choice capsules."""
    boxes = [b for b in choice_boxes if b and len(b) == 4 and b[2] > 0 and b[3] > 0]
    if not boxes:
        return fallback
    x0 = max(0, min(b[0] for b in boxes) - pad)
    y0 = max(0, min(b[1] for b in boxes) - pad)
    x1 = min(1280, max(b[0] + b[2] for b in boxes) + pad)
    y1 = min(720, max(b[1] + b[3] for b in boxes) + pad)
    if x1 <= x0 or y1 <= y0:
        return fallback
    return (int(x0), int(y0), int(x1 - x0), int(y1 - y0))


@dataclass(frozen=True)
class PickupHit:
    kind: str  # "template" | "ocr"
    label: str
    y: int
    cc_score: float = 1.0
    sq_score: float = 1.0
    box: tuple[int, int, int, int] | None = None


class PickupDetector:
    """Fast (<0.5ms) detector for 《星布谷地》 `[F]` interact prompts with sub-toggle & keyword filtering."""

    def __init__(
        self,
        image_root: Path = RESOURCE / "image" / "exploration",
        *,
        exact_labels: Iterable[str] = DEFAULT_PICKUP_EXACT_LABELS,
        blacklist: Iterable[str] = (),
        extra_whitelist: Iterable[str] = (),
    ):
        self._image_root = image_root
        self._f_tpl = self._load_bgr("interact_f.png")
        self._pickup_tpl = self._load_bgr("pickup_text.png")
        self._exact_labels: tuple[str, ...] = ()
        self._blacklist: tuple[str, ...] = ()
        self._extra_whitelist: tuple[str, ...] = ()
        self._last_rejected_sig: np.ndarray | None = None
        self._last_rejected_at: float = 0.0
        self.configure_filter(
            exact_labels=exact_labels,
            blacklist=blacklist,
            extra_whitelist=extra_whitelist,
        )

    def configure_filter(
        self,
        *,
        exact_labels: Iterable[str] = DEFAULT_PICKUP_EXACT_LABELS,
        blacklist: Iterable[str] = (),
        extra_whitelist: Iterable[str] = (),
    ) -> None:
        self._exact_labels = parse_pickup_keywords(exact_labels)
        self._blacklist = parse_pickup_keywords(blacklist)
        self._extra_whitelist = parse_pickup_keywords(extra_whitelist)
        self.reset_cache()

    @property
    def exact_labels(self) -> tuple[str, ...]:
        return self._exact_labels

    @property
    def blacklist(self) -> tuple[str, ...]:
        return self._blacklist

    @property
    def extra_whitelist(self) -> tuple[str, ...]:
        return self._extra_whitelist

    def is_blacklisted(self, label: str) -> bool:
        norm = _normalize_pickup_text(label)
        return bool(norm) and any(bad in norm for bad in self._blacklist)

    def is_whitelisted(self, label: str) -> bool:
        norm = _normalize_pickup_text(label)
        if not norm or self.is_blacklisted(norm):
            return False
        if norm in self._exact_labels:
            return True
        return any(kw in norm for kw in self._extra_whitelist)

    def _load_bgr(self, filename: str) -> np.ndarray | None:
        path = self._image_root / filename
        if not path.is_file():
            return None
        raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        return np.ascontiguousarray(raw) if raw is not None and raw.ndim == 3 else None

    @property
    def ready(self) -> bool:
        return self._f_tpl is not None or self._pickup_tpl is not None

    @staticmethod
    def _match_bgr(crop: np.ndarray, tpl: np.ndarray) -> tuple[float, float, int, int]:
        if crop.shape[0] < tpl.shape[0] or crop.shape[1] < tpl.shape[1]:
            return (0.0, 0.0, 0, 0)
        cc_map = cv2.matchTemplate(crop, tpl, cv2.TM_CCOEFF_NORMED)
        _, cc_val, _, cc_loc = cv2.minMaxLoc(cc_map)
        lx, ly = int(cc_loc[0]), int(cc_loc[1])
        patch = crop[ly : ly + tpl.shape[0], lx : lx + tpl.shape[1]]
        sq_val = float(cv2.matchTemplate(patch, tpl, cv2.TM_SQDIFF_NORMED)[0, 0])
        return (1.0 - sq_val, float(cc_val), lx, ly)

    @staticmethod
    def _has_trailing_pill_text(crop: np.ndarray, lx: int, ly: int, th: int) -> bool:
        """Return True if the charcoal interact pill continues with text after `拾取`.

        In `pickup_text.png` (80x34), `拾取` spans x=17..55 and x=56..79 is dark charcoal
        fill (~BGR [43, 46, 54]). Checking in-pill columns beyond x=58 distinguishes bare
        `[F] 拾取` (even on bright snow backgrounds) from extended prompts like `[F] 拾取雪球`.
        """
        x1 = lx + 58
        x2 = min(crop.shape[1], lx + 124)
        if x2 - x1 < 8:
            return False
        top = crop[max(0, ly + 1) : min(crop.shape[0], ly + 5), x1:x2]
        bot = crop[max(0, ly + th - 5) : min(crop.shape[0], ly + th - 1), x1:x2]
        mid = crop[max(0, ly + 5) : min(crop.shape[0], ly + th - 5), x1:x2]
        if top.size == 0 or bot.size == 0 or mid.size == 0:
            return False

        def _charcoal_cols(band: np.ndarray) -> np.ndarray:
            b = band[:, :, 0].astype(np.int16)
            g = band[:, :, 1].astype(np.int16)
            r = band[:, :, 2].astype(np.int16)
            mask = (np.abs(b - 43) <= 22) & (np.abs(g - 46) <= 22) & (np.abs(r - 54) <= 22)
            return mask.mean(axis=0) >= 0.5

        in_pill_cols = _charcoal_cols(top) & _charcoal_cols(bot)
        if not np.any(in_pill_cols):
            return False
        pill_mid = mid[:, in_pill_cols]
        cream_ink = (
            (pill_mid[:, :, 0] >= 160)
            & (pill_mid[:, :, 1] >= 180)
            & (pill_mid[:, :, 2] >= 185)
        )
        return int(cream_ink.sum()) >= 12

    @staticmethod
    def _pill_sig(frame: np.ndarray, fy: int) -> np.ndarray:
        y1 = max(0, fy - 20)
        y2 = min(720, fy + 20)
        crop = frame[y1:y2, 875:1055]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, (36, 10), interpolation=cv2.INTER_AREA).astype(np.int16)

    def reset_cache(self) -> None:
        self._last_rejected_sig = None
        self._last_rejected_at = 0.0

    @staticmethod
    def _pill_row_hits(row_hits: list) -> list:
        """Keep the leftmost contiguous OCR cluster belonging to the `[F]` interact pill."""
        if len(row_hits) <= 1:
            return row_hits
        pill_hits = [row_hits[0]]
        prev_box = getattr(row_hits[0], "box", None)
        for hit in row_hits[1:]:
            box = getattr(hit, "box", None)
            if prev_box and len(prev_box) >= 4 and box and len(box) >= 4:
                gap = box[0] - (prev_box[0] + prev_box[2])
                if gap > 24:
                    break
            pill_hits.append(hit)
            prev_box = box
        return pill_hits

    def detect(self, frame: np.ndarray | None, runtime: Runtime | None = None) -> PickupHit | None:
        if frame is None or frame.ndim != 3 or frame.shape[0] < 720 or frame.shape[1] < 1280:
            return None
        if not self._exact_labels and not self._extra_whitelist:
            return None

        fy = 445
        f_matched = False
        if self._f_tpl is not None:
            fx, fy0, fw, fh = INTERACT_F_ROI
            sq_f, cc_f, _, ly = self._match_bgr(frame[fy0 : fy0 + fh, fx : fx + fw], self._f_tpl)
            if cc_f < INTERACT_F_CC_THRESHOLD or sq_f < INTERACT_F_SQ_THRESHOLD:
                self.reset_cache()
                return None
            fy = fy0 + ly + self._f_tpl.shape[0] // 2
            f_matched = True

        # Fast template path (<0.4ms) for bare `[F] 拾取` only; extended labels like `[F] 拾取雪球`
        # carry trailing cream ink inside the pill and must fall through to exact OCR evaluation.
        if self._pickup_tpl is not None and self.is_whitelisted(PICKUP_LABEL_PICK):
            ry = max(0, fy - 26)
            rh = min(52, 720 - ry)
            crop = frame[ry : ry + rh, PICKUP_PILL_X : PICKUP_PILL_X + PICKUP_PILL_W]
            sq_p, cc_p, lx_p, ly_p = self._match_bgr(crop, self._pickup_tpl)
            if (
                cc_p >= PICKUP_TEXT_CC_THRESHOLD
                and sq_p >= PICKUP_TEXT_SQ_THRESHOLD
                and not self._has_trailing_pill_text(crop, lx_p, ly_p, self._pickup_tpl.shape[0])
            ):
                self.reset_cache()
                return PickupHit(
                    "template",
                    PICKUP_LABEL_PICK,
                    fy,
                    cc_score=cc_p,
                    sq_score=sq_p,
                    box=(PICKUP_PILL_X, ry, PICKUP_PILL_W, rh),
                )

        # Safe OCR fallback ONLY when `[F]` badge is confirmed and pill changed since last rejected prompt.
        if f_matched and runtime is not None:
            now = wall_time.monotonic()
            sig = self._pill_sig(frame, fy)
            if (
                self._last_rejected_sig is not None
                and (now - self._last_rejected_at) < 1.5
                and float(np.abs(sig - self._last_rejected_sig).mean()) < 4.5
            ):
                return None
            ocr_y = max(0, fy - 24)
            ocr_h = min(48, 720 - ocr_y)
            hits = runtime.ocr(roi=(875, ocr_y, 195, ocr_h), frame=frame)
            row_hits = [
                h
                for h in hits
                if getattr(h, "text", "").strip()
                and (
                    not getattr(h, "box", None)
                    or len(h.box) < 4
                    or abs((h.box[1] + h.box[3] / 2.0) - fy) <= 18.0
                )
            ]
            row_hits.sort(
                key=lambda h: h.box[0] if getattr(h, "box", None) and len(h.box) >= 4 else 0
            )
            pill_hits = self._pill_row_hits(row_hits)
            combined_label = _normalize_pickup_text("".join(h.text for h in pill_hits))
            if combined_label and (
                self.is_blacklisted(combined_label)
                or any(self.is_blacklisted(h.text) for h in pill_hits)
            ):
                self._last_rejected_sig = sig
                self._last_rejected_at = now
                return None
            if combined_label and self.is_whitelisted(combined_label):
                self.reset_cache()
                return PickupHit("ocr", combined_label, fy, box=pill_hits[0].box if pill_hits else None)
            self._last_rejected_sig = sig
            self._last_rejected_at = now
        return None


@dataclass(frozen=True)
class DialogueHit:
    kind: str  # "choice" | "teardrop" | "typing" | "waiting"
    template: str
    sq_score: float
    cc_score: float
    box: tuple[int, int, int, int] | None = None
    choice_count: int = 0
    choice_boxes: tuple[tuple[int, int, int, int], ...] = ()


class DialogueDetector:
    """Fast (~1ms) background-invariant detector for 《星布谷地》 dialogue states."""

    def __init__(
        self,
        image_root: Path = RESOURCE / "image" / "dialogue",
        *,
        vertical_scale_fn: Callable[[], float] | None = None,
    ):
        self._image_root = image_root
        self._vertical_scale_fn = vertical_scale_fn
        self._quote_template: tuple[str, np.ndarray, np.ndarray] | None = None
        self._arrow_templates: list[tuple[str, np.ndarray, np.ndarray]] = []
        self._dots_templates: list[tuple[str, np.ndarray, np.ndarray]] = []
        self._scaled_templates: dict[
            float,
            tuple[
                tuple[str, np.ndarray, np.ndarray] | None,
                list[tuple[str, np.ndarray, np.ndarray]],
                list[tuple[str, np.ndarray, np.ndarray]],
            ],
        ] = {}
        self._load_templates()

    def _load_one(self, filename: str) -> tuple[str, np.ndarray, np.ndarray] | None:
        path = self._image_root / filename
        if not path.is_file():
            return None
        raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.ndim != 3:
            return None
        if raw.shape[2] == 4:
            bgr = np.ascontiguousarray(raw[:, :, :3])
            alpha = np.ascontiguousarray(raw[:, :, 3])
        else:
            bgr = np.ascontiguousarray(raw[:, :, :3])
            alpha = np.full(bgr.shape[:2], 255, dtype=np.uint8)
        return (filename, bgr, alpha)

    def _load_templates(self) -> None:
        self._quote_template = self._load_one("bubble_quote.png")
        for name in ("continue_cream.png", "continue_gold.png"):
            item = self._load_one(name)
            if item is not None:
                self._arrow_templates.append(item)
        item = self._load_one("continue_dots.png")
        if item is not None:
            self._dots_templates.append(item)

    def _resolve_vertical_scale(self, vertical_scale: float | None) -> float:
        if vertical_scale is None:
            scale_fn = getattr(self, "_vertical_scale_fn", None)
            vertical_scale = scale_fn() if callable(scale_fn) else 1.0
        v = max(0.5, min(1.5, float(vertical_scale)))
        return 1.0 if abs(v - 1.0) < 1e-4 else round(v, 4)

    @staticmethod
    def _scale_template_vertical(
        item: tuple[str, np.ndarray, np.ndarray],
        vertical_scale: float,
    ) -> tuple[str, np.ndarray, np.ndarray]:
        name, bgr, alpha = item
        if abs(vertical_scale - 1.0) < 1e-6:
            return item
        th, tw = bgr.shape[:2]
        sh = max(2, int(round(th * vertical_scale)))
        if sh == th:
            return item
        interp = cv2.INTER_AREA if sh < th else cv2.INTER_LINEAR
        # Premultiply BGR by alpha before vertical resizing so unmasked transparent border
        # pixels cannot bleed into edge weights of subtle watermarks like `bubble_quote.png`.
        af = (alpha.astype(np.float32) / 255.0)[:, :, None]
        premul = cv2.resize(bgr.astype(np.float32) * af, (tw, sh), interpolation=interp)
        ra_f = cv2.resize(af[:, :, 0], (tw, sh), interpolation=interp)
        safe_a = np.where(ra_f > 1e-4, ra_f, 1.0)[:, :, None]
        sbgr = np.clip(np.round(premul / safe_a), 0, 255).astype(np.uint8)
        salpha = np.where(ra_f >= 0.75, 255, 0).astype(np.uint8)
        if not np.any(salpha):
            salpha = np.where(ra_f >= 0.5, 255, 0).astype(np.uint8)
        return (name, np.ascontiguousarray(sbgr), np.ascontiguousarray(salpha))

    def _templates_for_scale(
        self,
        vertical_scale: float,
    ) -> tuple[
        tuple[str, np.ndarray, np.ndarray] | None,
        list[tuple[str, np.ndarray, np.ndarray]],
        list[tuple[str, np.ndarray, np.ndarray]],
    ]:
        if abs(vertical_scale - 1.0) < 1e-6:
            return (self._quote_template, self._arrow_templates, self._dots_templates)
        cache = getattr(self, "_scaled_templates", None)
        if cache is None:
            cache = {}
            self._scaled_templates = cache
        cached = cache.get(vertical_scale)
        if cached is not None:
            return cached
        quote = (
            self._scale_template_vertical(self._quote_template, vertical_scale)
            if self._quote_template is not None
            else None
        )
        arrows = [self._scale_template_vertical(item, vertical_scale) for item in self._arrow_templates]
        dots = [self._scale_template_vertical(item, vertical_scale) for item in self._dots_templates]
        scaled = (quote, arrows, dots)
        if len(cache) >= 8:
            cache.clear()
        cache[vertical_scale] = scaled
        return scaled

    @property
    def ready(self) -> bool:
        return bool(self._quote_template or self._arrow_templates or self._dots_templates)

    @staticmethod
    def _match_masked(crop: np.ndarray, bgr: np.ndarray, alpha: np.ndarray) -> tuple[float, float]:
        if crop.shape[0] < bgr.shape[0] or crop.shape[1] < bgr.shape[1]:
            return (0.0, 0.0)
        sq_res = cv2.matchTemplate(crop, bgr, cv2.TM_SQDIFF_NORMED, mask=alpha)
        sq_score = 1.0 - float(cv2.minMaxLoc(sq_res)[0])
        cc_res = cv2.matchTemplate(crop, bgr, cv2.TM_CCOEFF_NORMED, mask=alpha)
        cc_res = np.nan_to_num(cc_res, nan=0.0, posinf=0.0, neginf=0.0)
        cc_score = float(cv2.minMaxLoc(cc_res)[1])
        return (sq_score, cc_score)

    def _match_bubble_quote(
        self,
        frame: np.ndarray,
        *,
        vertical_scale: float = 1.0,
    ) -> tuple[float, float] | None:
        quote_tpl, _, _ = self._templates_for_scale(vertical_scale)
        if quote_tpl is None:
            return None
        qx, qy, qw, qh = scale_bottom_anchored_roi(QUOTE_ROI, vertical_scale, pad_y=4)
        crop = frame[qy : qy + qh, qx : qx + qw]
        _, bgr, alpha = quote_tpl
        sq, cc = self._match_masked(crop, bgr, alpha)
        if sq >= QUOTE_SQ_THRESHOLD and cc >= QUOTE_CC_THRESHOLD:
            return (sq, cc)
        return None

    @staticmethod
    def _has_cream_bubble_body(frame: np.ndarray, *, vertical_scale: float = 1.0) -> bool:
        x, y, w, h = scale_bottom_anchored_roi(BUBBLE_INTERIOR_ROI, vertical_scale)
        box = frame[y : y + h, x : x + w]
        b = box[:, :, 0].astype(np.int16)
        g = box[:, :, 1].astype(np.int16)
        r = box[:, :, 2].astype(np.int16)
        # Warm cream background (median BGR ~ [212, 234, 236]).
        cream = (
            (b >= 190) & (b <= 238)
            & (g >= 215) & (g <= 252)
            & (r >= 220) & (r <= 254)
            & (r >= b + 10)
        )
        if float(cream.mean()) < MIN_BUBBLE_CREAM_RATIO:
            return False
        # Accept any colored narration/dialogue text (dark brown, warm light brown,
        # green, cyan, gold) by measuring non-cream ink pixels inside the bubble.
        ink = np.maximum(np.maximum(np.abs(b - 212), np.abs(g - 234)), np.abs(r - 236)) > 35
        return float(ink.mean()) >= MIN_BUBBLE_TEXT_RATIO

    @staticmethod
    def _extract_pill_boxes(
        mask: np.ndarray,
        *,
        min_h: int,
        max_h: int,
        min_row_px: int = 32,
    ) -> list[tuple[int, int, int, int]]:
        """Extract capsule bounding boxes from a flat UI-color mask, splitting thin 3D-scenery bridges."""
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        boxes: list[tuple[int, int, int, int]] = []
        for i in range(1, count):
            x, y, w, h, area = stats[i]
            if w < 85:
                continue
            if min_h <= h <= max_h and area / float(w * h) >= 0.50:
                boxes.append((int(x), int(y), int(w), int(h)))
                continue
            if h > max_h or area / float(w * h) < 0.50:
                # Shaded 3D scenery (e.g. dark wall shadows behind shop options) can produce a
                # narrow vertical iso-contour ribbon bridging stacked pills or merging a pill into
                # the background. Prune narrow bridge rows inside this component and re-segment.
                comp = labels[y : y + h, x : x + w] == i
                thin_rows = comp.sum(axis=1) < min_row_px
                if not np.any(thin_rows):
                    continue
                pruned = comp.astype(np.uint8)
                pruned[thin_rows, :] = 0
                sub_count, _, sub_stats, _ = cv2.connectedComponentsWithStats(pruned)
                for j in range(1, sub_count):
                    sx, sy, sw, sh, sarea = sub_stats[j]
                    if sw >= 85 and min_h <= sh <= max_h and sarea / float(sw * sh) >= 0.50:
                        boxes.append((int(x + sx), int(y + sy), int(sw), int(sh)))
        return boxes

    @classmethod
    def _find_choice_pills(
        cls,
        frame: np.ndarray,
        *,
        vertical_scale: float = 1.0,
    ) -> list[tuple[int, int, int, int]]:
        """Detect right-side dialogue choice capsules (golden quest pills & charcoal normal pills).

        Golden quest pills (solid BGR ~ [106, 211, 244] with dark text) are prioritized
        ahead of charcoal normal pills (solid BGR ~ [42, 46, 53] with white text).
        """
        cx, cy, cw, ch = CHOICE_ROI
        roi = frame[cy : cy + ch, cx : cx + cw]
        b = roi[:, :, 0].astype(np.int16)
        g = roi[:, :, 1].astype(np.int16)
        r = roi[:, :, 2].astype(np.int16)
        min_h = max(20, int(round(30 * vertical_scale)))
        max_h = max(min_h + 10, int(round(96 * vertical_scale)))
        found: list[tuple[int, int, int, int, int]] = []

        # 1. Golden quest / task completion pills (e.g. "家具做好了！", "关于友邻服饰。").
        # Tight tolerance (±4 around flat UI fill [106, 211, 244]) keeps the capsule cleanly
        # separated from shaded yellow 3D scenery (like cottage doors) behind it.
        gold = ((np.abs(b - 106) <= 4) & (np.abs(g - 211) <= 4) & (np.abs(r - 244) <= 4)).astype(np.uint8)
        for x, y, w, h in cls._extract_pill_boxes(gold, min_h=min_h, max_h=max_h):
            patch = roi[y : y + h, x : x + w]
            dark = (patch[:, :, 0] < 120) & (patch[:, :, 1] < 120) & (patch[:, :, 2] < 130)
            if float(dark.mean()) >= 0.015:
                found.append((0, int(x + cx), int(y + cy), int(w), int(h)))

        # 2. Standard charcoal choice pills (1-line and 2-line).
        # Tight tolerance (±5 around flat UI fill [42, 46, 53]) plus thin-bridge pruning keeps
        # stacked choice pills cleanly separated from dark shaded 3D interiors (e.g. Glen's shop).
        charcoal = ((np.abs(b - 42) <= 5) & (np.abs(g - 46) <= 5) & (np.abs(r - 53) <= 5)).astype(np.uint8)
        for x, y, w, h in cls._extract_pill_boxes(charcoal, min_h=min_h, max_h=max_h):
            patch = roi[y : y + h, x : x + w]
            white = (patch[:, :, 0] > 190) & (patch[:, :, 1] > 190) & (patch[:, :, 2] > 190)
            if float(white.mean()) >= 0.015:
                found.append((1, int(x + cx), int(y + cy), int(w), int(h)))

        found.sort(key=lambda item: (item[0], item[2]))
        return [(x, y, w, h) for _, x, y, w, h in found]

    def _has_waiting_dots(self, frame: np.ndarray, *, vertical_scale: float = 1.0) -> bool:
        """Detect the 3-dot waiting wave (`○ ○ ○`) that cannot be sped up with F.

        Uses both animation-invariant blob geometry (3 aligned dots inside the
        blank bottom-center strip of the bubble) and the `continue_dots.png` template.
        """
        bx, by, bw, bh = scale_bottom_anchored_roi((610, 666, 62, 22), vertical_scale, pad_y=3)
        crop = frame[by : by + bh, bx : bx + bw]
        b = crop[:, :, 0].astype(np.int16)
        g = crop[:, :, 1].astype(np.int16)
        r = crop[:, :, 2].astype(np.int16)
        diff = np.maximum(np.maximum(np.abs(b - 212), np.abs(g - 234)), np.abs(r - 236))
        min_dh = max(5, int(round(8 * vertical_scale)))
        max_dh = max(min_dh + 4, int(round(18 * vertical_scale)))
        min_area = max(24, int(round(50 * vertical_scale)))
        count, _, stats, _ = cv2.connectedComponentsWithStats((diff > 25).astype(np.uint8))
        dots = [
            (stats[i][0], stats[i][1], stats[i][2], stats[i][3])
            for i in range(1, count)
            if 8 <= stats[i][2] <= 18 and min_dh <= stats[i][3] <= max_dh and stats[i][4] >= min_area
        ]
        if len(dots) >= 3:
            ys = [d[1] for d in dots]
            if max(ys) - min(ys) <= 4:
                return True

        dx, dy, dw, dh = scale_bottom_anchored_roi(DOTS_ROI, vertical_scale, pad_y=4)
        dots_crop = frame[dy : dy + dh, dx : dx + dw]
        _, _, dots_templates = self._templates_for_scale(vertical_scale)
        for _, bgr, alpha in dots_templates:
            sq, cc = self._match_masked(dots_crop, bgr, alpha)
            if sq >= DOTS_SQ_THRESHOLD and cc >= DOTS_CC_THRESHOLD:
                return True
        return False

    def detect(
        self,
        frame: np.ndarray | None,
        *,
        include_waiting: bool = False,
        vertical_scale: float | None = None,
    ) -> DialogueHit | None:
        if frame is None or getattr(frame, "ndim", 0) != 3 or frame.shape[0] < 720 or frame.shape[1] < 1280:
            return None
        v_scale = self._resolve_vertical_scale(vertical_scale)
        if not self._has_cream_bubble_body(frame, vertical_scale=v_scale):
            return None
        quote_scores = self._match_bubble_quote(frame, vertical_scale=v_scale)
        if self._quote_template is not None and quote_scores is None:
            return None
        # Return choice pills first so Exploration can click or pause per user setting.
        pills = self._find_choice_pills(frame, vertical_scale=v_scale)
        if pills:
            return DialogueHit(
                "choice",
                f"choice_{len(pills)}",
                1.0,
                1.0,
                box=pills[0],
                choice_count=len(pills),
                choice_boxes=tuple(pills),
            )
        # Pause cleanly on the 3-dot waiting indicator (`○ ○ ○`).
        if self._has_waiting_dots(frame, vertical_scale=v_scale):
            if include_waiting:
                return DialogueHit("waiting", "continue_dots.png", 1.0, 1.0)
            return None

        ax, ay, aw, ah = scale_bottom_anchored_roi(ARROW_ROI, v_scale, pad_y=4)
        arrow_crop = frame[ay : ay + ah, ax : ax + aw]
        _, arrow_templates, _ = self._templates_for_scale(v_scale)
        best_arrow: DialogueHit | None = None
        for name, bgr, alpha in arrow_templates:
            sq, cc = self._match_masked(arrow_crop, bgr, alpha)
            if sq >= ARROW_SQ_THRESHOLD and cc >= ARROW_CC_THRESHOLD:
                hit = DialogueHit("teardrop", name, sq, cc)
                if best_arrow is None or (hit.cc_score, hit.sq_score) > (best_arrow.cc_score, best_arrow.sq_score):
                    best_arrow = hit
        if best_arrow is not None:
            return best_arrow

        # Confirmed dialogue bubble with text, no choice pills, and no 3-dot wait:
        # press advance key to speed up text reveal.
        if quote_scores is not None:
            return DialogueHit("typing", "bubble_quote.png", quote_scores[0], quote_scores[1])
        return None


class Exploration(Runtime):
    """Resident assist runner invoked by `MaaPetit_Exploration`."""

    # Unified harmonic polling grid (0.10s base + 0.035s coalescing) keeps IPC
    # screencaps capped at <=10 Hz when idle even when all 11 assist toggles are enabled.
    # Once auto-dialogue triggers, it temporarily boosts to a harmonic 0.05s (fg) / 0.10s (bg)
    # burst cadence until the dialogue bubble disappears.
    COALESCE_WINDOW = 0.035
    FOREGROUND_INTERVAL = 0.20
    BACKGROUND_INTERVAL = 0.50
    DIALOGUE_ACTIVE_INTERVAL = 0.05
    DIALOGUE_ACTIVE_BG_INTERVAL = 0.10
    DIALOGUE_BURST_GRACE = 0.35
    PICKUP_INTERVAL = 0.20
    PICKUP_COOLDOWN = 0.24
    FISHING_INTERVAL = 0.10
    FISHING_COOLDOWN = 0.80
    AUTO_EAT_INTERVAL = 0.60
    AUTO_EAT_COOLDOWN = 4.20
    AUTO_EAT_VERIFY_DELAY = 0.55
    AUTO_EAT_RETRY_COOLDOWN = 1.00
    AUTO_EAT_BACKOFF_STREAK = 4
    AUTO_EAT_GUARD = 2.40
    AUTO_JUMP_INTERVAL = 0.10
    AUTO_JUMP_COOLDOWN = 0.55
    AUTO_CATCH_INTERVAL = 0.10
    AUTO_CATCH_COOLDOWN = 0.75
    AUTO_BUG_INTERVAL = 0.10
    AUTO_BUG_COOLDOWN = 0.75
    RHYTHM_INTERVAL = 0.10
    RHYTHM_COOLDOWN = 2.0
    COOKING_INTERVAL = 0.20
    COOKING_MENU_INTERVAL = 0.10
    COOKING_ARMED_INTERVAL = 0.05
    COOKING_COOLDOWN = 0.40
    COOKING_SKIP_COOLDOWN = 0.18
    COOKING_STAGE2_COOLDOWN = 0.10
    COOKING_STAGE2_BG_COOLDOWN = 0.25
    COOKING_MENU_ARM_WINDOW = 8.0
    COOKING_POST_SKIP_WINDOW = 10.0
    FOOTPRINTS_INTERVAL = 0.60
    FOOTPRINTS_COOLDOWN = 1.60
    ENCYCLOPEDIA_INTERVAL = 0.60
    ENCYCLOPEDIA_COOLDOWN = 1.60
    TYPING_COOLDOWN = 0.12
    TEARDROP_COOLDOWN = 0.14
    CHOICE_COOLDOWN = 0.16
    SAME_TEARDROP_RETRY_GUARD = 0.45
    SAME_CHOICE_RETRY_GUARD = 0.48
    CLOSING_LINE_GUARD = 1.0
    TYPING_RETRY_GUARD = 1.2

    def __init__(self, context):
        super().__init__(context)
        self._detector = DialogueDetector(vertical_scale_fn=lambda: self.capture_vertical_scale)
        self._pickup = PickupDetector()
        self._fishing_vision = None
        self._food_vision = None
        self._tongs_vision = None
        self._bug_vision = None
        self._rhythm_vision = None
        self._cooking_vision = None
        self._collection_vision = None
        self._tool_tab_tpl: np.ndarray | None = None
        self._last_frame_size_error: str | None = None

    @staticmethod
    def _bubble_text_sig(
        frame: np.ndarray | None,
        vertical_scale: float = 1.0,
    ) -> np.ndarray | None:
        if frame is None or frame.ndim != 3 or frame.shape[0] < 720 or frame.shape[1] < 1280:
            return None
        x, y, w, h = scale_bottom_anchored_roi((370, 540, 530, 128), vertical_scale)
        crop = frame[y : y + h, x : x + w]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, (64, 16), interpolation=cv2.INTER_AREA).astype(np.int16)

    @staticmethod
    def _sig_changed(prev: np.ndarray | None, curr: np.ndarray | None) -> bool:
        if prev is None or curr is None:
            return True
        return float(np.abs(prev - curr).mean()) >= 3.5

    @staticmethod
    def _bubble_text_changed(prev: np.ndarray | None, curr: np.ndarray | None) -> bool:
        """Detect text changes inside the opaque cream bubble, including short 1-line pages.

        A single short line occupies only ~1.5-2.5% of the bubble interior, so replacing
        Page 1 with a different 1-line Page 2 can produce a whole-box mean diff of ~2.5
        (< 3.5) while still shifting dozens of local grid cells sharply (>= 12 gray levels).
        """
        if prev is None or curr is None:
            return True
        diff = np.abs(prev - curr)
        return float(diff.mean()) >= 3.5 or int(np.count_nonzero(diff >= 12)) >= 6

    @classmethod
    def _dialogue_poll_interval(
        cls,
        *,
        foreground: bool,
        can_bg_capture: bool,
        burst_active: bool,
    ) -> float:
        if burst_active:
            if foreground:
                return cls.DIALOGUE_ACTIVE_INTERVAL
            if can_bg_capture:
                return cls.DIALOGUE_ACTIVE_BG_INTERVAL
        return cls.FOREGROUND_INTERVAL if foreground else cls.BACKGROUND_INTERVAL

    def _feature_enabled(self, node: str, default: bool = True) -> bool:
        params = node_action_params(self.context, node)
        return bool(params.get("value", default))

    def _choice_mode(self) -> str:
        params = node_action_params(self.context, "MaaPetit_Assist_DialogueChoice")
        mode = str(params.get("mode", "first")).strip().lower()
        return mode if mode in {"first", "single", "pause"} else "first"

    def _choice_blacklist_config(self) -> tuple[bool, tuple[str, ...], tuple[str, ...]]:
        params = node_action_params(self.context, "MaaPetit_Assist_DialogueChoice")
        skip_npc_menu = bool(params.get("skip_npc_menu", True))
        custom_blacklist = parse_dialogue_choice_keywords(params.get("blacklist", ""))
        combined = parse_dialogue_choice_keywords((
            *(DEFAULT_DIALOGUE_CHOICE_BLACKLIST if skip_npc_menu else ()),
            *custom_blacklist,
        ))
        return (skip_npc_menu, custom_blacklist, combined)

    @staticmethod
    def _choice_menu_sig(
        frame: np.ndarray | None,
        roi: tuple[int, int, int, int],
    ) -> np.ndarray | None:
        if frame is None or frame.ndim != 3:
            return None
        rx, ry, rw, rh = roi
        if rw <= 0 or rh <= 0 or frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
            return None
        crop = frame[ry : ry + rh, rx : rx + rw]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, (48, 32), interpolation=cv2.INTER_AREA).astype(np.int16)

    def _should_skip_choice_menu(
        self,
        frame: np.ndarray,
        hit: DialogueHit,
        blacklist: tuple[str, ...],
        cache: dict[str, object],
    ) -> tuple[bool, str | None]:
        """Pause auto-selection when any visible dialogue choice hits the blacklist.

        Caches the OCR decision per visual signature of the choice capsule region so a paused
        neighbor/NPC menu incurs only one OCR call instead of running OCR every poll tick.
        """
        if not blacklist:
            return (False, None)
        boxes = hit.choice_boxes if hit.choice_boxes else ((hit.box,) if hit.box is not None else ())
        menu_roi = choice_menu_roi(boxes)
        sig = self._choice_menu_sig(frame, menu_roi)
        cached_sig = cache.get("sig")
        empty_streak = int(cache.get("empty_streak", 0))
        if (
            sig is not None
            and cached_sig is not None
            and empty_streak == 0
            and not self._sig_changed(cached_sig, sig)
        ):
            matched_cached = cache.get("matched")
            return (matched_cached is not None, matched_cached if isinstance(matched_cached, str) else None)

        ocr_hits = self.ocr(roi=menu_roi, frame=frame)
        texts = [h.text for h in ocr_hits if isinstance(h.text, str) and h.text.strip()]
        if not texts:
            next_empty = empty_streak + 1
            if next_empty < 2:
                # Choice capsules can appear 1 tick before text finishes fading in; wait 1 poll.
                cache["empty_streak"] = next_empty
                return (True, None)
            cache["sig"] = sig
            cache["matched"] = None
            cache["empty_streak"] = 0
            return (False, None)

        matched = match_dialogue_choice_blacklist(texts, blacklist)
        cache["sig"] = sig
        cache["matched"] = matched
        cache["empty_streak"] = 0
        return (matched is not None, matched)

    def _assist_pause(self, seconds: float) -> bool:
        deadline = wall_time.monotonic() + max(0.0, float(seconds))
        while True:
            if self.stopped:
                return False
            if self._input is not None and not self._input.window_alive():
                raise GameWindowClosed("连接的游戏窗口已经关闭，请重新连接。")
            remaining = deadline - wall_time.monotonic()
            if remaining <= 0:
                return True
            wall_time.sleep(min(0.05, remaining))

    def _capture_assist(self):
        self.frame_viewport = None
        job = self.controller.post_screencap()
        job.wait()
        if not job.succeeded:
            return None
        frame = self.controller.cached_image
        if frame is None or not frame.size:
            return None
        try:
            viewport = require_game_frame(frame, self.display_profile)
        except GameFrameSizeError as error:
            message = str(error)
            if message != self._last_frame_size_error:
                self._last_frame_size_error = message
                self.log(message)
            return None
        self._last_frame_size_error = None
        self.frame_viewport = viewport
        session = active_session()
        self._viewport_generation = session.generation if session is not None else None
        return viewport.normalize(frame)

    def _advance_dialogue(self, adapter: ForegroundInput, foreground: bool, *, prefer_bg_click: bool = False) -> bool:
        binding = self.game_keys.get("skip")
        if binding.kind == "mouse":
            if foreground:
                return adapter.click_mouse(binding.code, seconds=0.04)
            if binding.code == 0:
                return self._click_point(adapter, (640, 620), foreground=False, seconds=0.06)
            return False
        # Foreground uses native Maa key input (zero cursor movement).
        if foreground:
            return bool(self.controller.post_click_key(binding.code).wait().succeeded)
        # Background dialogue: prefer invisible window-scoped key first; fall back to
        # borrowed-cursor click on the dialogue bubble only if the key stops advancing.
        if prefer_bg_click:
            return self._click_point(adapter, (640, 620), foreground=False, seconds=0.06)
        return adapter.click_window_key(binding.code, self._assist_pause, seconds=0.06)

    def _click_choice(self, adapter: ForegroundInput, box: tuple[int, int, int, int], foreground: bool) -> bool:
        x, y, w, h = box
        return self._click_point(adapter, (x + w // 2, y + h // 2), foreground)

    def _click_point(
        self, adapter: ForegroundInput, point: tuple[int, int], foreground: bool, *, seconds: float = 0.05,
    ) -> bool:
        viewport = self._input_viewport()
        cx, cy = viewport.to_capture(*point)
        if foreground:
            return bool(self.controller.post_click(cx, cy).wait().succeeded)
        return adapter.click_window_pos(cx, cy, self._assist_pause, seconds=seconds, ref_size=viewport.frame_size)

    def _click_point_restore_cursor(
        self, adapter: ForegroundInput, point: tuple[int, int], foreground: bool, *, seconds: float = 0.04,
    ) -> bool:
        """Click a safe screen point and immediately restore the user's cursor position."""
        viewport = self._input_viewport()
        cx, cy = viewport.to_capture(*point)
        if not foreground:
            return adapter.click_window_pos(cx, cy, self._assist_pause, seconds=seconds, ref_size=viewport.frame_size)
        user32 = getattr(adapter, "user32", None)
        saved_pos: tuple[int, int] | None = None
        if user32 is not None and hasattr(user32, "GetCursorPos") and hasattr(user32, "SetCursorPos"):
            try:
                import ctypes
                from ctypes import wintypes

                pt = wintypes.POINT()
                if user32.GetCursorPos(ctypes.byref(pt)):
                    saved_pos = (int(pt.x), int(pt.y))
            except Exception:
                saved_pos = None
        try:
            return bool(self.controller.post_click(cx, cy).wait().succeeded)
        finally:
            if saved_pos is not None and user32 is not None:
                try:
                    user32.SetCursorPos(saved_pos[0], saved_pos[1])
                except Exception:
                    pass

    def _press_escape(self, adapter: ForegroundInput, foreground: bool) -> bool:
        if foreground:
            return bool(self.controller.post_click_key(27).wait().succeeded)
        return adapter.click_window_key(27, self._assist_pause, seconds=0.06)

    def _load_tool_tab_template(self) -> np.ndarray | None:
        if self._tool_tab_tpl is not None:
            return self._tool_tab_tpl
        path = RESOURCE / "image" / "fishing" / "tool_tab.png"
        if not path.is_file():
            return None
        raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if raw is not None and raw.ndim == 3:
            self._tool_tab_tpl = np.ascontiguousarray(raw)
        return self._tool_tab_tpl

    def _is_tab_hud_visible(self, frame: np.ndarray | None) -> bool | None:
        """Fast (<0.08ms) check for whether the 3D idle HUD (`Tab` tool badge) is visible.

        Returns True/False when the template is loaded, or None when unavailable.
        """
        if frame is None or frame.ndim != 3 or frame.shape[0] < 630 or frame.shape[1] < 1265:
            return None
        if self._fishing_vision is not None and self._fishing_vision.tool_tab_ready:
            return self._fishing_vision.is_tool_visible(frame)
        tpl = self._tool_tab_tpl
        if tpl is None:
            return None
        from fishing_vision import TOOL_TAB_CC_THRESHOLD, TOOL_TAB_SQ_THRESHOLD, tool_tab_match_scores

        cc, sq = tool_tab_match_scores(frame, tpl)
        return cc >= TOOL_TAB_CC_THRESHOLD and sq >= TOOL_TAB_SQ_THRESHOLD

    def _is_auto_eat_hud_clear(self, frame: np.ndarray | None, *, tab_visible: bool | None) -> bool:
        """确认常驻自动吃食物按 Z 前既未在使用工具（含抛竿），也未打开大地图/来电/菜单等界面。"""
        if frame is None:
            return False
        if tab_visible is False:
            return False
        from fishing_vision import (
            detect_friend_summary_popup,
            detect_incoming_call_popup,
            is_cast_line_active,
            is_map_overlay_frame,
        )

        fv = getattr(self, "_fishing_vision", None)
        if fv is not None:
            if is_cast_line_active(fv, frame):
                return False
            if getattr(fv, "rod_action_ready", False):
                is_act = getattr(fv, "is_fishing_rod_active", None)
                if callable(is_act) and is_act(frame):
                    return False
        if (
            is_map_overlay_frame(frame)
            or detect_incoming_call_popup(frame) is not None
            or detect_friend_summary_popup(frame) is not None
        ):
            return False
        detector = getattr(self, "_detector", None)
        return not (
            detector is not None and detector.ready and detector.detect(frame, include_waiting=True) is not None
        )

    def _assist_click(self, adapter: ForegroundInput, x: int, y: int, post_delay: float = 0.65) -> bool:
        if self.stopped or not adapter.foreground():
            return False
        ok = self._click_point(adapter, (x, y), True)
        if ok and post_delay > 0:
            self._assist_pause(post_delay)
        return ok

    def _assist_swipe(
        self,
        adapter: ForegroundInput,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        duration_ms: int = 160,
        post_delay: float = 0.25,
        *,
        end_hold_ms: int = 300,
    ) -> bool:
        if self.stopped or not adapter.foreground():
            return False
        viewport = self._input_viewport()
        ok = swipe_controller(
            self.controller,
            viewport.to_capture(x1, y1),
            viewport.to_capture(x2, y2),
            duration_ms=max(80, int(duration_ms)),
            end_hold_ms=max(0, int(end_hold_ms)),
            stopped=lambda: self.stopped,
            ready=adapter.foreground,
            sleep_fn=self._assist_pause,
            release_fallback=lambda: adapter.force_release_mouse(0),
        )
        if ok and post_delay > 0:
            self._assist_pause(post_delay)
        return ok

    def _assist_scroll(
        self,
        adapter: ForegroundInput,
        x: int,
        y: int,
        dy: int = -120,
        steps: int = 4,
        post_delay: float = 0.25,
    ) -> bool:
        if self.stopped or not adapter.foreground():
            return False
        sx, sy = self._input_viewport().to_capture(x, y)
        ok = scroll_controller(
            self.controller,
            sx,
            sy,
            0,
            int(dy),
            steps=max(1, int(steps)),
            stopped=lambda: self.stopped,
            ready=adapter.foreground,
            sleep_fn=self._assist_pause,
        )
        if ok and post_delay > 0:
            self._assist_pause(post_delay)
        return ok

    def _trigger_pickup(self, adapter: ForegroundInput, foreground: bool) -> bool:
        # 3D world interact (`F`) requires foreground focus in 《星布谷地》.
        if not foreground:
            return False
        binding = self.game_keys.get("interact")
        if binding.kind == "mouse":
            return adapter.click_mouse(binding.code, seconds=0.04)
        return bool(self.controller.post_click_key(binding.code).wait().succeeded)

    def _run_auto_reel(self, adapter: ForegroundInput, vision):
        """Reel a hooked fish with initial lift hold, red-line pulsing, and background support."""
        from coastal_vision import CoastalVision, detect_runtime_reticle
        from fishing_vision import run_reel_loop

        detect_reticle = None
        if getattr(self, "_coastal_reticle_vision", None) is None:
            try:
                cv_inst = CoastalVision()
                self._coastal_reticle_vision = cv_inst if cv_inst.reticle_ready else False
            except Exception:
                self._coastal_reticle_vision = False
        if self._coastal_reticle_vision:
            detect_reticle = lambda frame: detect_runtime_reticle(self._coastal_reticle_vision, self, frame)

        return run_reel_loop(
            adapter,
            vision,
            capture_frame=self._capture_assist,
            sleep_fn=self._assist_pause,
            is_stopped=lambda: self.stopped,
            now_fn=wall_time.monotonic,
            detect_dialogue=self._detector.detect if self._detector.ready else None,
            detect_reticle=detect_reticle,
            reel_timeout=45.0,
            allow_background=not adapter.capture_requires_foreground,
        )

    def _pickup_filter_config(self) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
        params = node_action_params(self.context, "MaaPetit_Assist_PickupFilter")
        allow_pick = bool(params.get("allow_pick", True))
        allow_harvest = bool(params.get("allow_harvest", False))
        if "allow_snowball" in params:
            allow_snowball = bool(params.get("allow_snowball", False))
        else:
            # Backward compatibility for configs saved with legacy skip_snowball.
            allow_snowball = not bool(params.get("skip_snowball", True))
        exact_labels: list[str] = []
        if allow_pick:
            exact_labels.append(PICKUP_LABEL_PICK)
        if allow_harvest:
            exact_labels.append(PICKUP_LABEL_HARVEST)
        if allow_snowball:
            exact_labels.append(PICKUP_LABEL_SNOWBALL)
        blacklist = parse_pickup_keywords(params.get("blacklist", ""))
        extra_whitelist = parse_pickup_keywords(params.get("whitelist", ""))
        return (tuple(exact_labels), blacklist, extra_whitelist)

    def run_assist(self) -> bool:
        dialogue_on = self._feature_enabled("MaaPetit_Assist_Dialogue", True)
        pickup_on = self._feature_enabled("MaaPetit_Assist_Pickup", False)
        fishing_on = self._feature_enabled("MaaPetit_Assist_Fishing", False)
        auto_eat_on = self._feature_enabled("MaaPetit_Assist_AutoEat", False)
        auto_jump_on = self._feature_enabled("MaaPetit_Assist_AutoJump", False)
        auto_catch_on = self._feature_enabled("MaaPetit_Assist_AutoCatch", False)
        auto_bug_on = self._feature_enabled("MaaPetit_Assist_AutoBug", False)
        rhythm_on = self._feature_enabled("MaaPetit_Assist_Rhythm", False)
        cooking_on = self._feature_enabled("MaaPetit_Assist_Cooking", False)
        footprints_on = self._feature_enabled("MaaPetit_Assist_Footprints", False)
        encyclopedia_on = self._feature_enabled("MaaPetit_Assist_Encyclopedia", False)
        if not any((
            dialogue_on,
            pickup_on,
            fishing_on,
            auto_eat_on,
            auto_jump_on,
            auto_catch_on,
            auto_bug_on,
            rhythm_on,
            cooking_on,
            footprints_on,
            encyclopedia_on,
        )):
            self.log("未开启任何辅助功能，常驻助手已退出。")
            return True
        if dialogue_on and not self._detector.ready:
            self.log("缺少自动对话识别模板（resource/image/dialogue/），自动对话将跳过。")
            dialogue_on = False
        if pickup_on:
            if not self._pickup.ready:
                self.log("缺少自动拾取识别模板（resource/image/exploration/），自动拾取将跳过。")
                pickup_on = False
            else:
                exact_labels, blacklist, extra_whitelist = self._pickup_filter_config()
                self._pickup.configure_filter(
                    exact_labels=exact_labels,
                    blacklist=blacklist,
                    extra_whitelist=extra_whitelist,
                )
                if not exact_labels and not extra_whitelist:
                    self.log("自动拾取未启用任何子开关或自定义白名单，将跳过。")
                    pickup_on = False
        if fishing_on:
            from fishing_vision import FishingVision
            self._fishing_vision = FishingVision(fullscreen=self.display_profile == DisplayProfile.FULLSCREEN)
            if not self._fishing_vision.bite_ready:
                self.log("缺少咬钩图标模板（resource/image/fishing/bite_icon.png），自动提竿将跳过。")
                fishing_on = False
        if auto_eat_on:
            from food_vision import FoodVision, VK_Z, dismiss_overeat_confirm
            self._food_vision = FoodVision()
            if not self._food_vision.ready:
                self.log("缺少食物状态识别模板（resource/image/exploration/food_*.png），自动吃食物将跳过。")
                auto_eat_on = False
        else:
            VK_Z = ord("Z")
            dismiss_overeat_confirm = None
        if auto_jump_on:
            from jump_vision import has_jump_prompt
        else:
            has_jump_prompt = None
        extract_yellow_candidates = None
        if auto_catch_on:
            from tongs_vision import TongsVision, extract_yellow_catch_candidates
            extract_yellow_candidates = extract_yellow_catch_candidates
            self._tongs_vision = TongsVision()
            if not self._tongs_vision.ready:
                self.log("缺少赶海识别模板（resource/image/exploration/tongs_catch_icon.png），自动赶海将跳过。")
                auto_catch_on = False
        if auto_bug_on:
            from tongs_vision import BugNetVision, extract_yellow_catch_candidates
            extract_yellow_candidates = extract_yellow_catch_candidates
            self._bug_vision = BugNetVision()
            if not self._bug_vision.ready:
                self.log("缺少捕虫识别模板（resource/image/exploration/bug_catch_icon.png），自动捕虫将跳过。")
                auto_bug_on = False
        rhythm_audio_profile = None
        if rhythm_on:
            import wave

            from rhythm_audio import AudioProfile, run_audio_rhythm_session
            from rhythm_vision import RhythmVision, run_rhythm_session
            self._rhythm_vision = RhythmVision(vertical_scale_fn=lambda: self.capture_vertical_scale)
            if not self._rhythm_vision.ready:
                self.log("缺少节奏挑战识别模板（resource/image/rhythm/），自动节奏挑战将跳过。")
                rhythm_on = False
            else:
                try:
                    rhythm_audio_profile = AudioProfile.local()
                except (OSError, ValueError, EOFError, wave.Error) as error:
                    self.log(f"节奏挑战本地音频模板不可用，将沿用视觉识别（{error}）。", detail=True)
        else:
            run_rhythm_session = None
        cook_ctrl = None
        cook_continue_pt = (590, 660)
        if cooking_on:
            from cooking_vision import CookingSkipController, CookingVision, SAFE_CONTINUE_CLICK
            cook_continue_pt = SAFE_CONTINUE_CLICK
            self._cooking_vision = CookingVision()
            if not self._cooking_vision.ready:
                self.log("缺少辅助做菜识别模板（resource/image/exploration/cook_*.png），辅助做菜将跳过。")
                cooking_on = False
            else:
                cook_ctrl = CookingSkipController(
                    self._cooking_vision,
                    require_menu_gate=True,
                    cook_menu_arm_window=self.COOKING_MENU_ARM_WINDOW,
                    post_skip_window=self.COOKING_POST_SKIP_WINDOW,
                    skip_cooldown=self.COOKING_SKIP_COOLDOWN,
                    stage2_cooldown=self.COOKING_STAGE2_COOLDOWN,
                    stage2_bg_cooldown=self.COOKING_STAGE2_BG_COOLDOWN,
                    reward_cooldown=self.COOKING_COOLDOWN,
                )
        claim_helpers = None
        if footprints_on or encyclopedia_on:
            import claim_assist as claim_helpers
            self._collection_vision = claim_helpers.CollectionAssistVision()
            if not self._collection_vision.ready:
                self.log("缺少橙色礼物角标模板（resource/image/ui/gift_badge.png），足迹手册/万象收藏自动领取将跳过。")
                footprints_on = False
                encyclopedia_on = False
        if (auto_eat_on or cooking_on or footprints_on or encyclopedia_on) and not fishing_on:
            self._load_tool_tab_template()
        if not any((
            dialogue_on,
            pickup_on,
            fishing_on,
            auto_eat_on,
            auto_jump_on,
            auto_catch_on,
            auto_bug_on,
            rhythm_on,
            cooking_on,
            footprints_on,
            encyclopedia_on,
        )):
            return False

        adapter = self._foreground_input()
        binding = self.game_keys.get("skip")
        jump_binding = self.game_keys.get("jump")
        choice_mode = self._choice_mode()
        choice_skip_npc, choice_custom_blacklist, choice_blacklist = self._choice_blacklist_config()
        choice_labels = {
            "first": "自动选第一项",
            "single": "仅自动选唯一选项",
            "pause": "遇到选项暂停",
        }
        key_hint = "鼠标左键" if binding.kind == "mouse" else (
            "Space" if binding.code == 32 else chr(binding.code) if 32 < binding.code < 127 else f"VK_{binding.code}"
        )
        enabled_desc: list[str] = []
        if dialogue_on:
            choice_notes = [f"选项：{choice_labels[choice_mode]}"]
            if choice_mode != "pause" and choice_blacklist:
                if choice_skip_npc:
                    choice_notes.append("避开友邻/功能菜单")
                if choice_custom_blacklist:
                    preview = "/".join(choice_custom_blacklist[:3])
                    if len(choice_custom_blacklist) > 3:
                        preview += "…"
                    choice_notes.append(f"自定义排除：{preview}")
            enabled_desc.append(f"自动对话（推进键 {key_hint}，{'，'.join(choice_notes)}）")
        if pickup_on:
            filter_notes: list[str] = []
            if self._pickup.exact_labels:
                filter_notes.append(f"[F] {'/'.join(self._pickup.exact_labels)}")
            else:
                filter_notes.append("仅自定义白名单")
            if self._pickup.blacklist:
                preview = "/".join(self._pickup.blacklist[:3])
                if len(self._pickup.blacklist) > 3:
                    preview += "…"
                filter_notes.append(f"排除：{preview}")
            if self._pickup.extra_whitelist:
                preview = "/".join(self._pickup.extra_whitelist[:3])
                if len(self._pickup.extra_whitelist) > 3:
                    preview += "…"
                filter_notes.append(f"补充：{preview}")
            enabled_desc.append(f"自动拾取（{'，'.join(filter_notes)}）")
        if fishing_on:
            bg_note = "，支持后台收线" if not adapter.capture_requires_foreground else ""
            enabled_desc.append(f"自动提竿（咬钩自动收线 + 红线点按防断线{bg_note}）")
        if auto_eat_on:
            enabled_desc.append("自动吃食物（饥饿值为 0 且已配置食物时按 Z）")
        if auto_jump_on:
            enabled_desc.append("自动跳跃（右侧黄色跳跃提示出现时自动按空格）")
        if auto_catch_on:
            enabled_desc.append("自动赶海（出现黄色赶海捕捉提示时自动按左键）")
        if auto_bug_on:
            enabled_desc.append("自动捕虫（出现黄色蝴蝶捕捉提示时自动按左键）")
        if rhythm_on:
            rhythm_mode = "监听游戏声音并按节拍按键" if rhythm_audio_profile else "视觉识别动作并按节拍按键"
            enabled_desc.append(f"自动节奏挑战（{rhythm_mode}）")
        if cooking_on:
            enabled_desc.append("辅助做菜（过场按 Esc 跳过，展示与获得物品页点击安全空白处并自动归位鼠标，防误按 Esc 退界面）")
        if footprints_on:
            enabled_desc.append("足迹手册自动领取（打开足迹手册时自动领取常驻与每日绕圈奖励）")
        if encyclopedia_on:
            enabled_desc.append("万象收藏自动领取（打开万象收藏或子页时自动领取橙色礼物角标奖励）")
        self.log(f"常驻辅助已启动：{'、'.join(enabled_desc)}。")

        session = active_session()
        now = wall_time.monotonic()
        intervals: dict[str, float] = {}
        cooldowns: dict[str, float] = {}
        if dialogue_on:
            intervals["dialogue"] = self.FOREGROUND_INTERVAL
            cooldowns["dialogue"] = self.TEARDROP_COOLDOWN
        if pickup_on:
            intervals["pickup"] = self.PICKUP_INTERVAL
            cooldowns["pickup"] = self.PICKUP_COOLDOWN
        if fishing_on:
            intervals["fishing"] = self.FISHING_INTERVAL
            cooldowns["fishing"] = self.FISHING_COOLDOWN
        if auto_eat_on:
            intervals["auto_eat"] = self.AUTO_EAT_INTERVAL
            cooldowns["auto_eat"] = self.AUTO_EAT_COOLDOWN
        if auto_jump_on:
            intervals["auto_jump"] = self.AUTO_JUMP_INTERVAL
            cooldowns["auto_jump"] = self.AUTO_JUMP_COOLDOWN
        if auto_catch_on:
            intervals["auto_catch"] = self.AUTO_CATCH_INTERVAL
            cooldowns["auto_catch"] = self.AUTO_CATCH_COOLDOWN
        if auto_bug_on:
            intervals["auto_bug"] = self.AUTO_BUG_INTERVAL
            cooldowns["auto_bug"] = self.AUTO_BUG_COOLDOWN
        if rhythm_on:
            intervals["rhythm"] = self.RHYTHM_INTERVAL
            cooldowns["rhythm"] = self.RHYTHM_COOLDOWN
        if cooking_on:
            intervals["cooking"] = self.COOKING_INTERVAL
            cooldowns["cooking"] = self.COOKING_COOLDOWN
        if footprints_on:
            intervals["footprints"] = self.FOOTPRINTS_INTERVAL
            cooldowns["footprints"] = self.FOOTPRINTS_COOLDOWN
        if encyclopedia_on:
            intervals["encyclopedia"] = self.ENCYCLOPEDIA_INTERVAL
            cooldowns["encyclopedia"] = self.ENCYCLOPEDIA_COOLDOWN
        schedule = PeriodicSchedule(intervals, cooldowns, now=now)

        advances = 0
        choice_blocks = 0
        pickups = 0
        reels = 0
        assist_bg_reels = 0
        assist_fishing_timeouts = 0
        assist_fishing_tracker = None
        eats = 0
        jumps = 0
        catches = 0
        bugs = 0
        rhythm_runs = 0
        cooking_clicks = 0
        footprints_claims = 0
        encyclopedia_claims = 0
        assist_started = wall_time.monotonic()
        eat_stall_streak = 0
        last_eat_at = 0.0
        eat_confirmed_at = 0.0
        eat_pending_verify = False
        eat_started_from_zero = False
        eat_cooldown_until = 0.0
        last_dialogue_seen_at = 0.0
        dialogue_burst_active = False
        dialogue_miss_since: float | None = None
        last_teardrop_sig: np.ndarray | None = None
        last_teardrop_at = 0.0
        typing_acted_sig: np.ndarray | None = None
        typing_acted_at = 0.0
        last_choice_sig: np.ndarray | None = None
        last_choice_at = 0.0
        bg_key_stall_count = 0
        bg_key_last_sig: np.ndarray | None = None
        bg_use_click_fallback = False
        fp_reject_sig: np.ndarray | None = None
        fp_stalled_sig: np.ndarray | None = None
        enc_reject_sig: np.ndarray | None = None
        enc_stalled_sig: np.ndarray | None = None
        bg_capable_names = frozenset({"dialogue", "fishing", "rhythm", "cooking"})
        choice_cache: dict[str, object] = {
            "sig": None,
            "matched": None,
            "empty_streak": 0,
            "logged_kw": None,
        }

        def _reset_choice_cache() -> None:
            choice_cache["sig"] = None
            choice_cache["matched"] = None
            choice_cache["empty_streak"] = 0
            choice_cache["logged_kw"] = None

        def _loop() -> bool:
            nonlocal advances, choice_blocks, pickups, reels, eats, jumps, catches, bugs, rhythm_runs, cooking_clicks
            nonlocal assist_bg_reels, assist_fishing_timeouts, assist_fishing_tracker
            nonlocal footprints_claims, encyclopedia_claims
            nonlocal eat_stall_streak, eat_pending_verify, eat_started_from_zero
            nonlocal last_eat_at, eat_confirmed_at, eat_cooldown_until, last_dialogue_seen_at
            nonlocal dialogue_burst_active, dialogue_miss_since
            nonlocal last_teardrop_sig, last_teardrop_at, typing_acted_sig, typing_acted_at
            nonlocal last_choice_sig, last_choice_at
            nonlocal bg_key_stall_count, bg_key_last_sig, bg_use_click_fallback
            nonlocal fp_reject_sig, fp_stalled_sig, enc_reject_sig, enc_stalled_sig
            while not self.stopped:
                if not adapter.window_alive():
                    raise GameWindowClosed("连接的游戏窗口已经关闭。")
                if adapter.minimized():
                    dialogue_burst_active = False
                    dialogue_miss_since = None
                    if cook_ctrl is not None:
                        cook_ctrl.reset()
                    if not self._assist_pause(0.25):
                        break
                    continue

                foreground = adapter.foreground()
                can_bg_capture = not adapter.capture_requires_foreground
                now = wall_time.monotonic()
                if dialogue_on:
                    if dialogue_burst_active and not foreground and not can_bg_capture:
                        dialogue_burst_active = False
                        dialogue_miss_since = None
                    schedule.intervals["dialogue"] = self._dialogue_poll_interval(
                        foreground=foreground,
                        can_bg_capture=can_bg_capture,
                        burst_active=dialogue_burst_active,
                    )
                if pickup_on:
                    schedule.intervals["pickup"] = self.PICKUP_INTERVAL if foreground else 1.00
                if fishing_on:
                    schedule.intervals["fishing"] = (
                        self.FISHING_INTERVAL if foreground else (0.40 if can_bg_capture else 1.00)
                    )
                if auto_eat_on:
                    schedule.intervals["auto_eat"] = self.AUTO_EAT_INTERVAL if foreground else 1.20
                if auto_jump_on:
                    schedule.intervals["auto_jump"] = self.AUTO_JUMP_INTERVAL if foreground else 1.00
                if auto_catch_on:
                    schedule.intervals["auto_catch"] = self.AUTO_CATCH_INTERVAL if foreground else 1.00
                if auto_bug_on:
                    schedule.intervals["auto_bug"] = self.AUTO_BUG_INTERVAL if foreground else 1.00
                if rhythm_on:
                    schedule.intervals["rhythm"] = (
                        self.RHYTHM_INTERVAL if foreground else (0.40 if can_bg_capture else 1.00)
                    )
                if cooking_on:
                    if cook_ctrl is not None and cook_ctrl.active:
                        cook_fg_interval = self.COOKING_ARMED_INTERVAL
                    elif cook_ctrl is not None and cook_ctrl.is_menu_armed(now):
                        cook_fg_interval = self.COOKING_MENU_INTERVAL
                    else:
                        cook_fg_interval = self.COOKING_INTERVAL
                    schedule.intervals["cooking"] = (
                        cook_fg_interval if foreground else (0.50 if can_bg_capture else 1.00)
                    )
                if footprints_on:
                    schedule.intervals["footprints"] = self.FOOTPRINTS_INTERVAL if foreground else 1.00
                if encyclopedia_on:
                    schedule.intervals["encyclopedia"] = self.ENCYCLOPEDIA_INTERVAL if foreground else 1.00

                due = schedule.due(now, coalesce_window=self.COALESCE_WINDOW)
                if not due:
                    wait_for = max(0.02, schedule.deadline() - now)
                    if not self._assist_pause(min(wait_for, 0.12)):
                        break
                    continue

                # Skip screencap completely when unfocused if no due feature can act in background.
                if not foreground and (
                    adapter.capture_requires_foreground
                    or not any(name in bg_capable_names for name in due)
                ):
                    now_skip = wall_time.monotonic()
                    for name in due:
                        schedule.checked(name, now_skip, acted=False)
                    continue

                frame = self._capture_assist()
                frame_ts = wall_time.monotonic()
                dialogue_active_now = False
                tab_visible_resolved = False
                tab_visible: bool | None = None

                def _get_tab_visible() -> bool | None:
                    nonlocal tab_visible_resolved, tab_visible
                    if not tab_visible_resolved:
                        tab_visible = self._is_tab_hud_visible(frame)
                        tab_visible_resolved = True
                    return tab_visible

                if "rhythm" in due and self._rhythm_vision is not None and run_rhythm_session is not None:
                    rhythm_acted = False
                    can_rhythm_now = adapter.foreground() or (
                        not adapter.capture_requires_foreground and adapter.capturable()
                    )
                    if frame is not None and can_rhythm_now and not self.stopped:
                        if self._rhythm_vision.detect_challenge_start(frame):
                            rhythm_acted = True
                            rhythm_runs += 1
                            self.log(
                                f"检测到阿莱舞台「挑战开始！」，开始第 {rhythm_runs} 场自动接管。",
                                detail=True,
                            )
                            rhythm_t0 = wall_time.monotonic()
                            result = None
                            if rhythm_audio_profile:
                                result = run_audio_rhythm_session(
                                    adapter, self.controller, rhythm_audio_profile,
                                    sleep_fn=self._assist_pause,
                                    is_stopped=lambda: self.stopped,
                                    log_fn=lambda msg: self.log(msg, detail=True),
                                )
                            if result is None:
                                result = run_rhythm_session(
                                    adapter,
                                    self.controller,
                                    self._rhythm_vision,
                                    capture_frame=self._capture_assist,
                                    sleep_fn=self._assist_pause,
                                    is_stopped=lambda: self.stopped,
                                    now_fn=wall_time.monotonic,
                                    initial_phase=None,
                                    initial_ts=frame_ts,
                                    log_fn=lambda msg: self.log(msg, detail=True),
                                )
                            rhythm_dur = round(max(0.0, wall_time.monotonic() - rhythm_t0), 1)
                            try:
                                from telemetry import emit_event, get_perf_summary

                                perf = get_perf_summary()
                                r_payload = {
                                    "outcome": str(result.outcome),
                                    "rounds": int(result.rounds),
                                    "notes_played": int(result.notes_played),
                                    "avg_bar_sec": round(float(result.avg_bar_sec), 3),
                                    "duration_s": rhythm_dur,
                                }
                                if "capture_ms_p50" in perf:
                                    r_payload["capture_ms_p50"] = perf["capture_ms_p50"]
                                    r_payload["capture_ms_p95"] = perf["capture_ms_p95"]
                                emit_event("rhythm_session", r_payload)
                            except Exception:
                                pass
                            bar_note = f"，平均小节 {result.avg_bar_sec:.2f}s" if result.avg_bar_sec > 0 else ""
                            self.log(
                                f"自动节奏挑战第 {rhythm_runs} 场结束（状态：{result.outcome}，完成 {result.rounds} 轮，按键 {result.notes_played} 次{bar_note}）。"
                            )
                            now_r = wall_time.monotonic()
                            dialogue_burst_active = False
                            dialogue_miss_since = None
                            for name in due:
                                schedule.checked(name, now_r, acted=(name == "rhythm"))
                            continue
                    schedule.checked("rhythm", wall_time.monotonic(), acted=rhythm_acted)

                if "dialogue" in due:
                    acted = False
                    if frame is not None:
                        hit = self._detector.detect(frame, include_waiting=True)
                        now_d = wall_time.monotonic()
                        if hit is None:
                            last_teardrop_sig = None
                            last_teardrop_at = 0.0
                            typing_acted_sig = None
                            typing_acted_at = 0.0
                            last_choice_sig = None
                            last_choice_at = 0.0
                            bg_key_stall_count = 0
                            bg_key_last_sig = None
                            bg_use_click_fallback = False
                            _reset_choice_cache()
                            if dialogue_burst_active:
                                if dialogue_miss_since is None:
                                    dialogue_miss_since = now_d
                                elif (now_d - dialogue_miss_since) >= self.DIALOGUE_BURST_GRACE:
                                    dialogue_burst_active = False
                                    dialogue_miss_since = None
                        elif not self.stopped and adapter.window_alive():
                            dialogue_active_now = True
                            last_dialogue_seen_at = now_d
                            dialogue_miss_since = None
                            is_fg = adapter.foreground()
                            if hit.kind == "waiting":
                                last_teardrop_sig = None
                                last_teardrop_at = 0.0
                                typing_acted_sig = None
                                typing_acted_at = 0.0
                                last_choice_sig = None
                                last_choice_at = 0.0
                                _reset_choice_cache()
                            elif hit.kind == "choice":
                                typing_acted_sig = None
                                typing_acted_at = 0.0
                                should_pick = (
                                    choice_mode == "first"
                                    or (choice_mode == "single" and hit.choice_count == 1)
                                )
                                boxes = (
                                    hit.choice_boxes
                                    if hit.choice_boxes
                                    else ((hit.box,) if hit.box is not None else ())
                                )
                                curr_choice_sig = (
                                    self._choice_menu_sig(frame, choice_menu_roi(boxes))
                                    if boxes
                                    else None
                                )
                                is_same_choice = (
                                    last_choice_sig is not None
                                    and curr_choice_sig is not None
                                    and (now_d - last_choice_at) < self.SAME_CHOICE_RETRY_GUARD
                                    and not self._bubble_text_changed(last_choice_sig, curr_choice_sig)
                                )
                                if should_pick and hit.box is not None:
                                    if not is_same_choice:
                                        blocked, matched_kw = self._should_skip_choice_menu(
                                            frame, hit, choice_blacklist, choice_cache
                                        )
                                        if blocked:
                                            if (
                                                matched_kw is None
                                                and int(choice_cache.get("empty_streak", 0)) > 0
                                            ):
                                                dialogue_burst_active = True
                                            else:
                                                dialogue_burst_active = False
                                                if matched_kw and choice_cache.get("logged_kw") != matched_kw:
                                                    choice_cache["logged_kw"] = matched_kw
                                                    choice_blocks += 1
                                                    self.log(
                                                        f"检测到友邻/受保护对话选项（命中「{matched_kw}」），已暂停自动选择等待手动操作。",
                                                        detail=True,
                                                    )
                                        else:
                                            acted = self._click_choice(adapter, hit.box, is_fg)
                                            if acted:
                                                action_ts = wall_time.monotonic()
                                                last_choice_sig = curr_choice_sig
                                                last_choice_at = action_ts
                                                last_teardrop_sig = self._bubble_text_sig(frame, self.capture_vertical_scale)
                                                last_teardrop_at = action_ts
                                                schedule.cooldowns["dialogue"] = self.CHOICE_COOLDOWN
                                            else:
                                                last_teardrop_sig = None
                                                last_teardrop_at = 0.0
                                else:
                                    dialogue_burst_active = False
                                    last_teardrop_sig = None
                                    last_teardrop_at = 0.0
                            elif hit.kind == "teardrop":
                                _reset_choice_cache()
                                last_choice_sig = None
                                last_choice_at = 0.0
                                sig = self._bubble_text_sig(frame, self.capture_vertical_scale)
                                is_same_teardrop = (
                                    last_teardrop_sig is not None
                                    and (now_d - last_teardrop_at) < self.SAME_TEARDROP_RETRY_GUARD
                                    and not self._bubble_text_changed(last_teardrop_sig, sig)
                                )
                                if not is_same_teardrop:
                                    if not is_fg and not bg_use_click_fallback and binding.kind == "key":
                                        if bg_key_last_sig is not None and not self._bubble_text_changed(bg_key_last_sig, sig):
                                            bg_key_stall_count += 1
                                            if bg_key_stall_count >= 2:
                                                bg_use_click_fallback = True
                                                self.log(
                                                    "后台键盘消息连续 2 次未被游戏响应，已临时切换为短暂借用鼠标的后台点击推进。",
                                                    detail=True,
                                                )
                                        else:
                                            bg_key_stall_count = 0
                                        bg_key_last_sig = sig
                                    else:
                                        bg_key_stall_count = 0
                                        bg_key_last_sig = None
                                    acted = self._advance_dialogue(
                                        adapter,
                                        is_fg,
                                        prefer_bg_click=bg_use_click_fallback,
                                    )
                                    if acted:
                                        last_teardrop_sig = sig
                                        last_teardrop_at = wall_time.monotonic()
                                        typing_acted_sig = None
                                        typing_acted_at = 0.0
                                        schedule.cooldowns["dialogue"] = self.TEARDROP_COOLDOWN
                            elif hit.kind == "typing":
                                _reset_choice_cache()
                                last_choice_sig = None
                                last_choice_at = 0.0
                                sig = self._bubble_text_sig(frame, self.capture_vertical_scale)
                                is_closing_same_line = (
                                    last_teardrop_sig is not None
                                    and (now_d - last_teardrop_at) < self.CLOSING_LINE_GUARD
                                    and not self._bubble_text_changed(last_teardrop_sig, sig)
                                )
                                already_sped = (
                                    typing_acted_sig is not None
                                    and (now_d - typing_acted_at) < self.TYPING_RETRY_GUARD
                                    and not self._bubble_text_changed(typing_acted_sig, sig)
                                )
                                if not is_closing_same_line and not already_sped:
                                    acted = self._advance_dialogue(
                                        adapter,
                                        is_fg,
                                        prefer_bg_click=bg_use_click_fallback,
                                    )
                                    if acted:
                                        typing_acted_sig = sig
                                        typing_acted_at = wall_time.monotonic()
                                        last_teardrop_sig = None
                                        last_teardrop_at = 0.0
                                        schedule.cooldowns["dialogue"] = self.TYPING_COOLDOWN
                            if acted:
                                dialogue_burst_active = True
                                dialogue_miss_since = None
                                advances += 1
                                if advances == 1 or advances % 25 == 0:
                                    self.log(
                                        f"自动对话已触发 {advances} 次（最近状态：{hit.kind} / {hit.template}）。",
                                        detail=True,
                                    )
                    schedule.intervals["dialogue"] = self._dialogue_poll_interval(
                        foreground=adapter.foreground(),
                        can_bg_capture=can_bg_capture,
                        burst_active=dialogue_burst_active,
                    )
                    schedule.checked("dialogue", wall_time.monotonic(), acted=acted)

                # Priority: check zero-stamina auto-eat on its own 0.80s cadence OR lazily
                # right before a stamina tool fires (avoiding 10 Hz redundant checks).
                eat_checked_this_frame = False
                now_eat_guard = wall_time.monotonic()
                eat_blocks_stamina_tools = (
                    self._food_vision is not None
                    and (
                        (
                            eat_pending_verify
                            and last_eat_at > 0.0
                            and (now_eat_guard - last_eat_at) < self.AUTO_EAT_GUARD
                        )
                        or (
                            eat_confirmed_at > 0.0
                            and (now_eat_guard - eat_confirmed_at) < self.AUTO_EAT_GUARD
                        )
                    )
                )

                def _check_auto_eat(*, force_schedule_mark: bool = False) -> bool:
                    nonlocal eats, eat_stall_streak, eat_pending_verify, eat_started_from_zero
                    nonlocal last_eat_at, eat_confirmed_at, eat_cooldown_until
                    nonlocal eat_checked_this_frame, eat_blocks_stamina_tools
                    if self._food_vision is None or eat_checked_this_frame:
                        return eat_blocks_stamina_tools
                    eat_checked_this_frame = True
                    eat_acted = False
                    now_e = wall_time.monotonic()
                    in_dialogue_guard = dialogue_active_now or (now_e - last_dialogue_seen_at) < 0.60
                    in_eat_anim = (
                        (eat_pending_verify and last_eat_at > 0.0 and (now_e - last_eat_at) < self.AUTO_EAT_GUARD)
                        or (eat_confirmed_at > 0.0 and (now_e - eat_confirmed_at) < self.AUTO_EAT_GUARD)
                    )
                    if in_eat_anim:
                        eat_blocks_stamina_tools = True
                    if frame is not None and adapter.foreground() and not self.stopped:
                        # The overeat prompt ("现在似乎还不是很饿，需要吃饭吗？" + 继续食用/取消)
                        # renders as a dialogue choice bubble, so `dialogue_active_now` is True
                        # while it is open. Check and cancel it BEFORE the `in_dialogue_guard`
                        # check whenever Auto-Eat itself recently pressed Z.
                        if (
                            dismiss_overeat_confirm is not None
                            and last_eat_at > 0.0
                            and (now_e - last_eat_at) < 6.0
                            and not self._food_vision.is_hud_visible(frame)
                            and dismiss_overeat_confirm(self, frame)
                        ):
                            eat_acted = True
                            eat_pending_verify = False
                            eat_confirmed_at = wall_time.monotonic()
                            eat_stall_streak = 0
                            eat_cooldown_until = eat_confirmed_at + self.AUTO_EAT_COOLDOWN
                            schedule.cooldowns["auto_eat"] = self.AUTO_EAT_COOLDOWN
                            eat_blocks_stamina_tools = True
                        elif not in_dialogue_guard:
                            food_st = self._food_vision.inspect(frame)
                            hud_clear = self._is_auto_eat_hud_clear(frame, tab_visible=_get_tab_visible())
                            if eat_pending_verify and hud_clear:
                                # 等恢复可操作后再验效，工具动作或其他界面遮挡不能证明已经进食。
                                food_hud_changed = not food_st.hud_visible or not food_st.food_configured
                                hunger_recovered = eat_started_from_zero and not food_st.hunger_zero
                                if food_hud_changed or hunger_recovered:
                                    eat_pending_verify = False
                                    eat_confirmed_at = last_eat_at
                                    eat_stall_streak = 0
                                    eat_cooldown_until = last_eat_at + self.AUTO_EAT_COOLDOWN
                                    schedule.cooldowns["auto_eat"] = self.AUTO_EAT_COOLDOWN
                                    in_eat_anim = (now_e - eat_confirmed_at) < self.AUTO_EAT_GUARD
                                    eat_blocks_stamina_tools = in_eat_anim
                                elif (now_e - last_eat_at) >= self.AUTO_EAT_VERIFY_DELAY:
                                    eat_pending_verify = False
                                    eat_stall_streak += 1
                                    if eat_stall_streak < self.AUTO_EAT_BACKOFF_STREAK:
                                        retry_cd = self.AUTO_EAT_RETRY_COOLDOWN
                                    elif eat_stall_streak == self.AUTO_EAT_BACKOFF_STREAK:
                                        retry_cd = self.AUTO_EAT_COOLDOWN
                                    else:
                                        retry_cd = 8.0
                                    eat_cooldown_until = last_eat_at + retry_cd
                                    schedule.cooldowns["auto_eat"] = retry_cd
                                    in_eat_anim = (
                                        eat_confirmed_at > 0.0
                                        and (now_e - eat_confirmed_at) < self.AUTO_EAT_GUARD
                                    )
                                    eat_blocks_stamina_tools = in_eat_anim
                            if food_st.should_eat:
                                # 使用工具（浇水/挥网/抛竿/做菜）或打开任意界面（Tab 隐藏/地图/来电）时
                                # 直接跳过，既不盲按 Z 也不累加 eat_stall_streak 落入长冷却。
                                if not hud_clear or eat_pending_verify:
                                    pass
                                elif now_e >= eat_cooldown_until:
                                    eat_acted = bool(self.controller.post_click_key(VK_Z).wait().succeeded)
                                    if eat_acted:
                                        eats += 1
                                        last_eat_at = wall_time.monotonic()
                                        eat_pending_verify = True
                                        eat_started_from_zero = food_st.hunger_zero
                                        eat_cooldown_until = last_eat_at + self.AUTO_EAT_RETRY_COOLDOWN
                                        schedule.cooldowns["auto_eat"] = self.AUTO_EAT_INTERVAL
                                        eat_blocks_stamina_tools = True
                                        if eats == 1 or eats % 10 == 0 or food_st.low_stamina_toast:
                                            trigger_reason = (
                                                "检测到力气不足提示"
                                                if food_st.low_stamina_toast and not food_st.hunger_zero
                                                else "饥饿值为 0"
                                            )
                                            self.log(
                                                f"自动吃食物已触发 {eats} 次（{trigger_reason}，已按 Z）。",
                                                detail=True,
                                            )
                                elif eat_stall_streak < self.AUTO_EAT_BACKOFF_STREAK and in_eat_anim:
                                    eat_blocks_stamina_tools = True
                            elif hud_clear and not in_eat_anim:
                                eat_stall_streak = 0
                                schedule.cooldowns["auto_eat"] = self.AUTO_EAT_COOLDOWN
                    if force_schedule_mark or eat_acted:
                        schedule.checked("auto_eat", wall_time.monotonic(), acted=eat_acted)
                    return eat_blocks_stamina_tools

                if "auto_eat" in due and self._food_vision is not None:
                    _check_auto_eat(force_schedule_mark=True)

                if "fishing" in due and self._fishing_vision is not None:
                    fishing_acted = False
                    can_reel_now = adapter.foreground() or (
                        not adapter.capture_requires_foreground and adapter.capturable()
                    )
                    if (
                        not dialogue_active_now
                        and not eat_blocks_stamina_tools
                        and frame is not None
                        and can_reel_now
                        and not self.stopped
                    ):
                        bite = self._fishing_vision.detect_assist_bite(frame, tab_visible=_get_tab_visible())
                        # 鱼咬钩瞬间鱼竿正抛在水中，强行按 Z 既吃不到食物又会错过提竿时机；
                        # 已通过上方 `not eat_blocks_stamina_tools` 避免与正在进行的进食动画冲突。
                        if bite is not None:
                            fishing_acted = True
                            reels += 1
                            result = self._run_auto_reel(adapter, self._fishing_vision)
                            if result.used_background:
                                assist_bg_reels += 1
                            caught_name = None
                            catch_rarity = None
                            caught_radiant = False
                            if result.outcome in ("caught", "new_catch"):
                                try:
                                    from fishing_vision import inspect_catch_toast_rarity, recognize_catch_info

                                    catch_rarity, _ = inspect_catch_toast_rarity(result.catch_toast_frames)
                                    catch_info = recognize_catch_info(
                                        self,
                                        dialogue_frame=result.dialogue_frame,
                                        toast_frames=result.catch_toast_frames,
                                        live_fallback=False,
                                    )
                                    caught_name = catch_info.name
                                    caught_radiant = catch_info.is_radiant
                                except Exception:
                                    caught_name = None
                                if assist_fishing_tracker is None:
                                    from fishing_stats import FishingSessionTracker

                                    assist_fishing_tracker = FishingSessionTracker(
                                        "assist",
                                        record_harvest=True,
                                    )
                                assist_fishing_tracker.record_catch(
                                    caught_name,
                                    rarity=catch_rarity,
                                    is_radiant=caught_radiant,
                                    is_new=(result.outcome == "new_catch"),
                                    red_pauses=result.red_events,
                                    casts=reels,
                                    timeouts=assist_fishing_timeouts,
                                    meta={"background_reels": assist_bg_reels},
                                )
                            elif result.outcome in ("timeout", "focus_lost"):
                                assist_fishing_timeouts += 1
                                if assist_fishing_tracker is not None:
                                    assist_fishing_tracker.sync(
                                        casts=reels,
                                        timeouts=assist_fishing_timeouts,
                                        meta={"background_reels": assist_bg_reels},
                                    )
                            radiant_tag = "【焕彩】" if caught_radiant else ""
                            name_tag = f"{caught_name}{radiant_tag}，" if caught_name else (f"{radiant_tag}，" if radiant_tag else "")
                            bg_tag = "，后台收线" if result.used_background else ""
                            self.log(
                                f"自动提竿第 {reels} 次完成（{name_tag}状态：{result.outcome}，红线控线 {result.red_events} 次{bg_tag}）。",
                                detail=True,
                            )
                    schedule.checked("fishing", wall_time.monotonic(), acted=fishing_acted)

                if "pickup" in due:
                    pickup_acted = False
                    # Guard: 3D interact (`F`) requires foreground, never during or right after a dialogue bubble.
                    now_p = wall_time.monotonic()
                    in_dialogue_guard = dialogue_active_now or (now_p - last_dialogue_seen_at) < 0.55
                    if not in_dialogue_guard and frame is not None and adapter.foreground() and not self.stopped:
                        # If dialogue_on is disabled, still double-check no dialogue bubble is open.
                        if not dialogue_on and self._detector.ready and self._detector.detect(frame, include_waiting=True) is not None:
                            last_dialogue_seen_at = now_p
                        else:
                            p_hit = self._pickup.detect(frame, runtime=self)
                            if p_hit is not None and adapter.foreground() and not self.stopped:
                                pickup_acted = self._trigger_pickup(adapter, True)
                                if pickup_acted:
                                    pickups += 1
                                    if pickups == 1 or pickups % 20 == 0:
                                        self.log(
                                            f"自动拾取已触发 {pickups} 次（{p_hit.label} / {p_hit.kind}）。",
                                            detail=True,
                                        )
                    schedule.checked("pickup", wall_time.monotonic(), acted=pickup_acted)

                if "auto_jump" in due and has_jump_prompt is not None:
                    jump_acted = False
                    now_j = wall_time.monotonic()
                    in_dialogue_guard = dialogue_active_now or (now_j - last_dialogue_seen_at) < 0.55
                    if not in_dialogue_guard and frame is not None and adapter.foreground() and not self.stopped:
                        if has_jump_prompt(frame, vertical_scale=self.capture_vertical_scale):
                            if jump_binding.kind == "mouse":
                                jump_acted = adapter.click_mouse(jump_binding.code, seconds=0.04)
                            else:
                                jump_acted = bool(self.controller.post_click_key(jump_binding.code).wait().succeeded)
                            if jump_acted:
                                jumps += 1
                                if jumps == 1 or jumps % 20 == 0:
                                    self.log(
                                        f"自动跳跃已触发 {jumps} 次（检测到右侧黄色跳跃提示）。",
                                        detail=True,
                                    )
                    schedule.checked("auto_jump", wall_time.monotonic(), acted=jump_acted)

                # Share one half-res yellow candidate scan across both auto_catch and auto_bug.
                yellow_candidates_computed = False
                yellow_candidates: list[tuple[int, int, int, int]] = []

                def _get_yellow_candidates() -> list[tuple[int, int, int, int]]:
                    nonlocal yellow_candidates_computed, yellow_candidates
                    if not yellow_candidates_computed:
                        yellow_candidates = (
                            extract_yellow_candidates(frame)
                            if extract_yellow_candidates is not None and frame is not None
                            else []
                        )
                        yellow_candidates_computed = True
                    return yellow_candidates

                catch_acted = False
                if "auto_catch" in due and self._tongs_vision is not None:
                    now_c = wall_time.monotonic()
                    in_dialogue_guard = dialogue_active_now or (now_c - last_dialogue_seen_at) < 0.55
                    if (
                        not in_dialogue_guard
                        and not eat_blocks_stamina_tools
                        and frame is not None
                        and adapter.foreground()
                        and not self.stopped
                    ):
                        cands = _get_yellow_candidates()
                        c_hit = self._tongs_vision.detect(frame, candidates=cands) if cands else None
                        if c_hit is not None and not _check_auto_eat() and adapter.foreground() and not self.stopped:
                            catch_acted = adapter.click_mouse(0, seconds=0.05)
                            if catch_acted:
                                catches += 1
                                if catches == 1 or catches % 15 == 0:
                                    self.log(
                                        f"自动赶海已触发 {catches} 次（提示={c_hit.icon_score:.2f}）。",
                                        detail=True,
                                    )
                    schedule.checked("auto_catch", wall_time.monotonic(), acted=catch_acted)

                if "auto_bug" in due and self._bug_vision is not None:
                    bug_acted = False
                    now_b = wall_time.monotonic()
                    in_dialogue_guard = dialogue_active_now or (now_b - last_dialogue_seen_at) < 0.55
                    if (
                        not catch_acted
                        and not in_dialogue_guard
                        and not eat_blocks_stamina_tools
                        and frame is not None
                        and adapter.foreground()
                        and not self.stopped
                    ):
                        cands = _get_yellow_candidates()
                        b_hit = self._bug_vision.detect(frame, candidates=cands) if cands else None
                        if b_hit is not None and not _check_auto_eat() and adapter.foreground() and not self.stopped:
                            bug_acted = adapter.click_mouse(0, seconds=0.05)
                            if bug_acted:
                                bugs += 1
                                if bugs == 1 or bugs % 15 == 0:
                                    self.log(
                                        f"自动捕虫已触发 {bugs} 次（提示={b_hit.icon_score:.2f}）。",
                                        detail=True,
                                    )
                    schedule.checked("auto_bug", wall_time.monotonic(), acted=bug_acted)

                if "cooking" in due and cook_ctrl is not None:
                    cook_acted = False
                    can_cook_now = adapter.foreground() or (
                        not adapter.capture_requires_foreground and adapter.capturable()
                    )
                    if frame is not None and can_cook_now and not self.stopped:
                        is_fg = adapter.foreground()
                        decision = cook_ctrl.step(
                            frame,
                            wall_time.monotonic(),
                            tab_visible=(_get_tab_visible() is True),
                            foreground=is_fg,
                            dialogue_active=dialogue_active_now,
                        )
                        if decision.action == "esc" and not self.stopped and adapter.window_alive():
                            if decision.kind == "skip":
                                cook_acted = self._press_escape(adapter, is_fg)
                            else:
                                cook_acted = self._click_point_restore_cursor(
                                    adapter,
                                    cook_continue_pt,
                                    is_fg,
                                    seconds=0.04,
                                )
                            if cook_acted:
                                cooking_clicks += 1
                                now_done = wall_time.monotonic()
                                cook_ctrl.on_acted(decision, now_done)
                                schedule.cooldowns["cooking"] = decision.cooldown
                                if cooking_clicks == 1 or cooking_clicks % 10 == 0:
                                    stage_labels = {
                                        "skip": "按 Esc 跳过烹饪过场",
                                        "stage2": "点击安全空白处加速第二阶段结算展示",
                                        "reward": "点击安全空白处关闭获得物品页",
                                    }
                                    stage = stage_labels.get(decision.kind, decision.kind)
                                    self.log(
                                        f"辅助做菜已触发 {cooking_clicks} 次（最近状态：{stage}，score={decision.primary_score:.2f}/{decision.secondary_score:.2f}）。",
                                        detail=True,
                                    )
                    schedule.checked("cooking", wall_time.monotonic(), acted=cook_acted)

                # Share one orange gift-badge scan across Footprints & Encyclopedia (only when Tab HUD is hidden).
                ui_claim_due = (
                    self._collection_vision is not None
                    and claim_helpers is not None
                    and ("footprints" in due or "encyclopedia" in due)
                )
                shared_badges: list[tuple[int, int]] | None = None
                if (
                    ui_claim_due
                    and not dialogue_active_now
                    and frame is not None
                    and adapter.foreground()
                    and not self.stopped
                    and _get_tab_visible() is not True
                ):
                    shared_badges = self._collection_vision.scan_gift_badges(frame)
                elif ui_claim_due and _get_tab_visible() is True:
                    # Back in 3D world -> reset per-visit reject/stall latches cleanly.
                    fp_reject_sig = None
                    fp_stalled_sig = None
                    enc_reject_sig = None
                    enc_stalled_sig = None

                if "footprints" in due and self._collection_vision is not None and claim_helpers is not None:
                    fp_acted = False
                    if (
                        shared_badges is not None
                        and frame is not None
                        and adapter.foreground()
                        and not self.stopped
                        and self._collection_vision.has_footprints_cue(frame, badges=shared_badges)
                    ):
                        hdr_sig = self._collection_vision.header_signature(
                            frame, claim_helpers.FOOTPRINTS_HEADER_ROI
                        )
                        body_sig = self._collection_vision.header_signature(
                            frame, (40, 68, 1200, 632)
                        )
                        is_rejected = (
                            fp_reject_sig is not None
                            and not self._collection_vision.sig_changed(fp_reject_sig, hdr_sig)
                        )
                        is_stalled = (
                            fp_stalled_sig is not None
                            and not self._collection_vision.sig_changed(fp_stalled_sig, body_sig)
                        )
                        if not is_rejected and not is_stalled:
                            on_fp = (
                                self.find_text(
                                    claim_helpers.FOOTPRINTS_HEADER_KEYWORDS,
                                    roi=claim_helpers.FOOTPRINTS_HEADER_ROI,
                                    frame=frame,
                                )
                                is not None
                            )
                            if not on_fp:
                                fp_reject_sig = hdr_sig
                            else:
                                fp_reject_sig = None
                                perm_got, daily_got = claim_helpers.claim_footprints_current_page(
                                    self,
                                    self._collection_vision.badge_template,
                                    resident_mode=True,
                                    capture_fn=self._capture_assist,
                                    click_fn=lambda x, y, d: self._assist_click(adapter, x, y, d),
                                    scroll_fn=lambda x, y, dy, st, d: self._assist_scroll(
                                        adapter, x, y, dy, st, d
                                    ),
                                    swipe_fn=lambda x1, y1, x2, y2, dur, d: self._assist_swipe(
                                        adapter, x1, y1, x2, y2, dur, d
                                    ),
                                    sleep_fn=self._assist_pause,
                                    now_fn=wall_time.monotonic,
                                    is_stopped=lambda: self.stopped or not adapter.foreground(),
                                )
                                total_fp = perm_got + daily_got
                                if total_fp > 0:
                                    fp_acted = True
                                    fp_stalled_sig = None
                                    footprints_claims += total_fp
                                    detail_part = (
                                        f"（常驻 {perm_got} 项，每日绕圈 {daily_got} 次）"
                                        if daily_got > 0
                                        else ""
                                    )
                                    self.log(
                                        f"常驻足迹手册自动领取完成：本次领取 {total_fp} 项{detail_part}（累计 {footprints_claims} 项）。",
                                        detail=True,
                                    )
                                else:
                                    fp_stalled_sig = body_sig
                    schedule.checked("footprints", wall_time.monotonic(), acted=fp_acted)
                    if fp_acted:
                        now_fp = wall_time.monotonic()
                        for name in due:
                            if name != "footprints":
                                schedule.checked(name, now_fp, acted=False)
                        continue

                if "encyclopedia" in due and self._collection_vision is not None and claim_helpers is not None:
                    enc_acted = False
                    if (
                        shared_badges is not None
                        and frame is not None
                        and adapter.foreground()
                        and not self.stopped
                        and self._collection_vision.has_encyclopedia_cue(frame, badges=shared_badges)
                    ):
                        hdr_sig = self._collection_vision.header_signature(
                            frame, (20, 15, 270, 75)
                        )
                        body_sig = self._collection_vision.header_signature(
                            frame, claim_helpers.BADGE_SCAN_ROI
                        )
                        is_rejected = (
                            enc_reject_sig is not None
                            and not self._collection_vision.sig_changed(enc_reject_sig, hdr_sig)
                        )
                        is_stalled = (
                            enc_stalled_sig is not None
                            and not self._collection_vision.sig_changed(enc_stalled_sig, body_sig)
                        )
                        if not is_rejected and not is_stalled:
                            in_main = claim_helpers.is_encyclopedia_main_header(self, frame)
                            in_value_page = (
                                not in_main
                                and claim_helpers.is_encyclopedia_value_header(self, frame)
                            )
                            in_category = (
                                not in_main
                                and not in_value_page
                                and self.find_text(
                                    claim_helpers.ENCYCLOPEDIA_CATEGORY_KEYWORDS,
                                    roi=claim_helpers.ENCYCLOPEDIA_CATEGORY_HEADER_ROI,
                                    frame=frame,
                                )
                                is not None
                                and (
                                    claim_helpers.is_encyclopedia_bar_expanded(frame)
                                    or self.find_text(
                                        "收集度",
                                        roi=claim_helpers.ENCYCLOPEDIA_CAPSULE_ROI,
                                        frame=frame,
                                    )
                                    is not None
                                )
                            )
                            if not in_main and not in_value_page and not in_category:
                                enc_reject_sig = hdr_sig
                            else:
                                enc_reject_sig = None
                                if in_main:
                                    got = claim_helpers.claim_encyclopedia_main_page(
                                        self,
                                        self._collection_vision.badge_template,
                                        resident_mode=True,
                                        capture_fn=self._capture_assist,
                                        click_fn=lambda x, y, d: self._assist_click(adapter, x, y, d),
                                        scroll_fn=lambda x, y, dy, st, d: self._assist_scroll(
                                            adapter, x, y, dy, st, d
                                        ),
                                        swipe_fn=lambda x1, y1, x2, y2, dur, d: self._assist_swipe(
                                            adapter, x1, y1, x2, y2, dur, d
                                        ),
                                        sleep_fn=self._assist_pause,
                                        now_fn=wall_time.monotonic,
                                        is_stopped=lambda: self.stopped or not adapter.foreground(),
                                    )
                                elif in_value_page:
                                    got = claim_helpers.claim_encyclopedia_collection_value_page(
                                        self,
                                        self._collection_vision.badge_template,
                                        return_to_main=False,
                                        capture_fn=self._capture_assist,
                                        click_fn=lambda x, y, d: self._assist_click(adapter, x, y, d),
                                        sleep_fn=self._assist_pause,
                                        now_fn=wall_time.monotonic,
                                        is_stopped=lambda: self.stopped or not adapter.foreground(),
                                    )
                                else:
                                    got = claim_helpers.claim_encyclopedia_category_page(
                                        self,
                                        self._collection_vision.badge_template,
                                        return_to_main=False,
                                        capture_fn=self._capture_assist,
                                        click_fn=lambda x, y, d: self._assist_click(adapter, x, y, d),
                                        scroll_fn=lambda x, y, dy, st, d: self._assist_scroll(
                                            adapter, x, y, dy, st, d
                                        ),
                                        swipe_fn=lambda x1, y1, x2, y2, dur, d: self._assist_swipe(
                                            adapter, x1, y1, x2, y2, dur, d
                                        ),
                                        is_stopped=lambda: self.stopped or not adapter.foreground(),
                                    )
                                if got > 0:
                                    enc_acted = True
                                    enc_stalled_sig = None
                                    encyclopedia_claims += got
                                    self.log(
                                        f"常驻万象收藏自动领取完成：本次领取 {got} 项收藏奖励（累计 {encyclopedia_claims} 项）。",
                                        detail=True,
                                    )
                                else:
                                    enc_stalled_sig = body_sig
                    schedule.checked("encyclopedia", wall_time.monotonic(), acted=enc_acted)
            return True

        try:
            if session is not None:
                with session.coalesce_stop_queries(0.05), session.background_observation():
                    return _loop()
            return _loop()
        except GameWindowClosed:
            self.log("游戏窗口已关闭，自动对话已暂停等待重连。")
            return True
        except TaskStopped:
            return True
        finally:
            if assist_fishing_tracker is not None:
                try:
                    assist_fishing_tracker.finish(
                        status="completed",
                        casts=reels,
                        timeouts=assist_fishing_timeouts,
                        meta={"background_reels": assist_bg_reels},
                    )
                except Exception:
                    pass
            try:
                from telemetry import emit_event, record_task_metrics

                assist_dur = round(max(0.0, wall_time.monotonic() - assist_started), 1)
                assist_counts = {
                    "advances": advances,
                    "choice_blocks": choice_blocks,
                    "pickups": pickups,
                    "reels": reels,
                    "eats": eats,
                    "jumps": jumps,
                    "catches": catches,
                    "bugs": bugs,
                    "cooking_clicks": cooking_clicks,
                    "rhythm_runs": rhythm_runs,
                    "footprints_claims": footprints_claims,
                    "encyclopedia_claims": encyclopedia_claims,
                }
                record_task_metrics(**assist_counts)
                if assist_dur >= 10.0:
                    emit_event(
                        "assist_summary",
                        {
                            "duration_s": assist_dur,
                            "enabled": sorted(intervals.keys()),
                            **assist_counts,
                        },
                    )
            except Exception:
                pass
            try:
                adapter.release()
            except Exception:
                pass

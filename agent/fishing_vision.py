"""Shared OpenCV fishing vision helpers for 《星布谷地》(Petit Planet).

Kept in a registration-free module so both `action/fishing.py` and
`daily/exploration.py` can share it without re-importing `@agent_action`.
"""
from __future__ import annotations

from collections import Counter, deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
import re

import cv2
import numpy as np

from daily.runtime import RESOURCE
from fish_rarity import (
    ALL_KNOWN_FISH_NAMES,
    ENGLISH_FISH_ALIASES,
    normalize_english_ocr_text,
    normalize_fish_lookup_name,
)
from game_view import scale_bottom_anchored_roi


BAG_FULL_KEYWORDS = (
    "背包已满", "背包空间不足", "背包满了", "鱼竿损坏", "工具耐久", "鱼饵不足", "没有鱼饵",
    "backpack is full", "inventory is full", "bag is full", "not enough space in your backpack",
    "fishing rod is broken", "out of bait",
)
NO_STAMINA_KEYWORDS = (
    "没有力气", "无法使用工具", "食用食物", "体力不足", "饱食度不足",
    "out of strength", "not enough strength",
)
REJECT_CAST_KEYWORDS = (
    "离水面近一点", "无法钓鱼", "不可钓鱼", "不能钓鱼", "太远",
    "bobber is out of position",
)
# The red-line warning says "about to snap". Match completed actions only.
LINE_SNAP_KEYWORDS = (
    "鱼线断了", "鱼线崩断", "断线", "鱼跑了", "逃走了", "脱钩",
    "line has snapped", "line snapped", "line has broken", "line broke",
    "fish got away", "fish escaped", "fish has escaped",
)
BLOCKING_OVERLAY_PROMPT_KEYWORDS = (
    "点击任意处领取奖励",
    "点击任意位置领取奖励",
    "点击任意区域领取奖励",
    "点击空白处领取奖励",
    "点击屏幕领取奖励",
    "点击任意处领取",
    "点击任意位置领取",
    "点击任意区域领取",
    "点击空白处领取",
    "点击屏幕领取",
    "点击领取奖励",
    "领取今日奖励",
    "点击屏幕继续",
    "点击空白处继续",
    "点击任意位置继续",
    "点击任意处继续",
    "点击任意区域继续",
    "点击继续",
)
BLOCKING_MONTHLY_CARD_CLAIM_KEYWORDS = (
    "种星月卡每日福利",
    "月卡每日福利",
    "每日月卡福利",
    "每日福利领取",
    "点击任意处领取奖励",
    "点击任意位置领取奖励",
    "点击任意区域领取奖励",
    "点击空白处领取奖励",
    "点击屏幕领取奖励",
    "点击任意处领取",
    "点击任意位置领取",
    "点击任意区域领取",
    "点击空白处领取",
    "点击屏幕领取",
    "点击领取奖励",
    "领取今日奖励",
)
BLOCKING_OVERLAY_TITLE_KEYWORDS = (
    "种星月卡每日福利",
    "种星月卡",
    "月卡每日福利",
    "每日福利",
    "获得物品",
    "恭喜获得",
)
BLOCKING_PURCHASE_FORBID_KEYWORDS = ("购买", "充值", "支付")
BLOCKING_OVERLAY_FORBID_KEYWORDS = ("购买", "续费", "充值", "支付", "前往", "退出游戏", "确定退出")
BLOCKING_EXIT_FORBID_KEYWORDS = ("退出游戏", "确定退出")
FRIEND_SUMMARY_KEYWORDS = ("好友互动总结", "难忘的互动记录", "更多卫星待解锁")
PHONE_MENU_APP_KEYWORDS = (
    "奇物商城",
    "星海唤舟",
    "活动中心",
    "络米足迹",
    "万象收藏",
    "友呼",
    "星湾",
    "问田",
    "星订单",
    "备忘录",
    "小街角",
)
QUICK_FOOD_PANEL_KEYWORDS = ("力气耗尽时可依次食用",)

CENTER_TOAST_ROI = (260, 110, 760, 250)
BLOCKING_PROMPT_ROI = (300, 540, 680, 175)
BLOCKING_MODAL_ROI = (200, 90, 880, 480)
BLOCKING_DISMISS_POINT = (640, 675)
BLOCKING_DISMISS_ALT_POINTS = ((640, 590), (640, 675))
FRIEND_SUMMARY_TITLE_ROI = (190, 80, 450, 155)
FRIEND_SUMMARY_CLOSE_ROI = (1024, 78, 72, 130)
FRIEND_SUMMARY_CLOSE_POINT = (1062, 123)
FRIENDSHIP_STARS_ROI = (530, 120, 220, 136)
FRIENDSHIP_TITLE_ROI = (386, 309, 508, 104)
FRIENDSHIP_PROMPT_ROI = (365, 550, 550, 148)
# Left-side item gain toast (1280x720 verified on real catch recordings):
# Circular fish icon sits at x=22..62, y=390..432; bold white fish name starts at x≈69, y≈400.
# Long English names extend farther right than the original Chinese crop.
CATCH_TOAST_ROI = (64, 386, 450, 52)
# Stacked-toast fallback when another gain banner pushes the fish row upward.
CATCH_TOAST_STACK_ROI = (64, 326, 450, 128)
# Cream dialogue text body for first-time / special catch announcements.
DIALOGUE_TEXT_ROI = (370, 540, 530, 128)
CATCH_TOAST_MIN_OCR_SCORE = 0.72
DIALOGUE_CATCH_MIN_OCR_SCORE = 0.65

MAX_EAT_ATTEMPTS = 2

_BRACKET_NAME_RE = re.compile(r"[「『【《]([^」』】》\s]{2,12})[」』】》]")
_LEADING_PREFIX_RE = re.compile(r"^(?:恭喜)?(?:获得了?|钓到了?|钓上了?|捕获了?|[+＋]\s*\d+)\s*")
_TRAILING_QTY_RE = re.compile(r"\s*(?:[xX×*＋+]\s*\d+|\d+\s*[条尾个只份])+$")
_RADIANT_SUFFIX_RE = re.compile(r"(?:的?焕彩个体|[（(\[【·•\s]+焕彩[）)\]】]?|焕彩$).*$")
_DIALOGUE_TAIL_NAME_RE = re.compile(
    r"(?:第一次钓到了|钓到了|钓上了|捕获了|竟然是少见的|是少见的|……是)[^。！？!\n]{0,32}?(?:的|是)([\u4e00-\u9fff]{2,10})(?:[。！？!\s]|$)"
)
_NON_NAME_CHARS_RE = re.compile(r"[^\u4e00-\u9fffA-Za-z0-9·•\-]")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_RADIANT_KEYWORDS = ("焕彩个体", "焕发了新光彩", "焕彩")
_ENGLISH_NAMES_PATTERN = "|".join(
    re.escape(name) for name in sorted(ENGLISH_FISH_ALIASES, key=len, reverse=True)
)
_ENGLISH_CATCH_NAME_RE = re.compile(
    r"\b(?:my first|caught a radiant variant of|i(?:ve)? (?:just )?caught|"
    r"(?:what a catch|a catch|got you)(?: its)?|its (?:my|the) \d+(?:st|nd|rd|th)) "
    r"(?:(?:a|an|the|\d+) )?(?:rare )?"
    rf"(?P<name>{_ENGLISH_NAMES_PATTERN})\b"
)
_ENGLISH_RADIANT_CATCH_RE = re.compile(r"\b(?:radiant variant|new radiant glow)\b")
_ENGLISH_GAIN_PREFIX_RE = re.compile(r"^(?:obtained|received)\s*:?\s+", re.IGNORECASE)
_ENGLISH_RADIANT_LABEL_RE = re.compile(r"\s*[\[(（]\s*radiant\s*[\])）]\s*$", re.IGNORECASE)
_ENGLISH_OVERLAY_PROMPT_RE = re.compile(r"\b(?:click|tap) anywhere to (?:close|continue|claim|collect)\b")
_ENGLISH_OVERLAY_FORBID_RE = re.compile(
    r"\b(?:buy|purchase|renew|pay|payment|top up|subscribe|log out|logout|sign out|"
    r"(?:exit|quit)(?: the)? game)\b"
)
_ENGLISH_REWARD_TITLES = ("items obtained", "obtained items", "rewards obtained", "rewards received")
_HARVEST_IGNORE_SUBSTRINGS = (
    "点击",
    "继续",
    "屏幕",
    "空白",
    "背包",
    "力气",
    "工具",
    "食物",
    "烹饪",
    "摇树",
    "新纪录",
    "新记录",
    "尺寸",
    "厘米",
    "图鉴",
    "足迹",
    "经验",
    "首次",
    "第一次",
    "任务",
    "培育",
    "鲜花",
    "焕彩",
    "显示",
    "布景",
    "提示",
    "前往",
    "进度",
    "追踪",
    "委托",
    "广场",
    "商店",
    "对话",
    "聊天",
    "采访",
    "收集",
    "放置",
    "建造",
    "装饰",
)


@dataclass(frozen=True)
class CatchOcrResult:
    """Structured result of fish-catch OCR (species name + radiant `焕彩` flag)."""

    name: str | None = None
    is_radiant: bool = False


def is_radiant_catch_text(texts: Iterable[str]) -> bool:
    """Return True when catch OCR lines indicate a radiant (`焕彩`) individual."""
    lines = [t for t in texts if isinstance(t, str)]
    joined = "".join("".join(lines).split()).replace("煥", "焕").replace("發", "发")
    if any(kw in joined for kw in _RADIANT_KEYWORDS):
        return True
    if _ENGLISH_RADIANT_CATCH_RE.search(normalize_english_ocr_text(" ".join(lines))):
        return True
    return any(_ENGLISH_RADIANT_LABEL_RE.search(_TRAILING_QTY_RE.sub("", line)) for line in lines)


def _match_known_fish_in_text(text: str, *, prefer_rightmost: bool = True) -> str | None:
    """Match an official 《星布谷地》 fish name inside `text` (rightmost & longest wins)."""
    if not text:
        return None
    normalized = normalize_fish_lookup_name(text) if len(text) <= 12 else text
    if normalized in ALL_KNOWN_FISH_NAMES:
        return normalized
    best: tuple[int, int, str] | None = None
    for candidate in ALL_KNOWN_FISH_NAMES:
        pos = text.rfind(candidate) if prefer_rightmost else text.find(candidate)
        if pos < 0:
            continue
        end_pos = pos + len(candidate)
        score = (end_pos, len(candidate), candidate) if prefer_rightmost else (len(candidate), -pos, candidate)
        if best is None or score > best:
            best = score
    return best[2] if best is not None else None


def extract_catch_info(texts: Iterable[str], *, dialogue_only: bool = False) -> CatchOcrResult:
    """Extract fish species name and radiant (`焕彩`) flag from dialogue or toast OCR lines."""
    lines = [t.strip() for t in texts if isinstance(t, str) and t.strip()]
    if not lines:
        return CatchOcrResult()

    is_radiant = is_radiant_catch_text(lines)
    joined = "".join(lines)
    joined_spaced = " ".join(lines)

    # Strip trailing radiant phrase so the fish species name sits directly at the tail.
    core = _RADIANT_SUFFIX_RE.sub("", joined)

    if dialogue_only:
        english_match = _ENGLISH_CATCH_NAME_RE.search(normalize_english_ocr_text(joined_spaced))
        if english_match:
            return CatchOcrResult(ENGLISH_FISH_ALIASES[english_match["name"]], is_radiant)

        # 1. Exact catalog match on real 《星布谷地》 catch dialogues (handles descriptive modifiers
        #    like "第一次钓到了和海里的鲷鱼有点像的罗非鱼" and "……草鱼的焕彩个体").
        has_catch_cue = any(
            cue in joined
            for cue in ("钓到了", "钓上了", "捕获了", "上钩了", "焕发了新光彩", "焕彩个体", "少见的")
        )
        if has_catch_cue or is_radiant:
            known = _match_known_fish_in_text(core, prefer_rightmost=True)
            if known:
                return CatchOcrResult(name=known, is_radiant=is_radiant)

        # 2. Bracketed fallback (e.g. 「红鲤鱼」).
        bracket_match = _BRACKET_NAME_RE.search(joined_spaced)
        if bracket_match:
            candidate = _NON_NAME_CHARS_RE.sub("", bracket_match.group(1))
            if 2 <= len(candidate) <= 10 and _CJK_RE.search(candidate):
                if not any(bad in candidate for bad in _HARVEST_IGNORE_SUBSTRINGS):
                    return CatchOcrResult(name=candidate, is_radiant=is_radiant)

        # 3. Future-species clause-tail fallback for descriptive sentences not yet in static catalog.
        tail_match = _DIALOGUE_TAIL_NAME_RE.search(core)
        if tail_match:
            candidate = _NON_NAME_CHARS_RE.sub("", tail_match.group(1))
            if 2 <= len(candidate) <= 10 and _CJK_RE.search(candidate):
                if not any(bad in candidate for bad in _HARVEST_IGNORE_SUBSTRINGS):
                    return CatchOcrResult(name=candidate, is_radiant=is_radiant)

        # 4. Short prefix-stripped fallback.
        for raw in lines:
            if _LEADING_PREFIX_RE.search(raw) is None:
                continue
            cleaned = _RADIANT_SUFFIX_RE.sub("", raw)
            cleaned = _LEADING_PREFIX_RE.sub("", cleaned)
            cleaned = _TRAILING_QTY_RE.sub("", cleaned)
            cleaned = _NON_NAME_CHARS_RE.sub("", cleaned)
            if 2 <= len(cleaned) <= 10 and _CJK_RE.search(cleaned):
                if not any(bad in cleaned for bad in _HARVEST_IGNORE_SUBSTRINGS):
                    return CatchOcrResult(name=cleaned, is_radiant=is_radiant)
        return CatchOcrResult(name=None, is_radiant=is_radiant)

    # Match known fish across all toast lines before considering unknown Chinese names.
    cleaned_lines: list[tuple[str, str]] = []
    for raw in lines:
        cleaned = _RADIANT_SUFFIX_RE.sub("", raw)
        cleaned = _LEADING_PREFIX_RE.sub("", cleaned)
        cleaned = _TRAILING_QTY_RE.sub("", cleaned)
        cleaned = _ENGLISH_RADIANT_LABEL_RE.sub("", cleaned)
        cleaned = _ENGLISH_GAIN_PREFIX_RE.sub("", cleaned)
        name = normalize_fish_lookup_name(cleaned)
        if name in ALL_KNOWN_FISH_NAMES:
            return CatchOcrResult(name=name, is_radiant=is_radiant)

        compact = _NON_NAME_CHARS_RE.sub("", cleaned)
        if compact and _CJK_RE.search(compact):
            name = normalize_fish_lookup_name(compact)
            if name in ALL_KNOWN_FISH_NAMES:
                return CatchOcrResult(name=name, is_radiant=is_radiant)
            cleaned_lines.append((raw, compact))

    bracket_match = _BRACKET_NAME_RE.search(joined_spaced)
    if bracket_match:
        candidate = _NON_NAME_CHARS_RE.sub("", bracket_match.group(1))
        if 2 <= len(candidate) <= 10 and _CJK_RE.search(candidate):
            if not any(bad in candidate for bad in _HARVEST_IGNORE_SUBSTRINGS):
                return CatchOcrResult(name=candidate, is_radiant=is_radiant)

    for raw, cleaned in cleaned_lines:
        if "%" in raw or "％" in raw or any(ch.isdigit() for ch in cleaned):
            continue
        if not (2 <= len(cleaned) <= 10) or not _CJK_RE.search(cleaned):
            continue
        if any(bad in cleaned for bad in _HARVEST_IGNORE_SUBSTRINGS):
            continue
        return CatchOcrResult(name=cleaned, is_radiant=is_radiant)
    return CatchOcrResult(name=None, is_radiant=is_radiant)


def extract_catch_name(texts: Iterable[str], *, dialogue_only: bool = False) -> str | None:
    """Extract a clean fish/item name from catch dialogue or left-HUD gain toast OCR lines."""
    return extract_catch_info(texts, dialogue_only=dialogue_only).name


def score_catch_toast_frame(frame: np.ndarray | None) -> float:
    """Fast (<0.1ms), rarity-color-invariant score for the left-side fish gain toast (1280x720).

    The toast appears right as the fish is lifted out of the water (~1.7–2.1s *before*
    the bottom-right idle `Tab` HUD returns) and lasts ~0.85–0.95s, so capturing it
    during `run_reel_loop` is essential for reliable fish-name OCR.
    """
    if frame is None or getattr(frame, "ndim", 0) != 3:
        return 0.0
    h, w = frame.shape[:2]
    if w != 1280 or h != 720:
        return 0.0

    # 1. Crisp left-aligned white text inside the toast text band (x=68..220, y=396..426).
    inner = frame[396:426, 68:220]
    hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
    white_mask = (hsv[:, :, 1] < 55) & (hsv[:, :, 2] > 205)
    white_px = int(white_mask.sum())
    if white_px < 55 or white_px > 2600:
        return 0.0
    if int(white_mask[:, :60].sum()) < 45:
        return 0.0

    # 2. Dark translucent pill behind the text (either darker than above/below, or dark night bg).
    pill_v = cv2.cvtColor(frame[388:434, 66:220], cv2.COLOR_BGR2HSV)[:, :, 2].astype(np.float32)
    above_v = float(cv2.cvtColor(frame[364:384, 66:220], cv2.COLOR_BGR2HSV)[:, :, 2].mean())
    below_v = float(cv2.cvtColor(frame[438:458, 66:220], cv2.COLOR_BGR2HSV)[:, :, 2].mean())
    pill_bg_v = float(np.percentile(pill_v, 45))
    dark_drop = max(0.0, 0.5 * (above_v + below_v) - pill_bg_v)
    if dark_drop < 10.0 and pill_bg_v > 75.0:
        return 0.0

    # 3. Sharp circular fish-icon badge edge at x=22..64, y=390..432 (rarity-color-invariant).
    icon_gray = cv2.cvtColor(frame[390:432, 22:64], cv2.COLOR_BGR2GRAY)
    edge_px = int((cv2.Canny(icon_gray, 50, 140) > 0).sum())
    if edge_px < 60:
        return 0.0

    return float(min(white_px, 600)) * (1.0 + min(dark_drop, 80.0) / 40.0) + min(edge_px, 250) * 0.5


# Circular fish-icon badge in the left-side gain toast (x=22..64, y=390..432 in 1280x720).
_TOAST_BADGE_CX = 43
_TOAST_BADGE_CY = 411
_TOAST_BADGE_R = 21
_TOAST_BADGE_GY, _TOAST_BADGE_GX = np.ogrid[
    -_TOAST_BADGE_R : _TOAST_BADGE_R + 1,
    -_TOAST_BADGE_R : _TOAST_BADGE_R + 1,
]
_TOAST_BADGE_DIST = np.hypot(_TOAST_BADGE_GX, _TOAST_BADGE_GY)
# Sample the outer badge background annulus (r=14..19), avoiding the inner fish sprite and white border.
_TOAST_BADGE_RING_MASK = (_TOAST_BADGE_DIST >= 14.0) & (_TOAST_BADGE_DIST <= 19.0)


def classify_catch_toast_rarity(
    frame: np.ndarray | None,
    *,
    center_y: int = _TOAST_BADGE_CY,
) -> tuple[str, tuple[int, int, int] | None]:
    """Classify the left-side fish gain toast badge color into a rarity tier.

    Returns `(rarity, median_bgr)` where `rarity` is one of
    `"gold" | "purple" | "blue" | "green" | "normal" | "unknown"` (fail-closed)
    and `median_bgr` is the `(B, G, R)` median of the badge background annulus
    for offline telemetry verification.
    """
    if frame is None or getattr(frame, "ndim", 0) != 3:
        return ("unknown", None)
    h, w = frame.shape[:2]
    if w != 1280 or h != 720:
        return ("unknown", None)
    cy = int(center_y)
    cx = _TOAST_BADGE_CX
    r = _TOAST_BADGE_R
    if cy - r < 0 or cy + r >= h or cx - r < 0 or cx + r >= w:
        return ("unknown", None)

    patch = frame[cy - r : cy + r + 1, cx - r : cx + r + 1]
    pts = patch[_TOAST_BADGE_RING_MASK].astype(np.float32)
    if pts.size == 0:
        return ("unknown", None)

    med_b, med_g, med_r = (
        int(round(float(np.median(pts[:, 0])))),
        int(round(float(np.median(pts[:, 1])))),
        int(round(float(np.median(pts[:, 2])))),
    )
    med_bgr = (med_b, med_g, med_r)

    b = pts[:, 0]
    g = pts[:, 1]
    red = pts[:, 2]
    max_c = np.maximum(np.maximum(b, g), red)
    min_c = np.minimum(np.minimum(b, g), red)

    # Consistent with Petit Planet's circular item rarity palette (see `cooking_vision.py`):
    # gold (warm amber/yellow), purple (violet/magenta), blue (sky/azure), green (emerald), normal (neutral grey).
    is_gold = (red - b >= 70.0) & (g - b >= 45.0) & (red >= 150.0) & (g >= 115.0) & (b <= 125.0)
    is_purple = (b - g >= 16.0) & (red - g >= 14.0) & (max_c >= 95.0) & (max_c <= 235.0)
    is_blue = (~is_purple) & (b - red >= 35.0) & (b >= 120.0) & (g >= 80.0) & (b - g >= 8.0)
    is_green = (~is_gold) & (g - red >= 22.0) & (g - b >= 18.0) & (g >= 105.0)
    is_normal = (
        (~is_gold)
        & (~is_purple)
        & (~is_blue)
        & (~is_green)
        & ((max_c - min_c) <= 22.0)
        & (max_c >= 140.0)
        & (max_c <= 238.0)
    )

    ratios = (
        ("gold", float(is_gold.mean())),
        ("purple", float(is_purple.mean())),
        ("blue", float(is_blue.mean())),
        ("green", float(is_green.mean())),
        ("normal", float(is_normal.mean())),
    )
    best_name, best_ratio = max(ratios, key=lambda item: item[1])
    min_req = 0.25 if best_name in ("gold", "purple") else 0.35
    if best_ratio >= min_req:
        return (best_name, med_bgr)
    return ("unknown", med_bgr)


def inspect_catch_toast_rarity(
    toast_frames: Sequence[np.ndarray] = (),
) -> tuple[str | None, tuple[int, int, int] | None]:
    """Return `(rarity, median_bgr)` from the highest-scoring buffered catch toast frame."""
    best_frame: np.ndarray | None = None
    best_score = 0.0
    for frame in toast_frames:
        sc = score_catch_toast_frame(frame)
        if sc > best_score:
            best_score = sc
            best_frame = frame
    if best_frame is None:
        return (None, None)
    return classify_catch_toast_rarity(best_frame)


def filter_catch_ocr_hits(
    hits: Sequence,
    *,
    roi: tuple[int, int, int, int],
    min_score: float = CATCH_TOAST_MIN_OCR_SCORE,
    single_line: bool = True,
) -> list[str]:
    """Filter OCR hits by confidence and text-box geometry, rejecting full-ROI fallback noise."""
    _, _, rw, rh = roi
    accepted: list[tuple[tuple[float, int], str]] = []
    for hit in hits:
        text = getattr(hit, "text", None)
        if not isinstance(text, str) or not text.strip():
            continue
        score = float(getattr(hit, "score", 1.0) or 0.0)
        if score < min_score:
            continue
        box = getattr(hit, "box", None)
        bx, by = 0, 0
        if isinstance(box, (tuple, list)) and len(box) == 4:
            bx, by, bw, bh = map(int, box)
            # MaaFramework PaddleOCR returns box == full ROI when text detection finds nothing.
            if abs(bw - rw) <= 4 and abs(bh - rh) <= 4 and bh >= 44:
                continue
            if single_line and (bh < 10 or bh > 46):
                continue
        # Dialogue may wrap a species name across lines. Keep the screen reading order.
        order = (-score, 0) if single_line else (by, bx)
        accepted.append((order, text.strip()))
    accepted.sort(key=lambda item: item[0])
    return [text for _, text in accepted]


def _read_catch_dialogue(runtime, frame: np.ndarray | None) -> CatchOcrResult:
    if frame is None:
        return CatchOcrResult()
    roi = scale_bottom_anchored_roi(
        DIALOGUE_TEXT_ROI,
        getattr(runtime, "capture_vertical_scale", 1.0),
        pad_y=4,
    )
    texts = filter_catch_ocr_hits(
        runtime.ocr(roi=roi, frame=frame),
        roi=roi,
        min_score=DIALOGUE_CATCH_MIN_OCR_SCORE,
        single_line=False,
    )
    return extract_catch_info(texts, dialogue_only=True)


def recognize_catch_info(
    runtime,
    *,
    dialogue_frame: np.ndarray | None = None,
    toast_frames: Sequence[np.ndarray] = (),
    live_fallback: bool = True,
) -> CatchOcrResult:
    """Recognize fish name & radiant (`焕彩`) flag from new-catch dialogue or buffered toast frames."""
    info = _read_catch_dialogue(runtime, dialogue_frame)
    if info.name:
        return info
    is_radiant = info.is_radiant

    for frame in toast_frames:
        if frame is None:
            continue
        t_hits = runtime.ocr(roi=CATCH_TOAST_ROI, frame=frame)
        t_texts = filter_catch_ocr_hits(
            t_hits,
            roi=CATCH_TOAST_ROI,
            min_score=CATCH_TOAST_MIN_OCR_SCORE,
            single_line=True,
        )
        info = extract_catch_info(t_texts)
        is_radiant = is_radiant or info.is_radiant
        if info.name:
            return CatchOcrResult(name=info.name, is_radiant=is_radiant)

    # Secondary check on wider stacked-toast ROI (top buffered frame only) in case a 2nd item
    # shifted the fish toast upward.
    if toast_frames and toast_frames[0] is not None:
        s_hits = runtime.ocr(roi=CATCH_TOAST_STACK_ROI, frame=toast_frames[0])
        s_texts = filter_catch_ocr_hits(
            s_hits,
            roi=CATCH_TOAST_STACK_ROI,
            min_score=CATCH_TOAST_MIN_OCR_SCORE,
            single_line=True,
        )
        info = extract_catch_info(s_texts)
        is_radiant = is_radiant or info.is_radiant
        if info.name:
            return CatchOcrResult(name=info.name, is_radiant=is_radiant)

    if live_fallback:
        live = runtime.capture()
        if live is not None:
            l_hits = runtime.ocr(roi=CATCH_TOAST_ROI, frame=live)
            l_texts = filter_catch_ocr_hits(
                l_hits,
                roi=CATCH_TOAST_ROI,
                min_score=CATCH_TOAST_MIN_OCR_SCORE,
                single_line=True,
            )
            info = extract_catch_info(l_texts)
            is_radiant = is_radiant or info.is_radiant
            if info.name:
                return CatchOcrResult(name=info.name, is_radiant=is_radiant)
    return CatchOcrResult(name=None, is_radiant=is_radiant)


def finish_catch_dialogue(
    runtime,
    vision: FishingVision,
    detect_dialogue,
    *,
    dialogue_frame: np.ndarray | None = None,
    toast_frames: Sequence[np.ndarray] = (),
    harvest_counts: Counter[str] | None = None,
) -> CatchOcrResult:
    """Read every catch page before dismissing it and accumulate a single catch result."""
    frame = dialogue_frame if dialogue_frame is not None else runtime.capture()
    hit = detect_dialogue(frame) if frame is not None else None
    name = None
    radiant = False
    for _ in range(8):
        if runtime.stopped:
            break
        # Wait briefly for the last words to render. In particular, 焕彩 is near the end.
        for _ in range(4):
            if getattr(hit, "kind", None) != "typing" or runtime.stopped:
                break
            runtime.sleep(0.18)
            newer = runtime.capture()
            if newer is not None:
                frame, hit = newer, detect_dialogue(newer)
        if runtime.stopped:
            break
        info = _read_catch_dialogue(runtime, frame)
        name = name or info.name
        radiant |= info.is_radiant

        runtime.press_key("skip", post_delay=0.45)
        if runtime.stopped:
            break
        frame = runtime.capture()
        hit = detect_dialogue(frame) if frame is not None else None
        if hit is None and not is_idle_hud(vision, frame):
            runtime.sleep(0.35)
            frame = runtime.capture()
            hit = detect_dialogue(frame) if frame is not None else None
        if hit is None:
            break

    if harvest_counts is None:
        return CatchOcrResult(is_radiant=radiant)
    if name is None and not runtime.stopped:
        fallback = recognize_catch_info(runtime, toast_frames=toast_frames)
        name = fallback.name
        radiant |= fallback.is_radiant
    if name:
        harvest_counts[name] += 1
    return CatchOcrResult(name=name, is_radiant=radiant)


def recognize_catch_name(
    runtime,
    *,
    dialogue_frame: np.ndarray | None = None,
    toast_frames: Sequence[np.ndarray] = (),
    live_fallback: bool = True,
) -> str | None:
    """Recognize the caught fish name from new-catch dialogue or buffered reel toast frames."""
    return recognize_catch_info(
        runtime,
        dialogue_frame=dialogue_frame,
        toast_frames=toast_frames,
        live_fallback=live_fallback,
    ).name


def format_harvest_summary(
    counts: Counter[str],
    total_catches: int,
    fish_rarity: dict[str, str] | None = None,
) -> str:
    """Format caught fish counts into a concise human-readable log summary, marking purple/gold fish."""
    if not counts:
        return ""
    from fish_rarity import resolve_fish_rarity

    rarity_hints = fish_rarity or {}

    def _sort_key(item: tuple[str, int]) -> tuple[int, int]:
        name, cnt = item
        tier = resolve_fish_rarity(name, rarity_hints.get(name))
        rank = 0 if tier == "gold" else (1 if tier == "purple" else 2)
        return (rank, -cnt)

    parts: list[str] = []
    for name, cnt in sorted(counts.items(), key=_sort_key):
        tier = resolve_fish_rarity(name, rarity_hints.get(name))
        badge = "[金]" if tier == "gold" else ("[紫]" if tier == "purple" else "")
        parts.append(f"{name}{badge} ×{cnt}")
    body = "、".join(parts)
    named_total = sum(counts.values())
    if total_catches > named_total:
        return f"{body}（未识别名称 ×{total_catches - named_total}）"
    return body


# Normalized 1280x720 ROIs (scaled 2/3 from 1920x1080 verified coordinates, with upward/left
# tolerance for ~21-25 px bordered-window titlebar/DPI capture offsets).
BITE_SEARCH_ROI = (80, 40, 1120, 620)
TOOL_TAB_ROI = (1160, 535, 110, 95)
ROD_ACTION_ROI = (1104, 598, 90, 114)
# While aiming (holding LMB) or with the line cast in water, jump & Tab hide and
# the same white fishing-rod action silhouette shifts +70 px to the right (x: 1133 -> 1203).
ROD_ACTION_ACTIVE_ROI = (1176, 598, 90, 114)
WHEEL_SEARCH_ROI = (390, 115, 500, 485)
WHEEL_BADGE_ROI = (1035, 40, 235, 110)
WHEEL_CENTER_XY = (640, 360)
WHEEL_ROD_DEFAULT_XY = (642, 206)
RED_LINE_ROI = (80, 100, 1120, 480)

BITE_SCALES = (0.72, 0.80, 0.88, 0.96, 1.00, 1.08, 1.18, 1.30)
BITE_CC_THRESHOLD = 0.78
BITE_SQ_THRESHOLD = 0.70
ASSIST_DIM_ROD_BITE_CC_THRESHOLD = 0.90
ASSIST_DIM_ROD_BITE_SQ_THRESHOLD = 0.92

TOOL_TAB_CC_THRESHOLD = 0.75
TOOL_TAB_SQ_THRESHOLD = 0.75
ROD_ACTION_CC_THRESHOLD = 0.62
FULLSCREEN_ROD_SCALES = (1.0, 0.95, 0.90, 0.85)
DIM_ROD_MIN_BRIGHTNESS = 170
DIM_ROD_CC_THRESHOLD = 0.80
WHEEL_ROD_CC_THRESHOLD = 0.62
VK_TAB = 0x09

# Reeling & anti-snap control timings (grounded in 《星布谷地》 fishing mechanics:
# across all 7 sea-fish struggle profiles, continuous pull during a red danger state snaps
# the line at 0.80s, ANY single non-input render frame resets the danger timer to 0.0s,
# red-state exit also requires a non-input frame once its duration elapses, and pulling
# during red always beats releasing by 0.25-1.30 m/s).
INITIAL_LIFT_HOLD_S = 1.10
RED_HOLD_S = 0.16
RED_RELEASE_S = 0.045
RED_CLEAR_CONFIRM_FRAMES = 1
# Backward-compatible aliases (old pulsed-tap naming).
RED_TAP_PULSE_S = RED_HOLD_S
RED_TAP_INTERVAL_S = RED_HOLD_S + RED_RELEASE_S
# HDR red-blind safety heartbeat: caps continuous hold well below the 0.80s snap ceiling
# (~91% duty cycle) ONLY when Windows HDR is active (washing out HSV red detection).
# Normal SDR sessions keep 100% pure continuous hold whenever no red line is present.
HDR_HEARTBEAT_HOLD_S = 0.48
HDR_HEARTBEAT_RELEASE_S = 0.045
# Minimum continuous hold before an entry-red flush fires (avoids double-flushing on 1-frame flicker).
_RED_ENTRY_MIN_HOLD_S = 0.08
_RED_EVENT_DEBOUNCE_S = 0.35


@dataclass(frozen=True)
class BiteHit:
    scale: float
    cc_score: float
    sq_score: float
    box: tuple[int, int, int, int]


@dataclass(frozen=True)
class ReelResult:
    outcome: str  # "caught" | "new_catch" | "timeout" | "focus_lost" | "stopped"
    red_events: int
    used_background: bool
    dialogue_frame: np.ndarray | None = None
    catch_toast_frames: tuple[np.ndarray, ...] = ()
    toast_detected: bool = False

    @property
    def catch_toast_frame(self) -> np.ndarray | None:
        return self.catch_toast_frames[0] if self.catch_toast_frames else None


def _lines_compatible(
    a: tuple[int, int, int, int],
    b: tuple[int, int, int, int],
    *,
    max_angle_deg: float = 18.0,
    max_perp_px: float = 24.0,
) -> bool:
    """Return True if two line segments share orientation and lie near the same line."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    avx, avy = float(ax2 - ax1), float(ay2 - ay1)
    bvx, bvy = float(bx2 - bx1), float(by2 - by1)
    alen = math.hypot(avx, avy)
    if alen < 1.0:
        return False
    angle_a = math.atan2(avy, avx)
    angle_b = math.atan2(bvy, bvx)
    angle_diff = abs((angle_b - angle_a + math.pi / 2.0) % math.pi - math.pi / 2.0)
    if angle_diff >= math.radians(max_angle_deg):
        return False
    mx = (bx1 + bx2) * 0.5 - ax1
    my = (by1 + by2) * 0.5 - ay1
    perp = abs(avx * my - avy * mx) / alen
    return perp <= max_perp_px


def _segments_match_static_bg(
    seg: tuple[int, int, int, int],
    bg_seg: tuple[int, int, int, int],
    *,
    max_angle_deg: float = 18.0,
    max_perp_px: float = 28.0,
    margin_px: float = 36.0,
) -> bool:
    """Return True when `seg` overlaps a static background segment sampled during the white-line lift."""
    if not _lines_compatible(seg, bg_seg, max_angle_deg=max_angle_deg, max_perp_px=max_perp_px):
        return False
    bx1, by1, bx2, by2 = bg_seg
    bvx, bvy = float(bx2 - bx1), float(by2 - by1)
    blen = math.hypot(bvx, bvy)
    if blen < 1.0:
        return False
    ux, uy = bvx / blen, bvy / blen
    ax1, ay1, ax2, ay2 = seg
    p1 = (ax1 - bx1) * ux + (ay1 - by1) * uy
    p2 = (ax2 - bx1) * ux + (ay2 - by1) * uy
    lo, hi = (p1, p2) if p1 <= p2 else (p2, p1)
    return hi >= -margin_px and lo <= blen + margin_px


class RoundLineLock:
    """Latch a broad search region around the active fishing line for the current reel round.

    Once two geometrically compatible line observations confirm the line's position,
    restricting subsequent checks to a padded bounding box around that line prevents
    unrelated red shore/lantern/NPC details elsewhere in the water band from triggering
    false anti-snap pauses.
    """

    def __init__(self, bounds: tuple[int, int, int, int] = RED_LINE_ROI):
        self._bounds = bounds
        self.region: tuple[int, int, int, int] | None = None
        self._anchor: tuple[int, int, int, int] | None = None
        self._box: tuple[int, int, int, int] | None = None
        self._samples = 0

    def reset(self) -> None:
        self.region = None
        self._anchor = None
        self._box = None
        self._samples = 0

    def observe(self, line: tuple[int, int, int, int] | None) -> tuple[int, int, int, int] | None:
        if self.region is not None or line is None:
            return self.region
        x1, y1, x2, y2 = line
        seg_box = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
        if self._anchor is not None and _lines_compatible(self._anchor, line):
            ax0, ay0, ax1, ay1 = self._box or seg_box
            self._box = (min(ax0, seg_box[0]), min(ay0, seg_box[1]), max(ax1, seg_box[2]), max(ay1, seg_box[3]))
            self._samples += 1
        else:
            self._anchor = line
            self._box = seg_box
            self._samples = 1
        if self._samples >= 2 and self._box is not None:
            bx, by, bw, bh = self._bounds
            x0 = max(bx, self._box[0] - 110)
            y0 = max(by, self._box[1] - 75)
            x1_clamped = min(bx + bw, self._box[2] + 110)
            y1_clamped = min(by + bh, self._box[3] + 75)
            if x1_clamped - x0 >= 140 and y1_clamped - y0 >= 60:
                self.region = (x0, y0, x1_clamped - x0, y1_clamped - y0)
        return self.region


def tool_tab_match_scores(frame: np.ndarray, template: np.ndarray) -> tuple[float, float]:
    """Match the idle Tab badge, allowing the equipped tool to change above the keycap."""
    def scores(crop: np.ndarray, tpl: np.ndarray) -> tuple[float, float]:
        th, tw = tpl.shape[:2]
        if crop.shape[0] < th or crop.shape[1] < tw:
            return (0.0, 0.0)
        corr = cv2.matchTemplate(crop, tpl, cv2.TM_CCOEFF_NORMED)
        _, cc, _, (x, y) = cv2.minMaxLoc(corr)
        patch = crop[y:y + th, x:x + tw]
        sq = 1.0 - float(cv2.matchTemplate(patch, tpl, cv2.TM_SQDIFF_NORMED)[0, 0])
        return float(cc), sq

    x, y, w, h = TOOL_TAB_ROI
    full_scores = scores(frame[y:y + h, x:x + w], template)
    if full_scores[0] >= TOOL_TAB_CC_THRESHOLD and full_scores[1] >= TOOL_TAB_SQ_THRESHOLD:
        return full_scores

    # The top of tool_tab.png includes the rim of the fishing tool. Compare only
    # the bottom keycap so a watering bucket or a differently sized tool can match.
    key_cap = template[12:]
    kh, kw = key_cap.shape[:2]
    if kh == 0:
        return full_scores
    crop = frame[y:660, x:]
    for scale in (1.0, 0.90, 1.10):
        tpl = key_cap if scale == 1.0 else cv2.resize(key_cap, (kw, round(kh * scale)))
        cc, sq = scores(crop, tpl)
        if cc >= 0.82 and sq >= 0.85:
            return cc, sq
    return full_scores


class FishingVision:
    """Fast local OpenCV detectors for 《星布谷地》 fishing cues (1280x720)."""

    def __init__(self, image_root: Path = RESOURCE / "image" / "fishing", *, fullscreen: bool = False):
        self._fullscreen = fullscreen
        self._image_root = image_root
        self._bite_templates: list[tuple[float, np.ndarray]] = []
        self._bite_templates_half: list[tuple[float, np.ndarray]] = []
        self._max_bite_dim: int = 32
        self._tool_tab: np.ndarray | None = None
        self._rod_action_templates: list[np.ndarray] = []
        self._wheel_rod_mask: np.ndarray | None = None
        self._load_templates()

    def _load_bgr(self, filename: str) -> np.ndarray | None:
        path = self._image_root / filename
        if not path.is_file():
            return None
        raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.ndim != 3:
            return None
        return np.ascontiguousarray(raw[:, :, :3])

    def _load_gray(self, filename: str) -> np.ndarray | None:
        path = self._image_root / filename
        if not path.is_file():
            return None
        raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if raw is None or raw.ndim != 2:
            return None
        return np.ascontiguousarray(raw)

    def _load_templates(self) -> None:
        bite = self._load_bgr("bite_icon.png")
        if bite is not None:
            bh, bw = bite.shape[:2]
            max_dim = 0
            for scale in BITE_SCALES:
                sw = max(8, int(round(bw * scale)))
                sh = max(8, int(round(bh * scale)))
                interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
                scaled = bite if abs(scale - 1.0) < 1e-6 else cv2.resize(bite, (sw, sh), interpolation=interp)
                scaled_c = np.ascontiguousarray(scaled)
                self._bite_templates.append((scale, scaled_c))
                max_dim = max(max_dim, sw, sh)
                hw = max(5, int(round(sw * 0.5)))
                hh = max(5, int(round(sh * 0.5)))
                half = cv2.resize(scaled_c, (hw, hh), interpolation=cv2.INTER_AREA)
                self._bite_templates_half.append((scale, np.ascontiguousarray(half)))
            if max_dim > 0:
                self._max_bite_dim = max_dim
        self._tool_tab = self._load_bgr("tool_tab.png")
        rod_action = self._load_gray("rod_action_icon.png")
        if rod_action is not None:
            scales = FULLSCREEN_ROD_SCALES if self._fullscreen else (1.0,)
            self._rod_action_templates = [
                rod_action if scale == 1.0 else
                cv2.resize(rod_action, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                for scale in scales
            ]
        self._wheel_rod_mask = self._load_gray("wheel_rod_icon.png")

    @property
    def bite_ready(self) -> bool:
        return bool(self._bite_templates)

    @property
    def tool_tab_ready(self) -> bool:
        return self._tool_tab is not None

    @property
    def rod_action_ready(self) -> bool:
        return bool(self._rod_action_templates)

    def _match_bite_in_crop(
        self,
        sub: np.ndarray,
        ox: int,
        oy: int,
        best: BiteHit | None,
    ) -> BiteHit | None:
        sh, sw = sub.shape[:2]
        for scale, tpl in self._bite_templates:
            th, tw = tpl.shape[:2]
            if sh < th or sw < tw:
                continue
            cc_map = cv2.matchTemplate(sub, tpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(cc_map)
            cc_score = float(max_val)
            if cc_score < BITE_CC_THRESHOLD:
                continue
            lx, ly = int(max_loc[0]), int(max_loc[1])
            patch = sub[ly : ly + th, lx : lx + tw]
            sq_val = float(cv2.matchTemplate(patch, tpl, cv2.TM_SQDIFF_NORMED)[0, 0])
            sq_score = 1.0 - sq_val
            if sq_score < BITE_SQ_THRESHOLD:
                continue
            if best is None or cc_score > best.cc_score:
                best = BiteHit(
                    scale=scale,
                    cc_score=cc_score,
                    sq_score=sq_score,
                    box=(ox + lx, oy + ly, tw, th),
                )
        return best

    def detect_bite(self, frame: np.ndarray) -> BiteHit | None:
        """Multi-scale shape + color match for the golden hook bite icon.

        Pre-filters `BITE_SEARCH_ROI` at half resolution for compact warm-gold clusters
        (the bite icon is >60% bright golden yellow) and runs exact full-resolution
        8-scale template matching only inside padded candidate boxes, falling back to a
        half-resolution coarse-to-fine pyramid when warm tones cover a large area.
        """
        if not self._bite_templates:
            return None
        rx, ry, rw, rh = BITE_SEARCH_ROI
        crop = frame[ry : ry + rh, rx : rx + rw]
        ch, cw = crop.shape[:2]
        if ch < 16 or cw < 16:
            return None

        # 1. Half-res INTER_AREA luminous-gold candidate localization (avoids stride aliasing
        #    and reuses `crop_half` in step 2 coarse-to-fine pyramid fallback).
        # The bite icon is >60% bright UI gold (V_med~243, R~243, G~205, B~95), well above
        # sunlit/sunset beach sand (R~160..195).
        crop_half = cv2.resize(
            crop,
            (max(8, cw // 2), max(8, ch // 2)),
            interpolation=cv2.INTER_AREA,
        )
        hh_c, hw_c = crop_half.shape[:2]
        sx = cw / float(hw_c)
        sy = ch / float(hh_c)
        hb = crop_half[:, :, 0].astype(np.int16)
        hg = crop_half[:, :, 1].astype(np.int16)
        hr = crop_half[:, :, 2].astype(np.int16)
        gold_half = (
            (hr >= 200)
            & (hg >= 150)
            & ((hr - hb) >= 65)
            & ((hg - hb) >= 35)
        ).astype(np.uint8) * 255

        if int(cv2.countNonZero(gold_half)) < 8:
            return None

        gold_dil = cv2.dilate(
            gold_half,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
        )
        num_g, _, stats_g, _ = cv2.connectedComponentsWithStats(gold_dil)
        pad = self._max_bite_dim + 12
        boxes: list[tuple[int, int, int, int]] = []
        for lbl in range(1, num_g):
            gx, gy, gw, gh, _ = stats_g[lbl]
            # Verify raw golden pixels inside component (even 0.72x bite icon has ~28+ half-res px).
            raw_px = int(cv2.countNonZero(gold_half[gy : gy + gh, gx : gx + gw]))
            if raw_px < 8:
                continue
            x0 = max(0, int(int(gx) * sx) - pad)
            y0 = max(0, int(int(gy) * sy) - pad)
            x1 = min(cw, int(int(gx + gw) * sx) + 1 + pad)
            y1 = min(ch, int(int(gy + gh) * sy) + 1 + pad)
            boxes.append((x0, y0, x1, y1))

        if not boxes:
            return None

        # Merge overlapping candidate boxes to avoid redundant template matching.
        merged: list[list[int]] = []
        for x0, y0, x1, y1 in sorted(boxes):
            placed = False
            for mb in merged:
                if x0 <= mb[2] and x1 >= mb[0] and y0 <= mb[3] and y1 >= mb[1]:
                    mb[0] = min(mb[0], x0)
                    mb[1] = min(mb[1], y0)
                    mb[2] = max(mb[2], x1)
                    mb[3] = max(mb[3], y1)
                    placed = True
                    break
            if not placed:
                merged.append([x0, y0, x1, y1])

        total_area = sum((b[2] - b[0]) * (b[3] - b[1]) for b in merged)
        best: BiteHit | None = None
        if total_area <= int(cw * ch * 0.20) and len(merged) <= 10:
            for x0, y0, x1, y1 in merged:
                best = self._match_bite_in_crop(crop[y0:y1, x0:x1], rx + x0, ry + y0, best)
            return best

        # 2. Coarse-to-fine 0.5x fallback when bright warm sand/glint fills >20% of ROI (or >10 boxes);
        # directly reuses `crop_half` computed above to avoid a duplicate INTER_AREA resize.
        peaks: list[tuple[float, int, int]] = []
        coarse_thresh = BITE_CC_THRESHOLD - 0.16
        for _, tpl_h in self._bite_templates_half:
            th, tw = tpl_h.shape[:2]
            if hh_c < th or hw_c < tw:
                continue
            cc_h = cv2.matchTemplate(crop_half, tpl_h, cv2.TM_CCOEFF_NORMED)
            _, mv, _, ml = cv2.minMaxLoc(cc_h)
            if float(mv) >= coarse_thresh:
                peaks.append((float(mv), int(round(int(ml[0]) * sx)), int(round(int(ml[1]) * sy))))
        peaks.sort(key=lambda item: item[0], reverse=True)
        chosen: list[tuple[int, int]] = []
        for _, px, py in peaks:
            if all(abs(px - ox) > 24 or abs(py - oy) > 24 for ox, oy in chosen):
                chosen.append((px, py))
                if len(chosen) >= 4:
                    break
        for px, py in chosen:
            x0 = max(0, px - pad)
            y0 = max(0, py - pad)
            x1 = min(cw, px + self._max_bite_dim + pad)
            y1 = min(ch, py + self._max_bite_dim + pad)
            best = self._match_bite_in_crop(crop[y0:y1, x0:x1], rx + x0, ry + y0, best)
        return best

    def tool_tab_scores(self, frame: np.ndarray) -> tuple[float, float]:
        if self._tool_tab is None:
            return (0.0, 0.0)
        return tool_tab_match_scores(frame, self._tool_tab)

    def is_tool_visible(self, frame: np.ndarray, runtime=None, *, allow_ocr: bool = False) -> bool:
        """Return True when the bottom-right `Tab` tool indicator is visible (idle / not fishing)."""
        if self._tool_tab is not None:
            cc_score, sq_score = self.tool_tab_scores(frame)
            if cc_score >= TOOL_TAB_CC_THRESHOLD and sq_score >= TOOL_TAB_SQ_THRESHOLD:
                return True
        if allow_ocr and runtime is not None:
            hits = runtime.ocr(roi=TOOL_TAB_ROI, frame=frame)
            for hit in hits:
                if "tab" in hit.text.lower():
                    return True
        return False

    def rod_action_score(
        self,
        frame: np.ndarray,
        *,
        roi: tuple[int, int, int, int] = ROD_ACTION_ROI,
        min_brightness: int = 195,
    ) -> float:
        """Match the skin-independent bottom-right white fishing-rod action silhouette."""
        if not self._rod_action_templates:
            return 0.0
        rx, ry, rw, rh = roi
        crop = frame[ry : ry + rh, rx : rx + rw]
        if not crop.size:
            return 0.0
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        v = hsv[:, :, 2]
        s = hsv[:, :, 1]
        h, w = v.shape

        def _match(mask: np.ndarray) -> float:
            if int(np.count_nonzero(mask)) < 80:
                return 0.0
            return max(
                (
                    float(cv2.matchTemplate(mask, template, cv2.TM_CCOEFF_NORMED).max())
                    for template in self._rod_action_templates
                    if template.shape[0] <= h and template.shape[1] <= w
                ),
                default=0.0,
            )

        white_mask = ((v >= min_brightness) & (s <= 60)).astype(np.uint8) * 255
        nz = int(np.count_nonzero(white_mask))
        best = _match(white_mask) if nz >= 80 else 0.0
        if best >= ROD_ACTION_CC_THRESHOLD:
            return best

        # Bright winter snow / pale pavement (V~195..215, low S) floods `white_mask` and drowns
        # out the thin white rod silhouette. Re-segment using a tighter highlight cutoff and a
        # local-contrast morphological white top-hat stroke mask so bright ground stays excluded.
        fill_ratio = float(nz) / float(max(1, white_mask.size))
        if fill_ratio >= 0.14:
            hi_v = max(int(min_brightness) + 30, 225)
            hi_mask = ((v >= hi_v) & (s <= 55)).astype(np.uint8) * 255
            best = max(best, _match(hi_mask))
            if best < ROD_ACTION_CC_THRESHOLD:
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
                tophat = cv2.morphologyEx(v, cv2.MORPH_TOPHAT, kernel)
                th_mask = ((tophat >= 12) & (v >= min_brightness) & (s <= 65)).astype(np.uint8) * 255
                best = max(best, _match(th_mask))
        return best

    def is_fishing_rod_equipped(self, frame: np.ndarray) -> bool:
        """Return True when the bottom-right HUD shows the fishing rod as the idle active tool."""
        if self.rod_action_score(frame) >= ROD_ACTION_CC_THRESHOLD:
            return True
        # A dim idle HUD can lose every pixel at the normal brightness cutoff.
        # Require the Tab badge and a stronger silhouette match for this fallback.
        return (
            self.is_tool_visible(frame)
            and self.rod_action_score(frame, min_brightness=DIM_ROD_MIN_BRIGHTNESS) >= DIM_ROD_CC_THRESHOLD
        )

    def is_fishing_rod_active(self, frame: np.ndarray) -> bool:
        """Return True when the rod icon is in its shifted active slot (aiming or cast in water).

        Requires the `Tab` tool-wheel badge to be hidden (when template is loaded) so normal idle
        tools near the jump icon cannot trigger a false positive.
        """
        if self.tool_tab_ready and self.is_tool_visible(frame):
            return False
        if self.rod_action_score(frame, roi=ROD_ACTION_ACTIVE_ROI) >= ROD_ACTION_CC_THRESHOLD:
            return True
        return (
            self.tool_tab_ready
            and self.rod_action_score(
                frame, roi=ROD_ACTION_ACTIVE_ROI, min_brightness=DIM_ROD_MIN_BRIGHTNESS,
            ) >= DIM_ROD_CC_THRESHOLD
        )

    def detect_assist_bite(self, frame: np.ndarray, *, tab_visible: bool | None = None) -> BiteHit | None:
        """Confirm a resident reel cue, including a dim full-screen fishing HUD."""
        if tab_visible is None:
            tab_visible = self.is_tool_visible(frame)
        if tab_visible:
            return None
        if not self.rod_action_ready or self.rod_action_score(frame, roi=ROD_ACTION_ACTIVE_ROI) >= ROD_ACTION_CC_THRESHOLD:
            return self.detect_bite(frame)
        if not self._fullscreen or self.is_fishing_rod_equipped(frame):
            return None
        dim_score = self.rod_action_score(
            frame, roi=ROD_ACTION_ACTIVE_ROI, min_brightness=DIM_ROD_MIN_BRIGHTNESS,
        )
        if dim_score < ROD_ACTION_CC_THRESHOLD:
            return None
        bite = self.detect_bite(frame)
        if (bite is not None and bite.cc_score >= ASSIST_DIM_ROD_BITE_CC_THRESHOLD
                and bite.sq_score >= ASSIST_DIM_ROD_BITE_SQ_THRESHOLD):
            return bite
        return None

    def find_wheel_rod_slot(self, frame: np.ndarray) -> tuple[int, int] | None:
        """Locate the fishing rod icon inside an open Tab radial tool wheel (1280x720)."""
        if self._wheel_rod_mask is None:
            return None
        rx, ry, rw, rh = WHEEL_SEARCH_ROI
        crop = frame[ry : ry + rh, rx : rx + rw]
        th, tw = self._wheel_rod_mask.shape[:2]
        if crop.shape[0] < th or crop.shape[1] < tw:
            return None
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        bright_bg = (hsv[:, :, 2] >= 170).astype(np.uint8) * 255
        bright_dil = cv2.dilate(bright_bg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        glyph_mask = ((hsv[:, :, 2] < 135) & (bright_dil > 0)).astype(np.uint8) * 255
        if int(np.count_nonzero(glyph_mask)) < 120:
            return None
        res = cv2.matchTemplate(glyph_mask, self._wheel_rod_mask, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if float(max_val) < WHEEL_ROD_CC_THRESHOLD:
            return None
        return (rx + int(max_loc[0]) + tw // 2, ry + int(max_loc[1]) + th // 2)

    @staticmethod
    def is_wheel_slot_highlighted(frame: np.ndarray, slot_xy: tuple[int, int]) -> bool:
        """Return True when the Tab wheel slot at `slot_xy` has the bright golden selection fill."""
        h, w = frame.shape[:2]
        cx, cy = int(slot_xy[0]), int(slot_xy[1])
        x0, y0 = max(0, cx - 48), max(0, cy - 48)
        x1, y1 = min(w, cx + 48), min(h, cy + 48)
        if x1 <= x0 or y1 <= y0:
            return False
        hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        gold = (
            (hsv[:, :, 0] >= 14)
            & (hsv[:, :, 0] <= 36)
            & (hsv[:, :, 1] >= 95)
            & (hsv[:, :, 2] >= 185)
        )
        return int(np.count_nonzero(gold)) >= 900

    @staticmethod
    def detect_red_line(
        frame: np.ndarray,
        region: tuple[int, int, int, int] | None = None,
        *,
        ignore_segments: Iterable[tuple[int, int, int, int]] = (),
    ) -> tuple[int, int, int, int] | None:
        """Detect the taut thin red fishing line (anti-snap signal) and return its 1280x720 segment.

        Combines HSV vivid/AA red masks with continuous two-sided redness-ridge verification
        (rejecting smooth sunset sand gradients, wet shorelines, bridge edges, and solid red
        props that binary masks slice into thin contours) plus optional static-background
        segment exclusion learned during the guaranteed white-line hookset lift.
        """
        rx, ry, rw, rh = region if region is not None else RED_LINE_ROI
        fh, fw = frame.shape[:2]
        rx = max(0, min(fw - 1, int(rx)))
        ry = max(0, min(fh - 1, int(ry)))
        rw = max(1, min(fw - rx, int(rw)))
        rh = max(1, min(fh - ry, int(rh)))
        roi = frame[ry : ry + rh, rx : rx + rw]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        # Game danger fishing line is vivid bright red RGBA(1.0, 0.175, 0.175) across all 23 fish
        # configs; under Unity URP ACES Filmic + sunset grading, bright emissive danger red shifts
        # up to H=5..8 (V~250) while non-danger orange struggle states sit at H=13..20.
        # Tier 1 (vivid red, day/sunset/night):
        # - High hue [166, 179]: cool/water-blended red; excludes purple Bazaar tiles (H<=162)
        #   and dull dark wet shoreline sand borders (S<=95, V<=135).
        # - Pure red [0, 2]: matches linear/sRGB and gamma-blended red core.
        # - Warm red [3, 8]: high saturation & brightness catches sunset ACES-skewed danger red
        #   while the two-sided continuous redness-ridge check rejects sunset sand gradients.
        # Tier 2 (bright AA pure red): catches thin 1.5-2px anti-aliased red lines over sunlit teal
        # water, white caustics, and surf foam where saturation dips to 75..110 while brightness stays high.
        mask_high_vivid = cv2.inRange(hsv, np.array([166, 110, 140], dtype=np.uint8), np.array([179, 255, 255], dtype=np.uint8))
        mask_pure_vivid = cv2.inRange(hsv, np.array([0, 130, 150], dtype=np.uint8), np.array([2, 255, 255], dtype=np.uint8))
        mask_warm_vivid = cv2.inRange(hsv, np.array([3, 185, 180], dtype=np.uint8), np.array([8, 255, 255], dtype=np.uint8))
        mask_high_aa = cv2.inRange(hsv, np.array([170, 75, 165], dtype=np.uint8), np.array([179, 255, 255], dtype=np.uint8))
        mask_pure_aa = cv2.inRange(hsv, np.array([0, 95, 180], dtype=np.uint8), np.array([2, 255, 255], dtype=np.uint8))
        red_mask = cv2.bitwise_or(cv2.bitwise_or(mask_high_vivid, mask_pure_vivid), mask_warm_vivid)
        red_mask = cv2.bitwise_or(red_mask, cv2.bitwise_or(mask_high_aa, mask_pure_aa))

        if int(cv2.countNonZero(red_mask)) < 60:
            return None

        dilated = cv2.dilate(red_mask, np.ones((3, 3), dtype=np.uint8), iterations=1)
        # HoughLinesP measures Chebyshev projection max(|dx|,|dy|), so minLineLength=55 is required
        # to avoid dropping 45-degree diagonal close-range lines of Euclidean length 75..113px.
        lines = cv2.HoughLinesP(
            dilated,
            rho=1,
            theta=math.pi / 180.0,
            threshold=22,
            minLineLength=55,
            maxLineGap=16,
        )
        if lines is None or len(lines) == 0:
            return None

        candidates = sorted(
            (
                (math.hypot(int(item[0][2]) - int(item[0][0]), int(item[0][3]) - int(item[0][1])), tuple(int(v) for v in item[0]))
                for item in lines
            ),
            reverse=True,
        )
        ignored = tuple(ignore_segments) if ignore_segments else ()

        # Continuous redness map R - max(G, B): a glowing 1D fishing line forms a sharp two-sided
        # ridge above BOTH perpendicular flanks, whereas smooth sunset sand isocontours and step
        # edges (shorelines, bridges, lanterns) have near-zero contrast on at least one side.
        b_ch = roi[:, :, 0].astype(np.int16)
        g_ch = roi[:, :, 1].astype(np.int16)
        r_ch = roi[:, :, 2].astype(np.int16)
        redness = r_ch - np.maximum(g_ch, b_ch)
        ys: np.ndarray | None = None
        xs: np.ndarray | None = None
        checked = 0

        for best_len, (x1, y1, x2, y2) in candidates:
            if best_len < 75.0 or checked >= 4:
                break
            global_seg = (rx + x1, ry + y1, rx + x2, ry + y2)
            if ignored and any(_segments_match_static_bg(global_seg, bg) for bg in ignored):
                continue
            checked += 1

            ux = (x2 - x1) / best_len
            uy = (y2 - y1) / best_len
            nx, ny = -uy, ux

            sample_count = 40
            thicknesses: list[int] = []
            ridges: list[float] = []
            hit_samples = 0
            flank_red_hits = 0
            for i in range(sample_count):
                t = (i + 0.5) / sample_count
                cx = x1 + (x2 - x1) * t
                cy = y1 + (y2 - y1) * t
                center_x, center_y = int(round(cx)), int(round(cy))
                if not (0 <= center_x < rw and 0 <= center_y < rh):
                    continue
                found_center = False
                center_red = -999
                peak_d = 0
                for d in (0, -1, 1, -2, 2):
                    px = int(round(cx + nx * d))
                    py = int(round(cy + ny * d))
                    if 0 <= px < rw and 0 <= py < rh:
                        rv = int(redness[py, px])
                        if rv > center_red:
                            center_red = rv
                            peak_d = d
                        if red_mask[py, px] > 0:
                            found_center = True
                if not found_center:
                    continue
                hit_samples += 1
                # Center thickness & flank sampling on the actual local redness peak (not the
                # straight Hough chord) so slight close-range curvature never pushes one flank
                # into the line's own glow halo.
                pcx = cx + nx * peak_d
                pcy = cy + ny * peak_d
                width = 1
                for step in range(1, 11):
                    px = int(round(pcx + nx * step))
                    py = int(round(pcy + ny * step))
                    if 0 <= px < rw and 0 <= py < rh and red_mask[py, px] > 0:
                        width += 1
                    else:
                        break
                for step in range(1, 11):
                    px = int(round(pcx - nx * step))
                    py = int(round(pcy - ny * step))
                    if 0 <= px < rw and 0 <= py < rh and red_mask[py, px] > 0:
                        width += 1
                    else:
                        break
                thicknesses.append(width)
                # Isolated thin fishing line has non-red water/background on both perpendicular flanks;
                # measure both binary flank occupancy and continuous two-sided redness ridge contrast.
                pos_flank: list[int] = []
                neg_flank: list[int] = []
                for d in (7, 9, 12):
                    px = int(round(pcx + nx * d))
                    py = int(round(pcy + ny * d))
                    if 0 <= px < rw and 0 <= py < rh:
                        if red_mask[py, px] > 0:
                            flank_red_hits += 1
                        pos_flank.append(int(redness[py, px]))
                    px = int(round(pcx - nx * d))
                    py = int(round(pcy - ny * d))
                    if 0 <= px < rw and 0 <= py < rh:
                        if red_mask[py, px] > 0:
                            flank_red_hits += 1
                        neg_flank.append(int(redness[py, px]))
                if pos_flank and neg_flank:
                    ridges.append(min(center_red - float(np.median(pos_flank)), center_red - float(np.median(neg_flank))))

            if hit_samples < 26 or not thicknesses or not ridges:
                continue
            median_thickness = float(np.median(thicknesses))
            if median_thickness > 6.5:
                continue
            if (flank_red_hits / max(1, hit_samples * 6)) > 0.18:
                continue
            if float(np.median(ridges)) < 45.0:
                continue

            if ys is None or xs is None:
                ys, xs = np.nonzero(red_mask)
            if xs.size == 0:
                return None
            dx = xs.astype(np.float32) - float(x1)
            dy = ys.astype(np.float32) - float(y1)
            proj = dx * ux + dy * uy
            perp = np.abs(dx * nx + dy * ny)
            near = (perp <= 6.0) & (proj >= 0.0) & (proj <= best_len)
            near_proj = proj[near]
            if near_proj.size < 25:
                continue

            bins = 9
            bin_idx = np.clip((near_proj / best_len * bins).astype(np.int32), 0, bins - 1)
            counts = np.bincount(bin_idx, minlength=bins)
            min_bin_px = 4 if best_len < 130.0 else 5
            min_active_bins = 6 if best_len < 130.0 else 4
            active_bins = int(np.sum(counts >= min_bin_px))
            if active_bins < min_active_bins:
                continue
            return global_seg
        return None

    @classmethod
    def has_red_line(
        cls,
        frame: np.ndarray,
        region: tuple[int, int, int, int] | None = None,
    ) -> bool:
        """Boolean wrapper around `detect_red_line`."""
        return cls.detect_red_line(frame, region=region) is not None


def set_left_hold(adapter, held: bool, *, allow_background: bool = False) -> bool:
    """Idempotently hold or release Left Mouse without cursor warping.

    Uses foreground `SendInput` when the game window is focused, and seamlessly
    routes to `PostMessageW` (`bg_left_down` / `bg_left_up`) when unfocused and
    `allow_background=True`.
    """
    if not held:
        if 0 in adapter.buttons:
            adapter.release_mouse(0)
        if hasattr(adapter, "bg_left_up"):
            adapter.bg_left_up()
        return True

    if adapter.foreground():
        if hasattr(adapter, "bg_left_up"):
            adapter.bg_left_up()
        if 0 not in adapter.buttons:
            adapter.mouse_down(0)
        return True

    if allow_background and adapter.capturable() and hasattr(adapter, "bg_left_down"):
        if 0 in adapter.buttons:
            adapter.release_mouse(0)
        return bool(adapter.bg_left_down())

    if 0 in adapter.buttons:
        adapter.release_mouse(0)
    if hasattr(adapter, "bg_left_up"):
        adapter.bg_left_up()
    return False


def is_idle_hud(vision: FishingVision, frame: np.ndarray | None) -> bool:
    """Return True when the bottom-right HUD shows the player is back in idle (not cast/reeling)."""
    if frame is None:
        return False
    if getattr(vision, "tool_tab_ready", False):
        is_vis = getattr(vision, "is_tool_visible", None)
        if callable(is_vis) and is_vis(frame):
            return True
    if getattr(vision, "rod_action_ready", False):
        is_eq = getattr(vision, "is_fishing_rod_equipped", None)
        if callable(is_eq) and is_eq(frame):
            return True
    return False


_is_idle_hud = is_idle_hud


def make_idle_hud_ready_fn(vision: FishingVision | None):
    """Return a frame predicate checking idle gameplay HUD (`Tab`/rod icon) when templates are ready."""
    if vision is None:
        return None
    if not (getattr(vision, "tool_tab_ready", False) or getattr(vision, "rod_action_ready", False)):
        return None
    return lambda frame: is_idle_hud(vision, frame)


def make_pre_eat_ready_fn(
    vision: FishingVision | None,
    *,
    dialogue_detector=None,
    check_map: bool = True,
    check_call_popup: bool = True,
):
    """构造按 `Z` 进食前的零 OCR 空闲检查器（`<0.3ms`），确认未在使用工具且无界面/弹窗遮挡。

    当 `vision` 为 `None` 且未提供 `dialogue_detector`（或既无模板也关闭了所有检查项）时安全退化为 `None`。
    """
    has_hud_tpl = bool(
        vision is not None
        and (getattr(vision, "tool_tab_ready", False) or getattr(vision, "rod_action_ready", False))
    )
    detect_dialogue = getattr(dialogue_detector, "detect", None) if dialogue_detector is not None else None
    has_dialogue = callable(detect_dialogue)
    if vision is None and not has_dialogue:
        return None
    if not (has_hud_tpl or has_dialogue or check_map or check_call_popup):
        return None

    def _ready(frame: np.ndarray | None) -> bool:
        if frame is None:
            return False
        if has_hud_tpl and vision is not None:
            if not is_idle_hud(vision, frame):
                return False
            if is_cast_line_active(vision, frame):
                return False
            # 即使 Tab 徽章尚未完全淡出，若钓竿图标已切入激活槽位（瞄准/抛竿瞬间），同样禁止按 Z。
            if getattr(vision, "rod_action_ready", False):
                is_act = getattr(vision, "is_fishing_rod_active", None)
                if callable(is_act) and is_act(frame):
                    return False
        if check_map and is_map_overlay_frame(frame):
            return False
        if check_call_popup and (
            detect_incoming_call_popup(frame) is not None
            or has_fishing_social_popup(frame)
        ):
            return False
        if has_dialogue and detect_dialogue(frame) is not None:
            return False
        return True

    return _ready


def is_cast_line_active(vision: FishingVision, frame: np.ndarray | None) -> bool:
    """Return True only when the HUD confirms a fishing line is actively cast/aiming (not idle/eating)."""
    if frame is None or is_idle_hud(vision, frame):
        return False
    if getattr(vision, "rod_action_ready", False):
        is_act = getattr(vision, "is_fishing_rod_active", None)
        if callable(is_act):
            return bool(is_act(frame))
    return bool(getattr(vision, "tool_tab_ready", False))


def retract_if_line_still_active(
    runtime,
    adapter,
    vision: FishingVision | None,
    ref_frame: np.ndarray | None,
    *,
    settle_s: float = 0.18,
    retract_fn=None,
) -> np.ndarray | None:
    """松键后二次核验鱼线是否真正在水中；仅确认仍激活时才收竿，返回最新帧。

    为什么绝不只凭旧 `ref_frame` 或仅 `Tab` 隐藏直接调用 `retract_cast_and_wait`：
    瞄准阶段提示「没有力气」的截图采自松开左键之前，零体力空挥拒抛也会短暂隐藏 `Tab`；
    而 `retract_cast_and_wait` 首轮直接点左键，若误触发会对已回到空闲的角色二次空抛。
    """
    if adapter is None or vision is None or ref_frame is None:
        return ref_frame
    if not getattr(vision, "rod_action_ready", False):
        return ref_frame
    is_act = getattr(vision, "is_fishing_rod_active", None)
    if not callable(is_act):
        return ref_frame
    if is_idle_hud(vision, ref_frame) or not is_act(ref_frame):
        return ref_frame

    if float(settle_s) > 0.0:
        runtime.sleep(float(settle_s))
    if getattr(runtime, "stopped", False):
        return ref_frame
    live_frame = runtime.capture()
    if live_frame is None:
        return None
    if not is_idle_hud(vision, live_frame) and is_act(live_frame):
        call_retract = retract_cast_and_wait if retract_fn is None else retract_fn
        call_retract(runtime, adapter, vision)
        if getattr(runtime, "stopped", False):
            return live_frame
        return runtime.capture()
    return live_frame


def retract_cast_and_wait(
    runtime,
    adapter,
    vision: FishingVision,
    *,
    timeout_s: float = 2.4,
    retries: int = 2,
) -> bool:
    """Click LMB to retract an idle fishing line and wait until the idle HUD returns.

    Guards against accidentally casting an already-idle rod by verifying the idle HUD
    is still hidden before every retry click, and lets the Tab badge finish fading in
    when the idle rod silhouette appears slightly earlier.
    """
    from task_control import task_time

    tool_tab_ready = bool(getattr(vision, "tool_tab_ready", False))
    hud_checkable = bool(tool_tab_ready or getattr(vision, "rod_action_ready", False))
    attempts = max(1, int(retries))
    for attempt in range(attempts):
        if runtime.stopped:
            return False
        if attempt > 0 and hud_checkable:
            pre = runtime.capture()
            if is_idle_hud(vision, pre):
                return True
        adapter.click_mouse(0, seconds=0.08)
        if not hud_checkable:
            runtime.sleep(1.8)
            return True
        deadline = task_time.monotonic() + timeout_s
        while task_time.monotonic() < deadline and not runtime.stopped:
            runtime.sleep(0.15)
            frame = runtime.capture()
            if is_idle_hud(vision, frame):
                # The idle rod icon can reappear ~0.2-0.3s before the Tab badge finishes fading in.
                # Give Tab a brief settle window so subsequent patrol checks never see a half-faded HUD.
                if tool_tab_ready and callable(getattr(vision, "is_tool_visible", None)) and not vision.is_tool_visible(frame):
                    settle_until = min(deadline, task_time.monotonic() + 0.45)
                    while task_time.monotonic() < settle_until and not runtime.stopped:
                        runtime.sleep(0.10)
                        settle_frame = runtime.capture()
                        if settle_frame is not None and vision.is_tool_visible(settle_frame):
                            break
                return True
    return False


def is_hdr_tonemap_active(controller) -> bool:
    """Return True when the client CustomController is actively applying FP16 -> SDR HDR tonemapping."""
    if controller is None:
        return False
    try:
        info = controller.info
    except Exception:
        return False
    return isinstance(info, dict) and info.get("hdr_tonemap") is True


def _detect_windows_hdr_active(controller=None) -> bool:
    """Best-effort check for active Windows HDR display (exempt when client GPU tonemap is active)."""
    # 1. Rust 侧已将 WGC FP16 帧色调映射为 SDR 时豁免防断线心跳，恢复正常 SDR 级红线检测。
    if is_hdr_tonemap_active(controller):
        return False
    # 2. 代理上报了目标窗口所在单屏的精确 HDR 状态（已排除副屏 HDR 与 Win11 ACM）时直接采信。
    if controller is not None:
        try:
            info = controller.info
        except Exception:
            info = None
        if isinstance(info, dict):
            mon_hdr = info.get("hdr_monitor_active")
            if isinstance(mon_hdr, bool):
                return mon_hdr
    # 3. 原生控制器或缺少单屏字段时，回退旧版全局 DisplayConfig 查询。
    try:
        from coastal_samples import _is_windows_hdr_enabled

        return bool(_is_windows_hdr_enabled())
    except Exception:
        return False


def run_reel_loop(
    adapter,
    vision: FishingVision,
    *,
    capture_frame,
    sleep_fn,
    is_stopped,
    now_fn,
    detect_dialogue=None,
    detect_reticle=None,
    reel_timeout: float = 45.0,
    allow_background: bool = True,
    initial_lift_s: float = INITIAL_LIFT_HOLD_S,
    red_tap_interval: float = RED_TAP_INTERVAL_S,
    red_tap_pulse: float = RED_TAP_PULSE_S,
    red_hold_s: float | None = None,
    red_release_s: float | None = None,
    red_line_bounds: tuple[int, int, int, int] = RED_LINE_ROI,
    hdr_guard: bool | None = None,
    heartbeat_hold_s: float = HDR_HEARTBEAT_HOLD_S,
    heartbeat_release_s: float = HDR_HEARTBEAT_RELEASE_S,
    dismiss_blocking_popup=None,
    check_network_disconnect=None,
) -> ReelResult:
    """Shared reeling state machine for all fishing modes and resident assist.

    Grounded in 《星布谷地》's exact drag/snap rules across all 7 sea-fish struggle profiles:
    - Safe (white/yellow/orange) phases: 100% continuous left-mouse hold (theoretical max speed).
    - Red danger phase: continuous input snaps at 0.80s, ANY single non-input render frame resets
      the snap timer to 0.0s and unlocks state exit once duration elapses, while pulling during
      red always slows fish escape (or even reels easy fish in). Therefore:
        1. On red entry (if held >= 80ms): immediately release for a crisp `red_release_s` (45ms,
           spanning >=1 frame at 30 FPS and >=2 frames at 60 FPS) to flush the snap timer.
        2. While red persists: hold up to `red_hold_s` (160ms, ~78% duty cycle) while continuing
           to capture frames every ~50ms for instant catch/dialogue detection, then flush 45ms.
        3. On red clear: resume continuous hold immediately with zero dead-release wait.
    - HDR red-blind failsafe: enabled automatically ONLY when Windows HDR is active (or
      `hdr_guard=True`), inserting a brief 45ms micro-release every 480ms (~91% duty cycle)
      when HDR washes out HSV red detection. Normal SDR sessions keep 100% pure continuous
      hold whenever no red line is present, so non-struggle fish never suffer unnecessary
      releases or post-catch recasts.
    - Anti-recast guards: never re-press LMB after a micro-release if the idle HUD (`Tab` or idle
      rod icon) or catch dialogue has returned, and immediately abort if a cast-aiming reticle
      appears during a non-red hold.
    """
    eff_red_hold = max(0.04, float(red_hold_s if red_hold_s is not None else red_tap_pulse))
    eff_red_release = max(
        0.035,
        float(
            red_release_s
            if red_release_s is not None
            else max(0.035, float(red_tap_interval) - eff_red_hold)
        ),
    )
    use_hdr_heartbeat = (
        _detect_windows_hdr_active(getattr(adapter, "controller", None))
        if hdr_guard is None
        else bool(hdr_guard)
    )
    eff_hb_hold = max(0.15, float(heartbeat_hold_s))
    eff_hb_release = max(0.035, float(heartbeat_release_s))
    hud_checkable = bool(getattr(vision, "tool_tab_ready", False) or getattr(vision, "rod_action_ready", False))

    reel_start = now_fn()
    reel_deadline = reel_start + reel_timeout
    line_lock = RoundLineLock(bounds=red_line_bounds)
    bg_ignore_segments: list[tuple[int, int, int, int]] = []
    last_bg_sample_at = -1e9
    tab_visible_streak = 0
    red_active = False
    red_clear_streak = 0
    red_events = 0
    last_red_seen_at = -1e9
    last_popup_check_at = -1e9
    last_net_check_at = -1e9
    hidden_hud_popup_streak = 0
    used_background = False
    hold_started_at: float | None = None
    outcome = "timeout"
    dialogue_frame: np.ndarray | None = None
    # Track candidate frames showing the left-side fish-gain toast during the landing animation
    # (~1.7–2.1s *before* idle `Tab` returns, lasting ~0.85–0.95s).
    toast_scored: deque[tuple[float, float, np.ndarray]] = deque()
    recent_frames: deque[tuple[float, np.ndarray]] = deque()
    last_toast_scan_at = -1e9
    last_recent_save_at = -1e9

    def _observe_toast(img: np.ndarray | None, ts: float) -> None:
        nonlocal last_toast_scan_at, last_recent_save_at
        if img is None or (ts - reel_start) < 0.35:
            return
        if (ts - last_toast_scan_at) >= 0.14:
            last_toast_scan_at = ts
            cutoff = ts - 4.5
            while toast_scored and toast_scored[0][0] < cutoff:
                toast_scored.popleft()
            sc = score_catch_toast_frame(img)
            if sc > 0.0:
                toast_scored.append((ts, sc, img))
        if (ts - last_recent_save_at) >= 0.35:
            last_recent_save_at = ts
            cutoff_recent = ts - 3.8
            while recent_frames and recent_frames[0][0] < cutoff_recent:
                recent_frames.popleft()
            recent_frames.append((ts, img))

    def _select_toast_frames(end_ts: float) -> tuple[np.ndarray, ...]:
        if toast_scored:
            ranked = sorted(toast_scored, key=lambda item: item[1], reverse=True)
            chosen: list[tuple[float, np.ndarray]] = [(ranked[0][0], ranked[0][2])]
            for ts_c, _, fr_c in ranked[1:]:
                if abs(ts_c - chosen[0][0]) >= 0.30:
                    chosen.append((ts_c, fr_c))
                    break
            return tuple(fr for _, fr in chosen)
        if recent_frames:
            # Fallback if toast was shifted out of primary row: pick frames near -2.0s and -1.3s.
            chosen_fb: list[np.ndarray] = []
            used_ts: list[float] = []
            for target_dt in (2.0, 1.3):
                target_ts = end_ts - target_dt
                best_ts, best_fr = min(recent_frames, key=lambda item: abs(item[0] - target_ts))
                if all(abs(best_ts - prev_t) >= 0.25 for prev_t in used_ts):
                    used_ts.append(best_ts)
                    chosen_fb.append(best_fr)
            return tuple(chosen_fb)
        return ()

    def _detect_red(img: np.ndarray, *, region: tuple[int, int, int, int]) -> tuple[int, int, int, int] | None:
        if bg_ignore_segments:
            try:
                seg = vision.detect_red_line(img, region=region, ignore_segments=tuple(bg_ignore_segments))
            except TypeError:
                seg = vision.detect_red_line(img, region=region)
                if seg is not None and any(_segments_match_static_bg(seg, bg) for bg in bg_ignore_segments):
                    return None
            return seg
        return vision.detect_red_line(img, region=region)

    def _can_drive() -> bool:
        if not adapter.window_alive():
            return False
        if adapter.foreground():
            return True
        return bool(allow_background and adapter.capturable())

    def _hold(want: bool) -> bool:
        nonlocal used_background, hold_started_at
        if want and not adapter.foreground():
            used_background = True
        ok = set_left_hold(adapter, want, allow_background=allow_background)
        if not want:
            hold_started_at = None
        elif ok and hold_started_at is None:
            hold_started_at = now_fn()
        return ok

    def _flush_and_rehold(release_s: float) -> bool:
        """Drop LMB for a crisp `release_s`, verify not back in idle/dialogue, then re-hold."""
        nonlocal outcome, dialogue_frame
        _hold(False)
        if sleep_fn(release_s) is False:
            outcome = "stopped"
            return False
        if is_stopped():
            outcome = "stopped"
            return False
        chk = capture_frame()
        if chk is not None:
            if check_network_disconnect is not None and isinstance(chk, np.ndarray):
                from network_recovery import detect_center_prompt_modal

                if detect_center_prompt_modal(chk):
                    net_state = check_network_disconnect(chk)
                    net_status = getattr(net_state, "status", net_state)
                    if net_status == "recovered":
                        outcome = "network_recovered"
                        return False
                    if net_status in ("failed", "disabled", "too_many_disconnects", "reconnect_timeout", "manual_login_required"):
                        outcome = "network_failed"
                        return False
                    if net_status == "stopped":
                        outcome = "stopped"
                        return False
            _observe_toast(chk, now_fn())
            if detect_dialogue is not None and detect_dialogue(chk) is not None:
                outcome = "new_catch"
                dialogue_frame = chk
                return False
            if hud_checkable and (now_fn() - reel_start) >= 0.80 and _is_idle_hud(vision, chk):
                outcome = "caught"
                return False
        if not _can_drive() or not _hold(True):
            outcome = "focus_lost"
            return False
        return True

    try:
        if not _can_drive() or not _hold(True):
            return ReelResult(outcome="focus_lost", red_events=0, used_background=used_background)

        while now_fn() < reel_deadline:
            if is_stopped():
                outcome = "stopped"
                break
            if not _can_drive():
                outcome = "focus_lost"
                break

            frame = capture_frame()
            if frame is None:
                if sleep_fn(0.05) is False:
                    outcome = "stopped"
                    break
                continue

            now = now_fn()
            elapsed = now - reel_start
            _observe_toast(frame, now)

            # Priority 1: New-catch cream dialogue bubble popped up -> release immediately.
            if detect_dialogue is not None and detect_dialogue(frame) is not None:
                _hold(False)
                outcome = "new_catch"
                dialogue_frame = frame
                break

            # Priority 1.5: Network disconnect modal guard (must run before idle-HUD check because
            # the blurred Tab icon behind the modal can still satisfy `_is_idle_hud`).
            center_modal_hint = False
            if check_network_disconnect is not None and (now - last_net_check_at) >= 1.0:
                last_net_check_at = now
                from network_recovery import detect_center_prompt_modal

                center_modal_hint = bool(
                    isinstance(frame, np.ndarray) and detect_center_prompt_modal(frame)
                )
                if center_modal_hint or not isinstance(frame, np.ndarray):
                    _hold(False)
                    net_state = check_network_disconnect(frame)
                    net_status = getattr(net_state, "status", net_state)
                    if net_status == "recovered":
                        outcome = "network_recovered"
                        break
                    if net_status in ("failed", "disabled", "too_many_disconnects", "reconnect_timeout", "manual_login_required"):
                        outcome = "network_failed"
                        break
                    if net_status == "stopped":
                        outcome = "stopped"
                        break

            # Priority 2: Bottom-right idle HUD (Tab or idle rod icon) returned -> catch/retract completed.
            if hud_checkable and elapsed >= 0.80 and not center_modal_hint:
                if _is_idle_hud(vision, frame):
                    # Guard against a freshly opened network disconnect modal whose blurred
                    # background Tab icon still satisfies `_is_idle_hud` between 1.0s throttles.
                    if check_network_disconnect is not None and isinstance(frame, np.ndarray):
                        from network_recovery import detect_center_prompt_modal

                        if detect_center_prompt_modal(frame):
                            _hold(False)
                            last_net_check_at = now
                            net_state = check_network_disconnect(frame)
                            net_status = getattr(net_state, "status", net_state)
                            if net_status == "recovered":
                                outcome = "network_recovered"
                                break
                            if net_status in ("failed", "disabled", "too_many_disconnects", "reconnect_timeout", "manual_login_required"):
                                outcome = "network_failed"
                                break
                            if net_status == "stopped":
                                outcome = "stopped"
                                break
                            tab_visible_streak = 0
                            continue
                    tab_visible_streak += 1
                    if tab_visible_streak >= 2:
                        _hold(False)
                        outcome = "caught"
                        break
                else:
                    tab_visible_streak = 0

            # Priority 2.5: Blocking modal (social overlay or 06:00 monthly card) occluding the water & HUD.
            if (
                dismiss_blocking_popup is not None
                and elapsed >= 0.60
                and (now - last_popup_check_at) >= 1.0
            ):
                last_popup_check_at = now
                friend_modal = has_fishing_social_popup(frame)
                rod_occluded = False
                if (
                    not friend_modal
                    and elapsed >= 4.0
                    and not red_active
                    and not toast_scored
                    and getattr(vision, "rod_action_ready", False)
                    and not _is_idle_hud(vision, frame)
                    and not is_cast_line_active(vision, frame)
                ):
                    hidden_hud_popup_streak += 1
                    rod_occluded = hidden_hud_popup_streak >= 2
                else:
                    hidden_hud_popup_streak = 0
                if friend_modal or rod_occluded:
                    _hold(False)
                    if dismiss_blocking_popup(frame):
                        tab_visible_streak = 0
                        hidden_hud_popup_streak = 0
                        red_active = False
                        red_clear_streak = 0
                        line_lock.reset()
                        continue

            # Priority 3: Initial hookset lift protection (unconditional hold, ignore early splash).
            # Across all 23 fish configs, minimum time to first danger state is 1.30s; any red-line
            # candidate appearing during 0.35..0.95s is guaranteed static background clutter (red
            # outfits, NPCs, bridge railings, sunset edges) and is suppressed for the rest of the round.
            if elapsed < initial_lift_s:
                if (
                    0.35 <= elapsed <= min(0.95, initial_lift_s - 0.10)
                    and len(bg_ignore_segments) < 6
                    and (now - last_bg_sample_at) >= 0.20
                ):
                    last_bg_sample_at = now
                    bg_seg = _detect_red(frame, region=red_line_bounds)
                    if bg_seg is not None and not any(_segments_match_static_bg(bg_seg, old) for old in bg_ignore_segments):
                        bg_ignore_segments.append(bg_seg)
                if not _hold(True):
                    outcome = "focus_lost"
                    break
                if sleep_fn(0.05) is False:
                    outcome = "stopped"
                    break
                continue

            # If idle HUD was just spotted on this frame, never release & re-press LMB (which would
            # start a brand-new aim/cast from idle); hold steady one more frame to confirm exit.
            if tab_visible_streak > 0:
                if sleep_fn(0.05) is False:
                    outcome = "stopped"
                    break
                continue

            # Priority 4: High-duty-cycle red-line anti-snap (160ms hold / 45ms crisp flush).
            # Search locked region first for speed, but always fall back to full `red_line_bounds`
            # when missed so a fish pulled closer or darting sideways in round 2/3 never goes blind.
            if line_lock.region is not None:
                red_seg = _detect_red(frame, region=line_lock.region)
                if red_seg is None:
                    red_seg = _detect_red(frame, region=red_line_bounds)
                    if red_seg is not None:
                        line_lock.reset()
            else:
                red_seg = _detect_red(frame, region=red_line_bounds)
            if red_seg is not None:
                line_lock.observe(red_seg)
                red_clear_streak = 0
                held_s = (now - hold_started_at) if hold_started_at is not None else 0.0
                if not red_active:
                    red_active = True
                    if (now - last_red_seen_at) >= _RED_EVENT_DEBOUNCE_S:
                        red_events += 1
                    last_red_seen_at = now
                    if held_s >= _RED_ENTRY_MIN_HOLD_S:
                        if not _flush_and_rehold(eff_red_release):
                            break
                        if sleep_fn(min(0.05, eff_red_hold)) is False:
                            outcome = "stopped"
                            break
                        continue
                else:
                    last_red_seen_at = now

                if held_s >= eff_red_hold:
                    if not _flush_and_rehold(eff_red_release):
                        break
                    if sleep_fn(min(0.05, eff_red_hold)) is False:
                        outcome = "stopped"
                        break
                else:
                    if not _hold(True):
                        outcome = "focus_lost"
                        break
                    wait_s = min(0.05, max(0.015, eff_red_hold - held_s))
                    if sleep_fn(wait_s) is False:
                        outcome = "stopped"
                        break
            else:
                if red_active:
                    red_clear_streak += 1
                    if red_clear_streak >= RED_CLEAR_CONFIRM_FRAMES:
                        red_active = False
                        red_clear_streak = 0
                        line_lock.reset()

                if use_hdr_heartbeat:
                    held_s = (now - hold_started_at) if hold_started_at is not None else 0.0
                    if held_s >= eff_hb_hold:
                        # A cast-aiming reticle never exists while reeling a hooked fish; if one
                        # is visible while LMB is held, we accidentally started aiming from idle
                        # -> release and exit immediately instead of looping cast/retract.
                        if detect_reticle is not None and detect_reticle(frame) is not None:
                            _hold(False)
                            outcome = "caught"
                            break
                        if not _flush_and_rehold(eff_hb_release):
                            break
                        if sleep_fn(0.05) is False:
                            outcome = "stopped"
                            break
                        continue
                    if not _hold(True):
                        outcome = "focus_lost"
                        break
                    wait_s = min(0.055, max(0.015, eff_hb_hold - held_s))
                    if sleep_fn(wait_s) is False:
                        outcome = "stopped"
                        break
                else:
                    if not _hold(True):
                        outcome = "focus_lost"
                        break
                    if sleep_fn(0.055) is False:
                        outcome = "stopped"
                        break
    finally:
        set_left_hold(adapter, False, allow_background=allow_background)

    return ReelResult(
        outcome=outcome,
        red_events=red_events,
        used_background=used_background,
        dialogue_frame=dialogue_frame,
        catch_toast_frames=_select_toast_frames(now_fn()) if outcome in ("caught", "new_catch") else (),
        toast_detected=bool(toast_scored),
    )


def is_line_snap_after_reel(runtime, *, toast_detected: bool) -> bool:
    """Check center toast for line-snap/escape prompts when no real fish toast was seen."""
    if toast_detected or not callable(getattr(runtime, "find_text", None)):
        return False
    snap_frame = runtime.capture()
    return runtime.find_text(LINE_SNAP_KEYWORDS, roi=CENTER_TOAST_ROI, frame=snap_frame, ignore_case=True) is not None


def _resolve_tool_ring_vk(runtime) -> int:
    """Resolve the configured tool-wheel virtual key code, defaulting to Tab."""
    game_keys = getattr(runtime, "game_keys", None)
    if game_keys is not None:
        try:
            binding = game_keys.get("tool_ring")
            if getattr(binding, "kind", None) == "key":
                code = int(binding.code)
                if 0 < code < 256:
                    return code
        except (AttributeError, KeyError, TypeError, ValueError):
            pass
    return VK_TAB


# Top-right incoming friend call cream capsule ROI (1280x720 normalized).
INCOMING_CALL_CAPSULE_ROI: tuple[int, int, int, int] = (884, 120, 353, 82)


def detect_incoming_call_popup(bgr: np.ndarray | None) -> tuple[int, int] | None:
    """Detect the top-right incoming friend-call popup and return its 1280x720 red hang-up center."""
    if bgr is None or getattr(bgr, "ndim", 0) != 3 or bgr.size == 0 or bgr.shape[2] < 3:
        return None
    fh, fw = bgr.shape[:2]
    if fh < 120 or fw < 160:
        return None
    rx, ry, rw, rh = INCOMING_CALL_CAPSULE_ROI
    if fh == 720 and fw == 1280:
        cap_bgr = bgr[ry : ry + rh, rx : rx + rw]
    else:
        sx = fw / 1280.0
        sy = fh / 720.0
        x0 = max(0, min(fw - 1, int(round(rx * sx))))
        y0 = max(0, min(fh - 1, int(round(ry * sy))))
        x1 = max(x0 + 1, min(fw, int(round((rx + rw) * sx))))
        y1 = max(y0 + 1, min(fh, int(round((ry + rh) * sy))))
        cap_bgr = cv2.resize(bgr[y0:y1, x0:x1], (rw, rh), interpolation=cv2.INTER_AREA)

    hsv = cv2.cvtColor(cap_bgr, cv2.COLOR_BGR2HSV)
    cream_ratio = float(np.mean((hsv[:, :, 1] <= 48) & (hsv[:, :, 2] >= 205)))
    if cream_ratio < 0.35:
        return None

    # Red hang-up button window (1120, 134, 52, 52) -> capsule-relative (236:288, 14:66)
    rr = hsv[14:66, 236:288]
    red_mask = ((rr[:, :, 0] <= 12) | (rr[:, :, 0] >= 172)) & (rr[:, :, 1] >= 115) & (rr[:, :, 2] >= 175)
    red_px = int(np.count_nonzero(red_mask))
    if not (400 <= red_px <= 1600):
        return None

    # Green answer button window (1178, 134, 52, 52) -> capsule-relative (294:346, 14:66)
    gg = hsv[14:66, 294:346]
    green_mask = (gg[:, :, 0] >= 28) & (gg[:, :, 0] <= 58) & (gg[:, :, 1] >= 115) & (gg[:, :, 2] >= 130)
    green_px = int(np.count_nonzero(green_mask))
    if not (380 <= green_px <= 1600):
        return None

    rys, rxs = np.nonzero(red_mask)
    gys, gxs = np.nonzero(green_mask)
    rcx = 1120.0 + float(rxs.mean())
    rcy = 134.0 + float(rys.mean())
    gcx = 1178.0 + float(gxs.mean())
    gcy = 134.0 + float(gys.mean())
    if not (42.0 <= (gcx - rcx) <= 72.0 and abs(gcy - rcy) <= 10.0):
        return None
    return (int(round(rcx)), int(round(rcy)))


def locate_friend_summary_close_button(bgr: np.ndarray | None) -> tuple[int, int] | None:
    """Locate the top-right dark-disc white `X` close button of the friend summary modal in 1280x720."""
    if bgr is None or getattr(bgr, "ndim", 0) != 3 or bgr.size == 0 or bgr.shape[2] < 3:
        return None
    fh, fw = bgr.shape[:2]
    if fh < 120 or fw < 160:
        return None
    rx, ry, rw, rh = FRIEND_SUMMARY_CLOSE_ROI
    if fh == 720 and fw == 1280:
        sub = bgr[ry : ry + rh, rx : rx + rw]
    else:
        sx = fw / 1280.0
        sy = fh / 720.0
        x0 = max(0, min(fw - 1, int(round(rx * sx))))
        y0 = max(0, min(fh - 1, int(round(ry * sy))))
        x1 = max(x0 + 1, min(fw, int(round((rx + rw) * sx))))
        y1 = max(y0 + 1, min(fh, int(round((ry + rh) * sy))))
        interp = cv2.INTER_AREA if (x1 - x0 >= rw and y1 - y0 >= rh) else cv2.INTER_LINEAR
        sub = cv2.resize(bgr[y0:y1, x0:x1], (rw, rh), interpolation=interp)

    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    white_mask = ((hsv[:, :, 1] <= 85) & (hsv[:, :, 2] >= 155)).astype(np.uint8)
    num_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(white_mask)
    if num_lbl <= 1:
        return None
    gy, gx = np.indices((rh, rw))
    best: tuple[float, int, int] | None = None
    for idx in range(1, num_lbl):
        _, _, w, h, area = (int(v) for v in stats[idx])
        if not (10 <= w <= 38 and 10 <= h <= 38 and 60 <= area <= 850):
            continue
        aspect = w / float(max(1, h))
        if not (0.58 <= aspect <= 1.72):
            continue
        cx, cy = float(centroids[idx][0]), float(centroids[idx][1])
        span = max(w, h)
        r_in = max(7.5, span * 0.52)
        r_out = max(r_in + 3.5, span * 0.78)
        if cx - r_out < -2 or cx + r_out > rw + 2 or cy - r_out < -2 or cy + r_out > rh + 2:
            continue
        dist = np.hypot(gx - cx, gy - cy)
        ring = (dist >= r_in) & (dist <= r_out)
        if int(np.count_nonzero(ring)) < 40:
            continue
        ring_v = hsv[:, :, 2][ring]
        ring_med = float(np.median(ring_v))
        ring_p75 = float(np.percentile(ring_v, 75))
        glyph_med = float(np.median(hsv[:, :, 2][labels == idx]))
        if ring_med > 120.0 or ring_p75 > 138.0 or (glyph_med - ring_med) < 75.0:
            continue
        score = glyph_med - ring_med
        if best is None or score > best[0]:
            best = (score, int(round(rx + cx)), int(round(ry + cy)))
    return (best[1], best[2]) if best is not None else None


def detect_friend_summary_popup(bgr: np.ndarray | None) -> tuple[int, int] | None:
    """Fast (<0.15ms, zero-OCR) visual detector for the 「好友互动总结」 modal; returns 1280x720 close-button XY."""
    if bgr is None or getattr(bgr, "ndim", 0) != 3 or bgr.size == 0 or bgr.shape[2] < 3:
        return None
    fh, fw = bgr.shape[:2]
    if fh < 120 or fw < 160:
        return None

    def _crop_norm(rx: int, ry: int, rw: int, rh: int, *, step: int = 4) -> np.ndarray:
        if fh == 720 and fw == 1280:
            return bgr[ry : ry + rh : step, rx : rx + rw : step]
        sx = fw / 1280.0
        sy = fh / 720.0
        x0 = max(0, min(fw - 1, int(round(rx * sx))))
        y0 = max(0, min(fh - 1, int(round(ry * sy))))
        x1 = max(x0 + 1, min(fw, int(round((rx + rw) * sx))))
        y1 = max(y0 + 1, min(fh, int(round((ry + rh) * sy))))
        st_x = max(1, int(round(step * sx)))
        st_y = max(1, int(round(step * sy)))
        return bgr[y0:y1:st_y, x0:x1:st_x]

    # 1. Right warm-cream summary card interior (safe across 16:9 and 16:10 vertical scaling).
    card = _crop_norm(500, 245, 515, 250, step=4)
    if card.size == 0:
        return None
    card_hsv = cv2.cvtColor(card, cv2.COLOR_BGR2HSV)
    if float(np.mean((card_hsv[:, :, 1] <= 75) & (card_hsv[:, :, 2] >= 150))) < 0.62:
        return None

    # 2. Dark navy-blue book header band above the cream card.
    hdr = _crop_norm(460, 125, 490, 65, step=3)
    if hdr.size == 0:
        return None
    hb = hdr[:, :, 0].astype(np.int16)
    hr = hdr[:, :, 2].astype(np.int16)
    hdr_hsv = cv2.cvtColor(hdr, cv2.COLOR_BGR2HSV)
    navy_hdr = (
        (hb - hr >= 12)
        & (hdr_hsv[:, :, 1] >= 60)
        & (hdr_hsv[:, :, 2] >= 20)
        & (hdr_hsv[:, :, 2] <= 170)
    )
    if float(np.mean(navy_hdr)) < 0.55:
        return None

    # 3. Right dark navy-blue book border bounding the cream card (rejects open right-side beach sand).
    rb = _crop_norm(1056, 245, 38, 250, step=3)
    if rb.size == 0:
        return None
    rbb = rb[:, :, 0].astype(np.int16)
    rbr = rb[:, :, 2].astype(np.int16)
    rb_v = np.maximum(np.maximum(rb[:, :, 0], rb[:, :, 1]), rb[:, :, 2])
    if float(np.mean((rbb - rbr >= 10) & (rb_v >= 18) & (rb_v <= 190))) < 0.55:
        return None

    return locate_friend_summary_close_button(bgr)


def is_map_overlay_frame(bgr: np.ndarray) -> bool:
    """Detect whether `bgr` is the full-screen `M` world map overlay via its dark grey bottom bar."""
    if bgr is None or getattr(bgr, "ndim", 0) != 3 or bgr.size == 0:
        return False
    fh, fw = bgr.shape[:2]
    y0, y1 = int(fh * 0.91), max(int(fh * 0.91) + 1, int(fh * 0.98))
    x0, x1 = int(fw * 0.08), max(int(fw * 0.08) + 1, int(fw * 0.85))
    bar = bgr[y0:y1, x0:x1]
    if bar.size == 0:
        return False
    hsv_b = cv2.cvtColor(bar, cv2.COLOR_BGR2HSV)
    dark_flat = (hsv_b[:, :, 1] <= 55) & (hsv_b[:, :, 2] >= 25) & (hsv_b[:, :, 2] <= 88)
    if float(np.mean(dark_flat)) < 0.68:
        return False
    bb = bar[:, :, 0].astype(np.int16)
    bg = bar[:, :, 1].astype(np.int16)
    br = bar[:, :, 2].astype(np.int16)
    near_ui = (
        (np.abs(bb - 59) <= 8)
        & (np.abs(bg - 64) <= 8)
        & (np.abs(br - 65) <= 8)
        & (br >= bb)
    )
    if float(np.mean(near_ui)) < 0.72:
        return False
    if float(np.std(hsv_b[:, :, 2][near_ui])) > 3.5:
        return False
    gray_b = cv2.cvtColor(bar, cv2.COLOR_BGR2GRAY)
    lap_b = np.abs(cv2.Laplacian(gray_b, cv2.CV_32F, ksize=1))
    return float(np.mean(lap_b[near_ui] <= 2.5)) >= 0.85


def _is_map_blocking(runtime, frame) -> bool:
    """Return True when `frame` is the full-screen `M` world map overlay."""
    if (
        not isinstance(frame, np.ndarray)
        or frame.ndim != 3
        or frame.shape[0] < 360
        or frame.shape[1] < 640
        or int(frame.max()) <= 0
    ):
        return False
    if not is_map_overlay_frame(frame):
        return False
    if callable(getattr(runtime, "find_text", None)):
        from navigation.beacon_nav import _is_map_open

        return bool(_is_map_open(runtime, frame))
    return True


def _matches_blocking_overlay_texts(texts: Iterable[str]) -> str | None:
    """Return overlay kind ('monthly_card' | 'reward_overlay' | 'friend_summary' | 'phone_menu' | 'quick_food_panel') if OCR matches a safe AFK blocking popup."""
    lines = [t.strip() for t in texts if isinstance(t, str) and t.strip()]
    if not lines:
        return None
    joined = "".join(lines)
    if any(bad in joined for bad in BLOCKING_EXIT_FORBID_KEYWORDS):
        return None
    if any(kw in joined for kw in FRIEND_SUMMARY_KEYWORDS):
        return "friend_summary"
    if sum(1 for kw in PHONE_MENU_APP_KEYWORDS if kw in joined) >= 2:
        return "phone_menu"
    if any(kw in joined for kw in QUICK_FOOD_PANEL_KEYWORDS):
        return "quick_food_panel"
    if any(bad in joined for bad in BLOCKING_PURCHASE_FORBID_KEYWORDS):
        return None
    # Explicit daily-claim cues (e.g. 种星月卡每日福利 / 点击空白处领取奖励) stay claimable
    # even when a low-days renewal reminder ("续费"/"前往") also appears on the card.
    if any(kw in joined for kw in BLOCKING_MONTHLY_CARD_CLAIM_KEYWORDS):
        return "monthly_card"
    if any(bad in joined for bad in BLOCKING_OVERLAY_FORBID_KEYWORDS):
        return None
    if any(kw in joined for kw in ("种星月卡", "每日福利")):
        return "monthly_card"
    if any(kw in joined for kw in BLOCKING_OVERLAY_PROMPT_KEYWORDS) or any(
        kw in joined for kw in ("获得物品", "恭喜获得")
    ):
        return "reward_overlay"
    english_lines = [normalize_english_ocr_text(line) for line in lines]
    english = " ".join(english_lines)
    if _ENGLISH_OVERLAY_FORBID_RE.search(english) or not _ENGLISH_OVERLAY_PROMPT_RE.search(english):
        return None
    if "planet nurturing pass" in english and "daily reward" in english:
        return "monthly_card"
    if any(title in english_lines for title in _ENGLISH_REWARD_TITLES):
        return "reward_overlay"
    return None


def _has_friendship_completion_cue(frame: np.ndarray | None) -> bool:
    """Find the paired yellow stars above the friendship completion heading."""
    if (frame is None or getattr(frame, "ndim", 0) != 3
            or frame.shape[:2] != (720, 1280) or frame.shape[2] < 3):
        return False
    x, y, w, h = FRIENDSHIP_STARS_ROI
    hsv = cv2.cvtColor(frame[y:y + h, x:x + w], cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, (17, 110, 175), (44, 255, 255))
    if cv2.countNonZero(yellow) < 1800:
        return False
    _, _, components, _ = cv2.connectedComponentsWithStats(yellow)
    return any(
        72 <= width <= 170 and 40 <= height <= 106 and 1800 <= area <= 9000
        for _, _, width, height, area in components[1:]
    )


def has_fishing_social_popup(frame: np.ndarray | None) -> bool:
    """Gate OCR for the two social popups that can cover the fishing HUD."""
    return detect_friend_summary_popup(frame) is not None or _has_friendship_completion_cue(frame)


def _matches_friendship_completion(runtime, frame: np.ndarray) -> bool:
    def letters(roi: tuple[int, int, int, int]) -> str:
        hits = runtime.ocr(roi=roi, frame=frame)
        return re.sub(r"[^a-z]", "", "".join(hit.text for hit in hits).casefold())

    title = letters(FRIENDSHIP_TITLE_ROI)
    if not any(phrase in title for phrase in ("yourenowfriends", "youarenowfriends")):
        return False
    footer = letters(FRIENDSHIP_PROMPT_ROI)
    return any(phrase in footer for phrase in ("clickanywheretoclose", "tapanywheretoclose"))


def _dismiss_friendship_completion(runtime, *, max_attempts: int) -> tuple[bool, np.ndarray | None]:
    """Click the confirmation's empty lower band and verify that its text has cleared."""
    latest = None
    for attempt in range(max(1, max_attempts)):
        if getattr(runtime, "stopped", False):
            break
        runtime.click(*BLOCKING_DISMISS_POINT, hold_alt=attempt > 0, post_delay=0.75)
        latest = runtime.capture()
        if latest is None:
            break
        if not _matches_friendship_completion(runtime, latest):
            runtime.log("已关闭「成为好友」遮罩，继续自动钓鱼。", detail=True)
            return True, latest
    return False, latest


def _click_blocking_point(runtime, xy: tuple[int, int], *, post_delay: float = 0.75, hold_alt: bool = False) -> None:
    """Click a safe overlay dismiss coordinate, gracefully falling back if test stubs omit `hold_alt`."""
    if hold_alt:
        try:
            runtime.click(xy[0], xy[1], post_delay=post_delay, hold_alt=True)
            return
        except TypeError:
            pass
    runtime.click(xy[0], xy[1], post_delay=post_delay)


def _find_safe_prompt_click_xy(hits: Sequence[object]) -> tuple[int, int] | None:
    """Return the center of a safe claim/continue prompt hit inside `BLOCKING_PROMPT_ROI`, if any."""
    px0, py0, pw, ph = BLOCKING_PROMPT_ROI
    for hit in hits:
        text = str(getattr(hit, "text", "") or "").strip()
        box = getattr(hit, "box", None)
        if not text or not box or len(box) != 4:
            continue
        if any(bad in text for bad in BLOCKING_OVERLAY_FORBID_KEYWORDS):
            continue
        if not any(kw in text for kw in BLOCKING_OVERLAY_PROMPT_KEYWORDS):
            continue
        bx, by, bw, bh = (int(v) for v in box)
        if bw <= 0 or bh <= 0:
            continue
        cx, cy = bx + bw // 2, by + bh // 2
        if px0 <= cx <= (px0 + pw) and py0 <= cy <= (py0 + ph):
            return (cx, cy)
    return None


def _default_friend_summary_close_xy(runtime) -> tuple[int, int]:
    """Compute fallback 1280x720 close-button coordinates scaled for 16:9 / 16:10 viewports."""
    raw_scale = getattr(runtime, "capture_vertical_scale", 1.0)
    scale = float(raw_scale) if isinstance(raw_scale, (int, float)) and raw_scale > 0 else 1.0
    v = max(0.5, min(1.5, scale))
    cx, cy = FRIEND_SUMMARY_CLOSE_POINT
    return (cx, int(round(360 + (cy - 360) * v)))


def dismiss_fishing_blocking_popup(
    runtime,
    frame: np.ndarray | None = None,
    *,
    max_steps: int = 6,
) -> tuple[bool, np.ndarray | None]:
    """Safely claim/dismiss daily-reset monthly card, item-reward, friend-summary, overeat, phone-menu, or quick-food popups.

    Intended to be called only when the normal fishing HUD is missing/blocked or when a fast visual
    popup detector triggers, so normal gameplay incurs 0 OCR cost.
    """
    from food_vision import VK_ESCAPE, dismiss_overeat_confirm

    curr = runtime.capture() if frame is None else frame
    if curr is None or not callable(getattr(runtime, "ocr", None)):
        return (False, curr)

    dismissed_any = False
    friend_summary_attempts = 0
    prev_overlay_kind: str | None = None
    same_overlay_attempts = 0
    steps = max(1, int(max_steps))
    for step in range(steps):
        if getattr(runtime, "stopped", False) or curr is None:
            break
        if _is_map_blocking(runtime, curr):
            runtime.log("检测到当前处于 M 大地图界面，跳过弹窗点击避免误点地图。", detail=True)
            break

        if _has_friendship_completion_cue(curr) and _matches_friendship_completion(runtime, curr):
            closed, curr = _dismiss_friendship_completion(runtime, max_attempts=min(steps - step, 2))
            if not closed:
                break
            dismissed_any = True
            prev_overlay_kind = None
            same_overlay_attempts = 0
            continue

        visual_close_xy = detect_friend_summary_popup(curr) if isinstance(curr, np.ndarray) else None
        kind: str | None = None
        prompt_click_xy: tuple[int, int] | None = None
        if visual_close_xy is not None:
            title_hits = runtime.ocr(roi=FRIEND_SUMMARY_TITLE_ROI, frame=curr)
            title_texts = [getattr(h, "text", "") for h in title_hits]
            kind = _matches_blocking_overlay_texts(title_texts)
        if kind is None:
            if dismiss_overeat_confirm(runtime, curr):
                dismissed_any = True
                prev_overlay_kind = None
                same_overlay_attempts = 0
                curr = runtime.capture()
                continue
            prompt_hits = runtime.ocr(roi=BLOCKING_PROMPT_ROI, frame=curr)
            prompt_texts = [getattr(h, "text", "") for h in prompt_hits]
            modal_hits = runtime.ocr(roi=BLOCKING_MODAL_ROI, frame=curr)
            modal_texts = [getattr(h, "text", "") for h in modal_hits]
            kind = _matches_blocking_overlay_texts((*prompt_texts, *modal_texts))
            prompt_click_xy = _find_safe_prompt_click_xy(prompt_hits)
            if kind == "phone_menu":
                left_joined = "".join(
                    getattr(h, "text", "")
                    for h in modal_hits
                    if getattr(h, "box", None) is None or h.box[0] < 560
                )
                if sum(1 for kw in PHONE_MENU_APP_KEYWORDS if kw in left_joined) < 2:
                    kind = None
        if kind is None:
            break

        if kind in ("phone_menu", "quick_food_panel"):
            prev_overlay_kind = None
            same_overlay_attempts = 0
            press_fn = getattr(runtime, "press_key", None)
            if callable(press_fn):
                press_fn(VK_ESCAPE, post_delay=0.60)
            else:
                ctrl = getattr(runtime, "controller", None)
                if ctrl is not None and callable(getattr(ctrl, "post_click_key", None)):
                    ctrl.post_click_key(VK_ESCAPE).wait()
                    runtime.sleep(0.60)
                else:
                    break
            dismissed_any = True
            label = "手机菜单" if kind == "phone_menu" else "快捷食物/背包栏"
            runtime.log(f"检测到{label}处于打开状态，已自动按 Esc 关闭并继续挂机。", detail=True)
            curr = runtime.capture()
            continue

        if kind == "friend_summary":
            prev_overlay_kind = None
            same_overlay_attempts = 0
            close_xy = visual_close_xy
            if close_xy is None and isinstance(curr, np.ndarray):
                close_xy = locate_friend_summary_close_button(curr)
            if close_xy is None:
                close_xy = _default_friend_summary_close_xy(runtime)
            if friend_summary_attempts == 0:
                runtime.click(close_xy[0], close_xy[1], post_delay=0.55)
            elif friend_summary_attempts == 1:
                try:
                    runtime.click(close_xy[0], close_xy[1], post_delay=0.55, hold_alt=True)
                except TypeError:
                    press_fn = getattr(runtime, "press_key", None)
                    if callable(press_fn):
                        press_fn(VK_ESCAPE, post_delay=0.55)
                    else:
                        runtime.click(close_xy[0], close_xy[1], post_delay=0.55)
            else:
                press_fn = getattr(runtime, "press_key", None)
                if callable(press_fn):
                    press_fn(VK_ESCAPE, post_delay=0.55)
                else:
                    runtime.click(close_xy[0], close_xy[1], post_delay=0.55)
            friend_summary_attempts += 1
            dismissed_any = True
            runtime.log("检测到「好友互动总结」弹窗遮挡画面，已自动关闭并继续挂机。")
            curr = runtime.capture()
            continue

        if kind == prev_overlay_kind:
            same_overlay_attempts += 1
        else:
            prev_overlay_kind = kind
            same_overlay_attempts = 0

        if same_overlay_attempts == 0:
            _click_blocking_point(runtime, BLOCKING_DISMISS_POINT, post_delay=0.75, hold_alt=False)
        elif same_overlay_attempts == 1:
            # First click didn't dismiss (e.g. locked cursor or non-clickable margin): unlock with Alt and click prompt/lower-center.
            target_xy = prompt_click_xy if prompt_click_xy is not None else BLOCKING_DISMISS_ALT_POINTS[0]
            _click_blocking_point(runtime, target_xy, post_delay=0.75, hold_alt=True)
        else:
            alt_idx = min(same_overlay_attempts - 1, len(BLOCKING_DISMISS_ALT_POINTS) - 1)
            _click_blocking_point(runtime, BLOCKING_DISMISS_ALT_POINTS[alt_idx], post_delay=0.75, hold_alt=True)

        dismissed_any = True
        label = "种星月卡每日福利弹窗" if kind == "monthly_card" else "获得物品/提示弹窗"
        runtime.log(f"检测到{label}遮挡画面，已自动点击领取/关闭并继续挂机。", detail=True)
        curr = runtime.capture()
    return (dismissed_any, curr)


def ensure_fishing_rod_equipped(
    runtime,
    adapter,
    vision: FishingVision,
    *,
    frame: np.ndarray | None = None,
    max_attempts: int = 3,
) -> bool:
    """Auto-switch to the fishing rod via the tool wheel if another tool is equipped.

    Checks the skin-independent bottom-right white action icon first (0 ms overhead when already
    holding a fishing rod). Supports both hold-and-release and toggle wheel behavior,
    as well as both locked-pointer and unlocked-cursor selection.
    """
    if not vision.rod_action_ready:
        return True

    curr = runtime.capture() if frame is None else frame
    if vision.is_fishing_rod_equipped(curr):
        return True

    # Already holding the fishing rod in active aiming (LMB held) or cast-in-water state:
    # the Tab wheel is disabled and the white rod icon shifts +70 px into ROD_ACTION_ACTIVE_ROI.
    is_active_fn = getattr(vision, "is_fishing_rod_active", None)
    if callable(is_active_fn) and is_active_fn(curr):
        if hasattr(adapter, "buttons"):
            set_left_hold(adapter, False, allow_background=False)
        runtime.sleep(0.35)
        chk = runtime.capture()
        if chk is not None and vision.is_fishing_rod_equipped(chk):
            runtime.log("检测到当前已处于持竿瞄准/抛竿状态，已自动复位为空闲持竿。", detail=True)
            return True
        if (
            chk is not None
            and getattr(vision, "tool_tab_ready", False)
            and not vision.is_tool_visible(chk)
            and callable(getattr(adapter, "click_mouse", None))
        ):
            retract_cast_and_wait(runtime, adapter, vision)
            chk = runtime.capture()
            if chk is not None and vision.is_fishing_rod_equipped(chk):
                runtime.log("检测到当前已处于抛竿/收线状态，已自动收竿复位为手持钓竿。", detail=True)
                return True
        if chk is not None and is_active_fn(chk):
            runtime.log("检测到当前已手持钓竿（处于瞄准/抛竿状态），跳过工具轮盘切换。", detail=True)
            return True
        if chk is not None:
            curr = chk

    # If the bottom-right Tab HUD is hidden at startup (e.g. Esc phone menu, quick-food/bag
    # panel, 06:00 monthly card overlay, or lingering overeat confirmation dialog), clear it
    # before trying to open the tool wheel.
    if (
        curr is not None
        and getattr(vision, "tool_tab_ready", False)
        and not vision.is_tool_visible(curr)
        and callable(getattr(runtime, "ocr", None))
    ):
        cleared, refreshed = dismiss_fishing_blocking_popup(runtime, curr)
        if cleared and refreshed is not None:
            curr = refreshed
            if vision.is_fishing_rod_equipped(curr):
                return True

    from navigation.controller import relative_camera

    tool_vk = _resolve_tool_ring_vk(runtime)
    attempts = max(1, int(max_attempts))

    def _wheel_open(img: np.ndarray) -> bool:
        if runtime.find_text(("工具焕新", "工具换新"), roi=WHEEL_BADGE_ROI, frame=img) is not None:
            return True
        return vision.find_wheel_rod_slot(img) is not None

    def _rod_highlighted(img: np.ndarray, slot_xy: tuple[int, int]) -> bool:
        if vision.is_wheel_slot_highlighted(img, slot_xy):
            return True
        sx, sy = slot_xy
        label_roi = (max(0, sx - 75), max(0, sy - 95), 150, 68)
        return runtime.find_text(("钓竿", "鱼竿"), roi=label_roi, frame=img) is not None

    for _attempt in range(attempts):
        if runtime.stopped:
            return False
        fg_fn = getattr(adapter, "foreground", None)
        was_fg = bool(fg_fn()) if callable(fg_fn) else True
        adapter.check()
        if not was_fg:
            # Give Unity ~180ms after regaining OS focus so Raw Input re-binds before Tab down.
            runtime.sleep(0.18)

        # Hold tool-ring key to open radial tool wheel, always releasing safely in finally.
        tab_held = False
        wheel_opened = False
        slot_xy = WHEEL_ROD_DEFAULT_XY
        try:
            if adapter.controller.post_key_down(tool_vk).wait().succeeded:
                adapter.held.add(tool_vk)
                tab_held = True
            runtime.sleep(0.28)
            wheel_frame = runtime.capture()
            if not _wheel_open(wheel_frame):
                runtime.sleep(0.22)
                wheel_frame = runtime.capture()
                if not _wheel_open(wheel_frame):
                    wheel_opened = False
                else:
                    wheel_opened = True
            else:
                wheel_opened = True

            if wheel_opened:
                detected_slot = vision.find_wheel_rod_slot(wheel_frame)
                if detected_slot is not None:
                    slot_xy = detected_slot

                vx = int(slot_xy[0] - WHEEL_CENTER_XY[0])
                vy = round((slot_xy[1] - WHEEL_CENTER_XY[1]) / getattr(runtime, "capture_vertical_scale", 1.0))
                relative_camera(runtime.controller, vx, vy)
                runtime.sleep(0.15)
                sel_frame = runtime.capture()
                if not _rod_highlighted(sel_frame, slot_xy):
                    # Stronger relative nudge (for locked pointer) + direct move (for unlocked cursor).
                    relative_camera(runtime.controller, int(round(vx * 1.4)), int(round(vy * 1.4)))
                    runtime.sleep(0.12)
                    sel_frame = runtime.capture()
                if not _rod_highlighted(sel_frame, slot_xy):
                    runtime.move(*slot_xy)
                    runtime.sleep(0.14)
        finally:
            if tab_held:
                adapter.release_key(tool_vk)

        if not wheel_opened:
            if _attempt + 1 < attempts and not runtime.stopped:
                # Cool down briefly after Tab release so retries never fire back-to-back in 2 ms,
                # and re-check for a menu (e.g. Esc phone mid-slide at frame 0) that finished opening.
                runtime.sleep(0.18)
                retry_frame = runtime.capture()
                if retry_frame is not None:
                    if vision.is_fishing_rod_equipped(retry_frame):
                        return True
                    if (
                        getattr(vision, "tool_tab_ready", False)
                        and not vision.is_tool_visible(retry_frame)
                        and callable(getattr(runtime, "ocr", None))
                    ):
                        cleared, refreshed = dismiss_fishing_blocking_popup(runtime, retry_frame)
                        if cleared and refreshed is not None and vision.is_fishing_rod_equipped(refreshed):
                            return True
            continue

        runtime.sleep(0.42)
        after_frame = runtime.capture()

        # Fallback if tool-ring acts as a toggle wheel (still open after release): click the rod slot directly.
        if _wheel_open(after_frame):
            runtime.click(int(slot_xy[0]), int(slot_xy[1]), post_delay=0.42)
            after_frame = runtime.capture()
            if _wheel_open(after_frame):
                runtime.controller.post_click_key(tool_vk).wait()
                runtime.sleep(0.25)
                after_frame = runtime.capture()

        if vision.is_fishing_rod_equipped(after_frame):
            runtime.log("检测到当前未手持钓竿，已自动通过工具轮盘切换为钓竿。")
            return True

        if _attempt + 1 < attempts and not runtime.stopped:
            runtime.sleep(0.22)
            recheck_frame = runtime.capture()
            if recheck_frame is not None and vision.is_fishing_rod_equipped(recheck_frame):
                runtime.log("检测到当前未手持钓竿，已自动通过工具轮盘切换为钓竿。")
                return True

    runtime.log("未能自动切换为钓竿，请确认工具轮盘中已有钓竿或手动切出钓竿后重试。")
    return False

"""Network disconnect / fluctuation modal detection and bounded auto-reconnect recovery.

Detects the in-game centered network error dialog (e.g. ``提示 / 网络异常，请重新登录(2001/4)``
with ``退出游戏`` on the left and ``重新连接`` on the right), retries clicking ONLY the safe
reconnect button to re-enter the 3D world, and fails cleanly when:
- auto-reconnect is disabled in settings,
- disconnects exceed ``max_retries`` within a short sliding window,
- re-entering the playable main world exceeds ``max_wait_seconds``, or
- manual account login / CAPTCHA intervention is required.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import numpy as np

from client_config import node_action_params
from task_control import task_time


NETWORK_RECONNECT_NODE = "MaaPetit_NetworkReconnect"
DEFAULT_RECONNECT_ENABLED = True
DEFAULT_RECONNECT_MAX_RETRIES = 3
DEFAULT_RECONNECT_MAX_WAIT_SECONDS = 90.0
DEFAULT_RECONNECT_WINDOW_SECONDS = 600.0

NETWORK_MODAL_ROI = (340, 160, 600, 360)
TITLE_BTN_ROI = (480, 545, 320, 95)
TOP_RIGHT_HUD_ROI = (860, 0, 420, 120)
BOTTOM_LEFT_HUD_ROI = (0, 610, 220, 110)
CENTER_DIALOG_ROI = (320, 180, 640, 380)
LOGIN_TOAST_ROI = (380, 70, 520, 140)
POPUP_DISMISS_ROI = (380, 520, 520, 170)
RIGHT_RECONNECT_FALLBACK_XY = (752, 454)

NETWORK_DISCONNECT_TEXT_KEYWORDS = (
    "网络异常",
    "网络波动",
    "网络连接异常",
    "网络连接失败",
    "网络连接中断",
    "网络连接已断开",
    "网络断开",
    "网络中断",
    "网络错误",
    "连接异常",
    "连接已断开",
    "连接断开",
    "连接中断",
    "连接超时",
    "连接失败",
    "与服务器断开",
    "服务器连接失败",
    "服务器断开",
    "请重新登录",
    "重新登录(",
    "请检查网络",
)
NETWORK_RECONNECT_BUTTON_KEYWORDS = (
    "重新连接",
    "重新登录",
    "重连",
    "重试",
)
NETWORK_CONFIRM_FALLBACK_KEYWORDS = ("确定", "确认")
NETWORK_BUTTON_FORBID_KEYWORDS = (
    "退出游戏",
    "退出",
    "离开",
    "关闭游戏",
    "取消",
    "购买",
    "充值",
    "支付",
    "续费",
    "付款",
)
PURE_EXIT_MODAL_KEYWORDS = ("确定退出游戏", "确认退出游戏", "是否退出游戏", "是否确认退出")

TITLE_START_KEYWORDS = ("开始游戏",)
TITLE_ENTER_KEYWORDS = ("进入游戏", "点击进入")
MAIN_HUD_KEYWORDS = ("活动中心", "星海唤舟", "星湾", "络米足迹", "背包", "街市导览")
MANUAL_LOGIN_KEYWORDS = ("验证码", "密码登录", "扫码登录")
UPDATE_OR_RESTART_KEYWORDS = (
    "重新启动",
    "重启游戏",
    "需要重启",
    "请重启",
    "发现新版本",
    "资源更新",
    "需要更新",
    "下载更新",
    "更新资源",
)
CONTINUE_POPUP_KEYWORDS = (
    "点击任意处领取奖励",
    "点击任意位置领取奖励",
    "点击任意区域领取奖励",
    "点击空白处领取奖励",
    "点击屏幕领取奖励",
    "点击任意处领取",
    "点击空白处领取",
    "点击屏幕领取",
    "点击屏幕继续",
    "点击空白处继续",
    "点击任意位置继续",
    "点击任意处继续",
    "点击继续",
    "跳过",
)


@dataclass(frozen=True)
class NetworkReconnectConfig:
    enabled: bool = DEFAULT_RECONNECT_ENABLED
    max_retries: int = DEFAULT_RECONNECT_MAX_RETRIES
    max_wait_seconds: float = DEFAULT_RECONNECT_MAX_WAIT_SECONDS
    window_seconds: float = DEFAULT_RECONNECT_WINDOW_SECONDS


@dataclass(frozen=True)
class NetworkModalMatch:
    kind: str
    click_xy: tuple[int, int]
    text: str


@dataclass(frozen=True)
class NetworkRecoveryResult:
    status: str
    frame: object | None = None
    message: str = ""
    retries_in_window: int = 0

    @property
    def triggered(self) -> bool:
        return self.status != "none"

    @property
    def recovered(self) -> bool:
        return self.status == "recovered"

    @property
    def fatal(self) -> bool:
        return self.status in {
            "disabled",
            "too_many_disconnects",
            "reconnect_timeout",
            "manual_login_required",
        }


def _coerce_bool(value, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    return default


def _coerce_int(value, default: int, *, low: int, high: int) -> int:
    try:
        parsed = int(str(value).strip()) if isinstance(value, str) else int(value)
    except (TypeError, ValueError):
        return default
    if parsed <= 0:
        return default
    return max(low, min(high, parsed))


def _coerce_float(value, default: float, *, low: float, high: float) -> float:
    try:
        parsed = float(str(value).strip()) if isinstance(value, str) else float(value)
    except (TypeError, ValueError):
        return default
    if parsed <= 0:
        return default
    return max(low, min(high, parsed))


def load_network_reconnect_config(
    context=None,
    params: dict | None = None,
) -> NetworkReconnectConfig:
    """Load global network-reconnect policy from ``MaaPetit_NetworkReconnect`` with optional overrides."""
    raw: dict = {}
    if context is not None and hasattr(context, "get_node_data"):
        try:
            node_params = node_action_params(context, NETWORK_RECONNECT_NODE)
            if isinstance(node_params, dict):
                raw.update(node_params)
        except Exception:
            pass
    if isinstance(params, dict):
        if "network_reconnect_enabled" in params:
            raw["enabled"] = params["network_reconnect_enabled"]
        if "network_reconnect_max_retries" in params:
            raw["max_retries"] = params["network_reconnect_max_retries"]
        if "network_reconnect_max_wait_seconds" in params:
            raw["max_wait_seconds"] = params["network_reconnect_max_wait_seconds"]
        if "network_reconnect_window_seconds" in params:
            raw["window_seconds"] = params["network_reconnect_window_seconds"]

    enabled = _coerce_bool(raw.get("enabled"), DEFAULT_RECONNECT_ENABLED)
    max_retries = _coerce_int(raw.get("max_retries"), DEFAULT_RECONNECT_MAX_RETRIES, low=1, high=20)
    max_wait_seconds = _coerce_float(
        raw.get("max_wait_seconds"),
        DEFAULT_RECONNECT_MAX_WAIT_SECONDS,
        low=10.0,
        high=600.0,
    )
    window_seconds = _coerce_float(
        raw.get("window_seconds"),
        DEFAULT_RECONNECT_WINDOW_SECONDS,
        low=30.0,
        high=3600.0,
    )
    return NetworkReconnectConfig(
        enabled=enabled,
        max_retries=max_retries,
        max_wait_seconds=max_wait_seconds,
        window_seconds=window_seconds,
    )


def network_reconnect_override_from_mxu_config(config: dict | None) -> dict:
    """Resolve ``MaaPetit_NetworkReconnect`` custom_action_param from saved MXU ``globalOptionValues``."""
    global_vals = (config or {}).get("globalOptionValues") or {}
    switch_val = global_vals.get("NetworkReconnect")
    enabled = DEFAULT_RECONNECT_ENABLED
    if isinstance(switch_val, dict):
        if "value" in switch_val:
            enabled = _coerce_bool(switch_val.get("value"), DEFAULT_RECONNECT_ENABLED)
        elif "caseName" in switch_val:
            enabled = str(switch_val.get("caseName") or "").strip().lower() in {"yes", "y", "true", "1"}

    limits_val = global_vals.get("NetworkReconnectLimits")
    values = limits_val.get("values") if isinstance(limits_val, dict) else {}
    if not isinstance(values, dict):
        values = {}
    max_retries = _coerce_int(values.get("max_retries"), DEFAULT_RECONNECT_MAX_RETRIES, low=1, high=20)
    max_wait_seconds = int(
        round(
            _coerce_float(
                values.get("max_wait_seconds"),
                DEFAULT_RECONNECT_MAX_WAIT_SECONDS,
                low=10.0,
                high=600.0,
            )
        )
    )
    return {
        "enabled": enabled,
        "max_retries": max_retries,
        "max_wait_seconds": max_wait_seconds,
    }


def _clamp_vscale(vertical_scale: float | None) -> float:
    if isinstance(vertical_scale, (int, float)) and vertical_scale > 0:
        return max(0.65, min(1.35, float(vertical_scale)))
    return 1.0


def _scale_y_center(y: float, vscale: float) -> float:
    return 360.0 + (y - 360.0) * vscale


def _crop_modal_band(
    bgr: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    vscale: float = 1.0,
    step: int = 2,
) -> np.ndarray:
    fh, fw = bgr.shape[:2]
    sx = fw / 1280.0
    sy = fh / 720.0
    sy1 = _scale_y_center(y1, vscale)
    sy2 = _scale_y_center(y2, vscale)
    rx1 = max(0, min(fw - 1, int(round(x1 * sx))))
    rx2 = max(rx1 + 1, min(fw, int(round(x2 * sx))))
    ry1 = max(0, min(fh - 1, int(round(sy1 * sy))))
    ry2 = max(ry1 + 1, min(fh, int(round(sy2 * sy))))
    return bgr[ry1:ry2:step, rx1:rx2:step]


def _detect_center_prompt_modal_at_scale(bgr: np.ndarray, vscale: float) -> bool:
    # 1. Two uniform warm-cream body bands above & below the message line.
    c1 = _crop_modal_band(bgr, 415, 232, 865, 292, vscale=vscale, step=3)
    c2 = _crop_modal_band(bgr, 415, 376, 865, 412, vscale=vscale, step=3)
    if c1.size == 0 or c2.size == 0:
        return False
    cream_pixels = np.concatenate([c1.reshape(-1, 3), c2.reshape(-1, 3)], axis=0)
    cb = cream_pixels[:, 0].astype(np.int16)
    cg = cream_pixels[:, 1].astype(np.int16)
    cr = cream_pixels[:, 2].astype(np.int16)
    c_max = np.maximum(np.maximum(cb, cg), cr)
    c_min = np.minimum(np.minimum(cb, cg), cr)
    c_sat = np.where(c_max > 0, (c_max - c_min) * 255 / np.maximum(c_max, 1), 0)
    c_gray = (cb + 2 * cg + cr) // 4
    cream_ok = (c_max >= 145) & (c_sat <= 60) & (cr >= cb - 4) & ((cr - cb) <= 55)
    if float(np.mean(cream_ok)) < 0.88:
        return False
    if float(np.std(c_gray)) > 14.0:
        return False
    body_med = float(np.median(c_gray))

    # 2. Dark charcoal header bar flanks (avoiding centered white title text).
    h1 = _crop_modal_band(bgr, 420, 178, 565, 208, vscale=vscale, step=2)
    h2 = _crop_modal_band(bgr, 715, 178, 860, 208, vscale=vscale, step=2)
    if h1.size == 0 or h2.size == 0:
        return False
    hdr = np.concatenate([h1.reshape(-1, 3), h2.reshape(-1, 3)], axis=0)
    hb = hdr[:, 0].astype(np.int16)
    hg = hdr[:, 1].astype(np.int16)
    hr = hdr[:, 2].astype(np.int16)
    h_max = np.maximum(np.maximum(hb, hg), hr)
    h_min = np.minimum(np.minimum(hb, hg), hr)
    h_sat = np.where(h_max > 0, (h_max - h_min) * 255 / np.maximum(h_max, 1), 0)
    h_gray = (hb + 2 * hg + hr) // 4
    hdr_ok = (h_gray >= 25) & (h_gray <= 135) & (h_sat <= 55)
    if float(np.mean(hdr_ok)) < 0.82:
        return False
    if float(np.std(h_gray)) > 20.0:
        return False
    hdr_med = float(np.median(h_gray))
    if (body_med - hdr_med) < 75.0:
        return False

    # 3. Dark button pill(s) near the bottom of the dialog.
    btn = _crop_modal_band(bgr, 435, 434, 845, 474, vscale=vscale, step=2)
    if btn.size == 0:
        return False
    b_gray = (
        btn[:, :, 0].astype(np.int16)
        + 2 * btn[:, :, 1].astype(np.int16)
        + btn[:, :, 2].astype(np.int16)
    ) // 4
    dark_btn_ratio = float(np.mean(b_gray <= min(125.0, body_med - 70.0)))
    return dark_btn_ratio >= 0.30


def detect_center_prompt_modal(
    bgr: np.ndarray,
    *,
    vertical_scale: float | None = None,
) -> bool:
    """Fast (<0.3ms) OpenCV detector for the centered dark-header + flat-cream prompt dialog.

    Required because the blurred bottom-right Tab icon behind the modal can still satisfy
    ``is_idle_hud(...)``. Triggers an OCR confirmation pass without ever clicking blindly.
    """
    if bgr is None or not isinstance(bgr, np.ndarray) or bgr.ndim != 3 or bgr.size == 0:
        return False
    fh, fw = bgr.shape[:2]
    if fh < 360 or fw < 640:
        return False
    if vertical_scale is not None:
        return _detect_center_prompt_modal_at_scale(bgr, _clamp_vscale(vertical_scale))
    if _detect_center_prompt_modal_at_scale(bgr, 1.0):
        return True
    # Only probe 16:10 vertical scale (0.9) when the shared inner cream band looks flat & bright.
    probe = _crop_modal_band(bgr, 430, 250, 850, 290, vscale=1.0, step=4)
    if probe.size == 0:
        return False
    p_gray = (
        probe[:, :, 0].astype(np.int16)
        + 2 * probe[:, :, 1].astype(np.int16)
        + probe[:, :, 2].astype(np.int16)
    ) // 4
    if float(np.median(p_gray)) >= 145.0 and float(np.std(p_gray)) <= 14.0:
        return _detect_center_prompt_modal_at_scale(bgr, 0.9)
    return False


def _has_dark_right_pill(bgr: np.ndarray, *, vertical_scale: float = 1.0) -> bool:
    if bgr is None or not isinstance(bgr, np.ndarray) or bgr.ndim != 3 or bgr.size == 0:
        return False
    pill = _crop_modal_band(bgr, 655, 434, 850, 474, vscale=_clamp_vscale(vertical_scale), step=2)
    if pill.size == 0:
        return False
    gray = (
        pill[:, :, 0].astype(np.int16)
        + 2 * pill[:, :, 1].astype(np.int16)
        + pill[:, :, 2].astype(np.int16)
    ) // 4
    return float(np.mean(gray <= 125)) >= 0.40


def _hit_center(hit) -> tuple[int, int] | None:
    box = getattr(hit, "box", None)
    if not box or len(box) != 4:
        return None
    bx, by, bw, bh = (int(v) for v in box)
    if bw <= 0 or bh <= 0:
        return None
    return (bx + bw // 2, by + bh // 2)


def classify_network_disconnect_hits(
    hits: Sequence[object],
    *,
    frame: np.ndarray | None = None,
    vertical_scale: float = 1.0,
) -> NetworkModalMatch | None:
    """Classify OCR hits in ``NETWORK_MODAL_ROI`` and return the safe reconnect click point.

    Strictly refuses to click ``退出游戏`` / ``退出`` / ``离开`` / ``取消`` or pure exit-game modals.
    """
    vscale = _clamp_vscale(vertical_scale)
    parsed: list[tuple[str, tuple[int, int] | None]] = []
    for hit in hits:
        text = str(getattr(hit, "text", "") or "").strip()
        if not text:
            continue
        parsed.append((text, _hit_center(hit)))
    if not parsed:
        return None

    joined = "".join(t for t, _ in parsed)
    button_min_y = int(round(_scale_y_center(390.0, vscale)))

    # Collect ALL forbidden button hits so no candidate or fallback can ever overlap them.
    forbidden_centers: list[tuple[int, int]] = []
    left_exit_cx: int | None = None
    for text, center in parsed:
        if center is None or center[1] < button_min_y:
            continue
        if any(bad in text for bad in NETWORK_BUTTON_FORBID_KEYWORDS):
            forbidden_centers.append(center)
            if left_exit_cx is None and center[0] < 620 and any(bad in text for bad in ("退出游戏", "退出", "离开")):
                left_exit_cx = center[0]

    def _safe_from_forbidden(center: tuple[int, int]) -> bool:
        if any(abs(center[0] - fx) < 100 for fx, _ in forbidden_centers):
            return False
        if left_exit_cx is not None and center[0] < 635:
            return False
        return True

    # Primary search: explicit reconnect button in the bottom button band.
    reconnect_btn: tuple[str, tuple[int, int]] | None = None
    for text, center in parsed:
        if center is None or center[1] < button_min_y:
            continue
        if any(bad in text for bad in NETWORK_BUTTON_FORBID_KEYWORDS):
            continue
        if any(kw in text for kw in NETWORK_RECONNECT_BUTTON_KEYWORDS):
            if not _safe_from_forbidden(center):
                continue
            reconnect_btn = (text, center)
            break

    has_network_body = any(kw in joined for kw in NETWORK_DISCONNECT_TEXT_KEYWORDS)
    is_pure_exit = any(kw in joined for kw in PURE_EXIT_MODAL_KEYWORDS)
    has_payment_body = any(bad in joined for bad in ("购买", "充值", "支付", "续费", "付款"))
    if is_pure_exit and reconnect_btn is None:
        return None
    if has_payment_body and reconnect_btn is None:
        return None
    if not has_network_body and reconnect_btn is None:
        return None

    if reconnect_btn is not None:
        return NetworkModalMatch(
            kind="network_disconnect",
            click_xy=reconnect_btn[1],
            text=joined[:120],
        )

    # Secondary search: clean confirm button ("确定" / "确认") when body explicitly reports a network error.
    if has_network_body:
        for text, center in parsed:
            if center is None or center[1] < button_min_y:
                continue
            if any(bad in text for bad in NETWORK_BUTTON_FORBID_KEYWORDS):
                continue
            clean_text = "".join(ch for ch in text if "\u4e00" <= ch <= "\u9fff")
            if clean_text in NETWORK_CONFIRM_FALLBACK_KEYWORDS and _safe_from_forbidden(center):
                return NetworkModalMatch(
                    kind="network_disconnect",
                    click_xy=center,
                    text=joined[:120],
                )

    # Guarded right-pill fallback ONLY when network body text + left "退出游戏" are both confirmed,
    # NO forbidden/unrelated button text occupies the right pill, and the right pill is visually dark.
    right_pill_has_forbidden = any(fx >= 620 for fx, _ in forbidden_centers)
    if (
        has_network_body
        and left_exit_cx is not None
        and not right_pill_has_forbidden
        and (frame is None or not isinstance(frame, np.ndarray) or _has_dark_right_pill(frame, vertical_scale=vscale))
    ):
        fx, fy = RIGHT_RECONNECT_FALLBACK_XY
        return NetworkModalMatch(
            kind="network_disconnect",
            click_xy=(fx, int(round(_scale_y_center(float(fy), vscale)))),
            text=joined[:120],
        )

    return None


def detect_network_disconnect_modal(
    runtime,
    frame,
    *,
    require_visual_hint: bool = False,
) -> NetworkModalMatch | None:
    """Detect a network disconnect modal on ``frame`` and locate its safe reconnect button."""
    if frame is None:
        return None
    vscale = _clamp_vscale(getattr(runtime, "capture_vertical_scale", 1.0))
    if require_visual_hint and isinstance(frame, np.ndarray):
        if not detect_center_prompt_modal(frame, vertical_scale=vscale):
            return None
    ocr_fn = getattr(runtime, "ocr", None)
    if not callable(ocr_fn):
        return None
    hits = ocr_fn(roi=NETWORK_MODAL_ROI, frame=frame)
    return classify_network_disconnect_hits(hits, frame=frame, vertical_scale=vscale)


def _click_safe(runtime, xy: tuple[int, int], *, post_delay: float = 0.65, hold_alt: bool = False) -> None:
    if hold_alt:
        try:
            runtime.click(xy[0], xy[1], post_delay=post_delay, hold_alt=True)
            return
        except TypeError:
            pass
    runtime.click(xy[0], xy[1], post_delay=post_delay)


def _find_text_safe(runtime, patterns: Iterable[str], *, roi: Sequence[int], frame):
    find_fn = getattr(runtime, "find_text", None)
    if callable(find_fn):
        return find_fn(patterns, roi=roi, frame=frame)
    ocr_fn = getattr(runtime, "ocr", None)
    if not callable(ocr_fn):
        return None
    pat_list = [patterns] if isinstance(patterns, str) else list(patterns)
    for hit in ocr_fn(roi=roi, frame=frame):
        text = str(getattr(hit, "text", "") or "")
        if any(p in text for p in pat_list):
            return hit
    return None


def _is_main_world_ready(runtime, frame, *, fishing_vision=None) -> bool:
    if frame is None:
        return False
    vscale = _clamp_vscale(getattr(runtime, "capture_vertical_scale", 1.0))
    if isinstance(frame, np.ndarray) and detect_center_prompt_modal(frame, vertical_scale=vscale):
        return False
    if _find_text_safe(runtime, MAIN_HUD_KEYWORDS, roi=TOP_RIGHT_HUD_ROI, frame=frame) is not None:
        return True
    if _find_text_safe(runtime, ("显示鼠标",), roi=BOTTOM_LEFT_HUD_ROI, frame=frame) is not None:
        return True
    if fishing_vision is not None:
        from fishing_vision import is_idle_hud

        if is_idle_hud(fishing_vision, frame):
            return True
    return False


class NetworkReconnectGuard:
    """Tracks short-window disconnects and manages bounded reconnect + world re-entry."""

    def __init__(
        self,
        config: NetworkReconnectConfig | None = None,
        *,
        now_fn: Callable[[], float] | None = None,
    ) -> None:
        self.config = config or NetworkReconnectConfig()
        self._now_fn = now_fn or task_time.monotonic
        self._retry_timestamps: list[float] = []

    @classmethod
    def from_context(
        cls,
        context=None,
        *,
        params: dict | None = None,
        now_fn: Callable[[], float] | None = None,
    ) -> "NetworkReconnectGuard":
        return cls(load_network_reconnect_config(context, params=params), now_fn=now_fn)

    def _prune_window(self, now: float) -> None:
        cutoff = now - max(1.0, float(self.config.window_seconds))
        self._retry_timestamps = [ts for ts in self._retry_timestamps if ts >= cutoff]

    @property
    def recent_retry_count(self) -> int:
        self._prune_window(float(self._now_fn()))
        return len(self._retry_timestamps)

    def _fail(
        self,
        runtime,
        status: str,
        category: str,
        message: str,
        *,
        frame=None,
        retries: int = 0,
    ) -> NetworkRecoveryResult:
        runtime.log(message)
        diag_fn = getattr(runtime, "diagnostic", None)
        if callable(diag_fn):
            diag_fn(
                category,
                message,
                image=frame if isinstance(frame, np.ndarray) else None,
                details={
                    "status": status,
                    "retries_in_window": retries,
                    "max_retries": self.config.max_retries,
                    "max_wait_seconds": self.config.max_wait_seconds,
                    "window_seconds": self.config.window_seconds,
                },
            )
        return NetworkRecoveryResult(
            status=status,
            frame=frame,
            message=message,
            retries_in_window=retries,
        )

    def check_and_recover(
        self,
        runtime,
        frame=None,
        *,
        fishing_vision=None,
        adapter=None,
        require_visual_hint: bool = False,
        force_ocr: bool = False,
        dismiss_overlay_fn: Callable[[object], bool] | None = None,
        max_wait_override: float | None = None,
        handback_on_update: bool = False,
    ) -> NetworkRecoveryResult:
        """Detect a network disconnect modal and attempt bounded reconnect back into the 3D world."""
        curr = runtime.capture() if frame is None else frame
        if curr is None:
            return NetworkRecoveryResult("none", frame=curr)

        modal = detect_network_disconnect_modal(
            runtime,
            curr,
            require_visual_hint=(require_visual_hint and not force_ocr),
        )
        if modal is None:
            return NetworkRecoveryResult("none", frame=curr)

        if adapter is not None and callable(getattr(adapter, "release", None)):
            adapter.release()

        if not self.config.enabled:
            return self._fail(
                runtime,
                "disabled",
                "network_disconnect_disabled",
                "检测到网络波动/断线弹窗，但当前已关闭断线自动重连，任务已报错停止。",
                frame=curr,
                retries=0,
            )

        now = float(self._now_fn())
        self._prune_window(now)
        if len(self._retry_timestamps) >= self.config.max_retries:
            return self._fail(
                runtime,
                "too_many_disconnects",
                "network_disconnect_limit",
                f"短时间内连续出现网络波动/断线超过 {self.config.max_retries} 次，已放弃重连并报错停止。",
                frame=curr,
                retries=len(self._retry_timestamps) + 1,
            )

        max_wait_s = float(self.config.max_wait_seconds)
        if max_wait_override is not None:
            max_wait_s = max(1.0, min(max_wait_s, float(max_wait_override)))

        self._retry_timestamps.append(now)
        attempt_no = len(self._retry_timestamps)
        deadline = now + max_wait_s
        min_settle_s = min(1.2, max_wait_s * 0.20)
        ready_interval_s = min(0.5, max_wait_s * 0.08)

        runtime.log(
            f"检测到网络波动/断线弹窗，正在尝试点击「重新连接」返回世界"
            f"（短时间第 {attempt_no}/{self.config.max_retries} 次，最长等待 {int(round(max_wait_s))} 秒）……"
        )
        # Always hold Alt when clicking the disconnect dialog so a locked 3D camera cursor never
        # swallows the first click and every reconnect click is strictly counted against max_retries.
        last_modal_click_at = now
        _click_safe(runtime, modal.click_xy, post_delay=0.65, hold_alt=True)
        last_title_click_at = -1e9
        title_click_attempts = 0
        last_popup_click_at = -1e9
        ready_streak = 0
        last_ready_at = -1e9

        def _timeout_result(latest_frame):
            return self._fail(
                runtime,
                "reconnect_timeout",
                "network_reconnect_timeout",
                f"网络断线重连等待超过 {int(round(max_wait_s))} 秒仍未回到游戏主界面，已放弃并报错停止。",
                frame=latest_frame,
                retries=len(self._retry_timestamps),
            )

        while not getattr(runtime, "stopped", False):
            now = float(self._now_fn())
            if now >= deadline:
                return _timeout_result(curr)

            curr = runtime.capture()
            now = float(self._now_fn())
            if now >= deadline:
                return _timeout_result(curr)
            if curr is None:
                runtime.sleep(min(0.5, max(0.05, deadline - now)))
                continue

            # 1. Check whether a network disconnect modal is still present or re-appeared.
            modal_again = detect_network_disconnect_modal(runtime, curr, require_visual_hint=False)
            now = float(self._now_fn())
            if now >= deadline:
                return _timeout_result(curr)
            if modal_again is not None:
                ready_streak = 0
                if (now - last_modal_click_at) >= 2.2:
                    self._prune_window(now)
                    if len(self._retry_timestamps) >= self.config.max_retries:
                        return self._fail(
                            runtime,
                            "too_many_disconnects",
                            "network_disconnect_limit",
                            f"短时间内连续出现网络波动/断线超过 {self.config.max_retries} 次，已放弃重连并报错停止。",
                            frame=curr,
                            retries=len(self._retry_timestamps) + 1,
                        )
                    self._retry_timestamps.append(now)
                    attempt_no = len(self._retry_timestamps)
                    runtime.log(
                        f"重连期间再次出现网络波动/断线弹窗，继续尝试「重新连接」"
                        f"（短时间第 {attempt_no}/{self.config.max_retries} 次）……"
                    )
                    last_modal_click_at = now
                    _click_safe(
                        runtime,
                        modal_again.click_xy,
                        post_delay=min(0.65, max(0.0, deadline - now)),
                        hold_alt=True,
                    )
                    continue
                runtime.sleep(min(0.4, max(0.05, deadline - now)))
                continue

            # 2. Manual account login / CAPTCHA cannot be automated -> fail immediately.
            if (
                _find_text_safe(runtime, MANUAL_LOGIN_KEYWORDS, roi=CENTER_DIALOG_ROI, frame=curr) is not None
                and _find_text_safe(runtime, ("欢迎进入游戏",), roi=LOGIN_TOAST_ROI, frame=curr) is None
            ):
                return self._fail(
                    runtime,
                    "manual_login_required",
                    "network_reconnect_manual_login",
                    "网络断线重连时出现账号登录或验证弹窗，无法自动重连，任务已报错停止。",
                    frame=curr,
                    retries=len(self._retry_timestamps),
                )

            # 3. Hand back to StartGameAction if a hot-update / restart prompt appears during launch.
            if handback_on_update and (
                _find_text_safe(runtime, UPDATE_OR_RESTART_KEYWORDS, roi=CENTER_DIALOG_ROI, frame=curr) is not None
            ):
                return NetworkRecoveryResult(
                    status="handback",
                    frame=curr,
                    retries_in_window=len(self._retry_timestamps),
                )

            # 4. Title screen re-entry (`开始游戏` / `进入游戏`).
            title_hit = _find_text_safe(runtime, TITLE_START_KEYWORDS, roi=TITLE_BTN_ROI, frame=curr)
            if title_hit is None:
                title_hit = _find_text_safe(runtime, TITLE_ENTER_KEYWORDS, roi=TITLE_BTN_ROI, frame=curr)
            now = float(self._now_fn())
            if now >= deadline:
                return _timeout_result(curr)
            if title_hit is not None:
                ready_streak = 0
                if (now - last_title_click_at) >= 2.0:
                    center = _hit_center(title_hit) or (640, 590)
                    title_click_attempts += 1
                    runtime.log(f"断线重连已回到标题界面，正在点击「{getattr(title_hit, 'text', '进入游戏')}」返回世界……")
                    last_title_click_at = now
                    _click_safe(
                        runtime,
                        center,
                        post_delay=min(1.2, max(0.0, deadline - now)),
                        hold_alt=(title_click_attempts >= 2),
                    )
                    continue
                runtime.sleep(min(0.5, max(0.05, deadline - now)))
                continue
            title_click_attempts = 0

            # 5. Confirm return to playable 3D main world (requires 2 consecutive clean frames after settle).
            if (now - last_modal_click_at) >= min_settle_s and _is_main_world_ready(
                runtime, curr, fishing_vision=fishing_vision
            ):
                now = float(self._now_fn())
                if now >= deadline:
                    return _timeout_result(curr)
                if ready_streak == 0 or (now - last_ready_at) >= ready_interval_s:
                    ready_streak += 1
                    last_ready_at = now
                if ready_streak >= 2:
                    runtime.log("网络断线已重新连接并成功回到游戏主界面，继续执行任务。")
                    return NetworkRecoveryResult(
                        status="recovered",
                        frame=curr,
                        retries_in_window=len(self._retry_timestamps),
                    )
                runtime.sleep(min(0.45, max(0.05, min(ready_interval_s, deadline - now))))
                continue

            ready_streak = 0

            # 6. Clear post-entry reward / monthly-card / continue overlays blocking main HUD.
            now = float(self._now_fn())
            if now >= deadline:
                return _timeout_result(curr)
            if (now - last_popup_click_at) >= 1.0:
                if dismiss_overlay_fn is not None:
                    if dismiss_overlay_fn(curr):
                        last_popup_click_at = float(self._now_fn())
                        if last_popup_click_at >= deadline:
                            return _timeout_result(curr)
                        continue
                else:
                    cont_hit = _find_text_safe(runtime, CONTINUE_POPUP_KEYWORDS, roi=POPUP_DISMISS_ROI, frame=curr)
                    now = float(self._now_fn())
                    if now >= deadline:
                        return _timeout_result(curr)
                    if cont_hit is not None:
                        center = _hit_center(cont_hit) or (640, 660)
                        last_popup_click_at = now
                        _click_safe(
                            runtime,
                            center,
                            post_delay=min(0.75, max(0.0, deadline - now)),
                            hold_alt=False,
                        )
                        continue

            now = float(self._now_fn())
            if now >= deadline:
                return _timeout_result(curr)
            runtime.sleep(min(0.5, max(0.05, deadline - now)))

        return NetworkRecoveryResult(
            status="stopped",
            frame=curr,
            retries_in_window=len(self._retry_timestamps),
        )

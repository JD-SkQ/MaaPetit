"""Top-down coastal patrol auto-fishing state machine for 《星布谷地》(Petit Planet).

Workflow:
1. Camera pitch lock (`最俯视视角`): Push camera pitch down to full top-down view and
   detect which side of the screen holds the deep ocean (`"left"` or `"right"`).
2. Coastline visual-servoing patrol (`沿海岸分界线巡逻`): Walk forward along the beach /
   shallow coral shoal while pure-pursuit camera yaw keeps the deep-water drop-off
   boundary aligned at a steady offset from screen center.
3. Fish spotting & closed-loop aiming (`鱼影发现与抛竿点闭环瞄准`):
   - Continuously scan open deep ocean for dark fish silhouettes and fish schools.
   - When a castable fish enters the mid-screen zone, stop walking and hold Left Mouse
     Button to reveal the 2D cast reticle (camera locks while aiming).
   - Steer the reticle onto the fish with self-calibrating proportional mouse deltas
     until the reticle transitions from dashed (`miss`) to solid glowing ring (`hit`),
     then release immediately to cast.
   - If the fish is out of cast range, drag the reticle onto land (`red`) to cancel
     cleanly (or retract immediately if cast), then continue patrolling.
4. Fishing takeover (`自动咬钩与红线防断线收线`): Hand off to shared `FishingVision` +
   `run_reel_loop` (using top-down water-band bounds), auto-dismiss new-catch dialogue,
   record OCR harvest counts, restore top-down pitch, and resume patrolling.
5. Stall turnaround & stamina guard (`卡阻自动掉头往返 + 零饥饿自动吃食物`):
   - Measure static-shore scrolling motion while walking; clear minor beach rocks with a
     short inland sidestep, and execute a clean 180-degree coastline turnaround (flipping
     `ocean_side`) when blocked by piers, cliffs, or beach ends for infinite patrol.
   - Reuse `FoodVision` zero-hunger auto-eat (`[Z]`) and stop safely on bag full or
     exhausted food.
"""
from __future__ import annotations

from collections import Counter
import math
import time as wall_time

import cv2
import numpy as np
from maa.custom_action import CustomAction

from claim_assist import (
    CollectionAssistVision,
    HudFootprintsClaimState,
    maybe_claim_hud_footprints,
)
from client_config import parse_custom_param
from coastal_ai import analyze_pier_obstacle
from coastal_pier_pose import (
    PierPose,
    get_coastal_pier_localizer,
    is_pose_on_pier_deck,
    pier_world_delta_to_keys,
    pier_yaw_align_dx,
    plan_pier_bypass_waypoints,
)
from coastal_samples import CoastalSampleCollector, submit_aim_samples
from coastal_vision import (
    COASTAL_FISH_MAX_Y,
    COAST_RED_LINE_ROI,
    CoastalAdaptiveTracker,
    CoastalVision,
    Contour2DPlan,
    FishShadow,
    ShoreFeatures,
    aim_and_cast_reticle,
    detect_runtime_reticle,
    RECAST_SEARCH_RADIUS_PX,
    reacquire_nearby_fish,
    analyze_coastline,
    coastal_scene_motion,
    detect_fish_shadows,
    detect_ocean_side,
    extend_ocean_with_surf,
    extract_shore_features,
    match_fish_shadow,
    match_shore_progress,
    normalize_fish_target_quality,
    plan_coastal_contour_2d,
    segment_coastal_scene,
    segment_open_ocean,
    select_fish_shadows,
)
from daily.exploration import DialogueDetector
from daily.runtime import Runtime
from game_view import DisplayProfile
from network_recovery import NetworkReconnectGuard
from fishing_stats import FishingSessionTracker
from fishing_stop import (
    FishingStopController,
    format_stop_reason_tag,
    parse_fishing_stop_policy,
)
from fishing_vision import (
    BAG_FULL_KEYWORDS,
    BiteHit,
    CATCH_TOAST_ROI,
    CENTER_TOAST_ROI,
    DIALOGUE_TEXT_ROI,
    FishingVision,
    MAX_EAT_ATTEMPTS,
    NO_STAMINA_KEYWORDS,
    REJECT_CAST_KEYWORDS,
    detect_incoming_call_popup,
    dismiss_fishing_blocking_popup,
    has_fishing_social_popup,
    ensure_fishing_rod_equipped,
    extract_catch_name,
    format_harvest_summary,
    inspect_catch_toast_rarity,
    is_cast_line_active,
    is_line_snap_after_reel,
    is_idle_hud,
    is_map_overlay_frame,
    make_idle_hud_ready_fn,
    make_pre_eat_ready_fn,
    finish_catch_dialogue,
    recognize_catch_info,
    recognize_catch_name,
    retract_cast_and_wait,
    retract_if_line_still_active,
    run_reel_loop,
)
from food_vision import FoodVision, dismiss_overeat_confirm, perform_safe_eat
from game_keys import Binding
from navigation.controller import ForegroundInput, relative_camera
from navigation.map_return import return_to_coast_via_map
from navigation.smooth_turn import SmoothTurnConfig, SmoothTurnServo
from registration import agent_action
from task_control import task_time


def _cancel_fish_cooldown_s(cancel_reason: str | None) -> float:
    """Return post-cancel patrol cooldown: fast rescan on transient reticle loss, walk past static misses."""
    if cancel_reason in ("no_reticle", "target_lost"):
        return 0.35
    if cancel_reason == "on_target_miss":
        return 1.5
    return 2.4


_VK_LSHIFT = 160
_LSHIFT_BINDING = Binding("key", _VK_LSHIFT)
_SMOOTH_TURN_BACKOFF_S = 0.48


def _next_quick_stall_streak(
    walk_time: float,
    last_turnaround_walk: float,
    quick_stall_streak: int,
) -> int:
    """按 9s 纯步行窗口计算连续卡阻阶数（封顶 3），超窗归零。"""
    if (float(walk_time) - float(last_turnaround_walk)) <= 9.0:
        return min(3, int(quick_stall_streak) + 1)
    return 0


def _tracker_px_per_deg_kwargs(tracker: CoastalAdaptiveTracker | None) -> dict[str, float]:
    """仅当 tracker 存在有限正数 `px_per_deg` 时返回透传参数，保持调用签名兼容。"""
    raw = getattr(tracker, "px_per_deg", None)
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = float(raw)
        if np.isfinite(val) and val > 0.0:
            return {"px_per_deg": val}
    return {}


def _safe_release_binding(adapter: ForegroundInput, bind: Binding) -> None:
    """优先走 `release_key` 无前置 focus/stop 校验松键，避免失焦或停止时跳过松键；无该方法时回退 `_up`。"""
    release_key = getattr(adapter, "release_key", None)
    code = getattr(bind, "code", None)
    if getattr(bind, "kind", "") == "key" and code is not None and callable(release_key):
        release_key(code)
        return
    adapter._up(bind)


def _ahead_corridor_water_ratio(ocean_mask: np.ndarray | None) -> float:
    """计算角色正前方行走走廊（相对 1280×720 的 `x=540..740, y=230..410`）内深海占比。"""
    if ocean_mask is None or getattr(ocean_mask, "ndim", 0) < 2 or ocean_mask.size == 0:
        return 0.0
    h, w = ocean_mask.shape[:2]
    y0, y1 = int(round(h * 230.0 / 720.0)), int(round(h * 410.0 / 720.0))
    x0, x1 = int(round(w * 540.0 / 1280.0)), int(round(w * 740.0 / 1280.0))
    if y1 <= y0 or x1 <= x0:
        return 0.0
    return float(np.mean(ocean_mask[y0:y1, x0:x1] > 0))


def _curved_forward_progress_px(dy_px: float, dx_px: float, angle_deg: float) -> float:
    """按视角旋转半角还原弧线前行的真实前向位移，避免沿弯岸顺畅走弧线被误判为原地停滞。

    - 沿弯岸平滑转弯时，旧地面点会随视角旋转落到斜后方（`dy` 缩短而 `dx` 增大），沿半角投影可
      精确还原弧弦前向位移；
    - 顶着直墙斜滑或原地打转时，`angle_deg ≈ 0`（退化为纯 `dy_px`）或 `(dx, dy) ≈ (0, 0)`，
      保持对卡墙与原地摆动的原有灵敏度。
    """
    half_rad = math.radians(float(angle_deg)) * 0.5
    return float(dy_px) * math.cos(half_rad) - float(dx_px) * math.sin(half_rad)


def _ahead_horizon_ocean_ratio(ocean_mask: np.ndarray | None) -> float:
    """计算画面顶部远海带（`y=0..30%, x=12%..88%`）内海面占比。

    在宽沙滩上若角色面朝大海站在干沙后方，巡逻中段可能完全看不到深海，但画面顶部仍清晰
    可见一条海面；据此可直接前迈贴回水线，而非先横向大角度乱转把海转出视野。
    """
    if ocean_mask is None or getattr(ocean_mask, "ndim", 0) < 2 or ocean_mask.size == 0:
        return 0.0
    h, w = ocean_mask.shape[:2]
    y1 = int(round(h * 0.30))
    x0, x1 = int(round(w * 0.12)), int(round(w * 0.88))
    if y1 <= 0 or x1 <= x0:
        return 0.0
    return float(np.mean(ocean_mask[:y1, x0:x1] > 0))


def _safe_is_sprinting(frame: np.ndarray | None) -> bool:
    """复用 `beacon_nav._is_sprinting`，补齐空帧/小图尺寸边界保护。"""
    if frame is None or getattr(frame, "ndim", 0) != 3 or getattr(frame, "size", 0) == 0:
        return False
    from navigation.beacon_nav import SPRINT_GLOW_ROI, _is_sprinting

    rx, ry, rw, rh = SPRINT_GLOW_ROI
    if frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
        return False
    return bool(_is_sprinting(frame))


_VALID_PATROL_PROFILES = ("contour_2d", "contour_2d_walk", "current", "no_sprint", "v0118", "v0117")


def _normalize_patrol_profile(value: object) -> str:
    raw = str(value or "contour_2d").strip().lower()
    return raw if raw in _VALID_PATROL_PROFILES else "contour_2d"


def _should_patrol_sprint(
    *,
    walking: bool,
    err_x: float | None,
    ocean_ratio: float,
    front_ocean_ratio: float = 0.0,
    ahead_corridor_ratio: float | None = None,
    has_fish_candidate: bool = False,
    fish_confirm_streak: int = 0,
    pier_seen_ticks: int = 0,
    turn_in_place: bool = False,
    stall_ticks: int = 0,
    currently_sprinting: bool = False,
    straight_patrol_ticks: int = 3,
) -> bool:
    """判定海钓巡逻当前帧是否应开启无体力奔跑（直道收紧 `95 / 125 px` + 连续直道确认，弯道/正前方脚前深水提前降速）。"""
    if (
        (not walking)
        or has_fish_candidate
        or fish_confirm_streak > 0
        or pier_seen_ticks > 0
        or turn_in_place
        or stall_ticks > 0
    ):
        return False
    min_ocean = 0.14 if currently_sprinting else 0.18
    if float(ocean_ratio) < min_ocean:
        return False
    if ahead_corridor_ratio is not None:
        max_corridor = 0.28 if currently_sprinting else 0.18
        if float(ahead_corridor_ratio) >= max_corridor:
            return False
    else:
        max_front = 0.35 if currently_sprinting else 0.25
        if float(front_ocean_ratio) >= max_front:
            return False
    if (not currently_sprinting) and int(straight_patrol_ticks) < 3:
        return False
    if err_x is None:
        return True
    err_limit = 125.0 if currently_sprinting else 95.0
    return abs(float(err_x)) <= err_limit


def _patrol_steer_step(
    ocean_side: str,
    err_x: float,
    last_err_x: float,
) -> tuple[bool, bool, int]:
    """计算海岸巡逻转向动作：`(need_pivot, turning_seaward, dx)`。

    - 海岸线向海侧急弯拉远（`seaward_err > 165 px`）时提前停步原地转向海侧，防止继续前冲脱岸；
    - 持续同向过弯（`abs(err_x) >= 95 px` 且无来回摆动）时提高转向增益，显著收小弯道外摆弧度。
    """
    err = float(err_x)
    prev = float(last_err_x)
    seaward_err = -err if ocean_side == "left" else err
    turning_seaward = seaward_err > 165.0
    if turning_seaward or abs(err) > 215.0:
        dx = int(max(-260, min(260, round(err * 0.50))))
        return (True, turning_seaward, dx)
    if abs(err) <= 38.0:
        return (False, False, 0)
    if prev * err < 0.0 and abs(prev) < 180.0:
        gain = 0.20
        cap = 145
    elif abs(err) >= 95.0 and prev * err > 0.0:
        gain = 0.42
        cap = 165
    else:
        gain = 0.28
        cap = 145
    dx = int(max(-cap, min(cap, round(err * gain))))
    return (False, False, dx if abs(dx) >= 12 else 0)


def _contour_2d_steer_step(
    ocean_side: str,
    bearing_deg: float,
    last_bearing_deg: float,
) -> tuple[bool, bool, int]:
    """2D 等高线纯追踪转向律：返回 `(need_pivot, turning_seaward, dx)`。

    - 航向偏角 `|bearing| > 55°`（90° 内凹湾、急转尖峰或刚贴岸大角度回正）时原地平滑转向；
    - 常规及中急弯道（`<= 55°`）保持步行按真实几何夹角比例转向，持续同向过弯自动提升增益收紧贴岸半径。
    """
    b = float(bearing_deg)
    prev = float(last_bearing_deg)
    turning_seaward = (ocean_side == "left" and b < -55.0) or (ocean_side == "right" and b > 55.0)
    if abs(b) > 55.0:
        dx = int(max(-260, min(260, round(b * 4.5))))
        return (True, turning_seaward, dx)
    if abs(b) <= 5.5:
        return (False, False, 0)
    if prev * b < 0.0 and abs(prev) < 35.0:
        gain = 2.0
        cap = 155
    elif abs(b) >= 16.0 and prev * b > 0.0:
        gain = 3.6
        cap = 195
    else:
        gain = 2.6
        cap = 155
    dx = int(max(-cap, min(cap, round(b * gain))))
    return (False, False, dx if abs(dx) >= 12 else 0)


_INLAND_NUDGE_COOLDOWN_S: float = 20.0
_INLAND_NUDGE_MIN_OCEAN_RATIO: float = 0.12
_CONTOUR_2D_NUDGE_MIN_OCEAN_RATIO: float = 0.14
_CONTOUR_2D_LAND_DEADEND_DIST_PX: float = 95.0
_PIER_RETURN_CLEAR_FOOT_MARGIN_PX: float = 40.0


def _is_pier_in_side_front(
    pier_state,
    *,
    player_feet_y: float = 420.0,
) -> bool:
    """判定木码头是否仍位于角色侧前方区域（尚未完全甩到身后，不可立即向海收拢）。"""
    if pier_state is None or int(getattr(pier_state, "total_px", 0)) < 3500:
        return False
    if bool(getattr(pier_state, "blocking_center", False)):
        return True
    if int(getattr(pier_state, "ahead_px", 0)) >= 4000:
        return True
    side_front_px = getattr(pier_state, "side_front_px", None)
    if side_front_px is not None and int(side_front_px) < 2000:
        return False
    top_y = getattr(pier_state, "pier_top_y", None)
    return top_y is not None and float(top_y) < float(player_feet_y) + _PIER_RETURN_CLEAR_FOOT_MARGIN_PX


def _ocean_scan_ratio(
    frame: np.ndarray | None,
    ocean_mask: np.ndarray | None,
    *,
    exclude_top_frac: float = 0.0,
    filter_sky: bool = False,
) -> float:
    """计算原地扫海时的有效海面占比（微抬头远望时剔除顶部区域与高亮度浅天蓝，防止把天空误判为海面）。"""
    if ocean_mask is None or getattr(ocean_mask, "size", 0) == 0 or getattr(ocean_mask, "ndim", 0) < 2:
        return 0.0
    oh, ow = int(ocean_mask.shape[0]), int(ocean_mask.shape[1])
    frac = max(0.0, min(0.95, float(exclude_top_frac)))
    y0 = int(round(oh * frac)) if frac > 0.0 else 0
    band = ocean_mask[y0:, :] > 0
    if band.size == 0:
        return 0.0
    if filter_sky and frame is not None and getattr(frame, "ndim", 0) == 3 and frame.shape[2] >= 3:
        fy0 = int(round(int(frame.shape[0]) * frac)) if frac > 0.0 else 0
        bgr_band = frame[fy0:, :]
        if bgr_band.size > 0:
            if bgr_band.shape[:2] != band.shape:
                bgr_band = cv2.resize(bgr_band, (ow, band.shape[0]), interpolation=cv2.INTER_NEAREST)
            hsv_band = cv2.cvtColor(bgr_band, cv2.COLOR_BGR2HSV)
            sky_like = (
                (hsv_band[:, :, 0] >= 92)
                & (hsv_band[:, :, 0] <= 122)
                & (hsv_band[:, :, 1] <= 115)
                & (hsv_band[:, :, 2] >= 210)
            )
            band = band & (~sky_like)
    return float(np.mean(band))


def _rewind_scan_steps(best_step: int, total_steps: int) -> int:
    """整圈扫描结束后，返回从末尾回退到 `best_step` 所需的精确反向步数（不依赖 DPI/每度像素数）。"""
    n = max(1, int(total_steps))
    clamped = max(1, min(n, int(best_step)))
    return n - clamped


def _pier_return_shoreline_reacquired(
    coast,
    ocean_side: str,
    *,
    pier_in_side_front: bool,
    pier_total_px: int,
    lane_tol_px: float = 65.0,
) -> bool:
    """判定绕码头归岸段是否已回到可交回海岸巡逻的岸线位置。

    在晴天浅水透明区，深海分割掩码边界可能位于白浪线外侧 200~300 px，导致角色脚已贴浪时
    `steer_err_x` 仍大于 `lane_tol_px`。当木码头已彻底离开视野（`pier_total_px < 3500`）
    且深海占比已达 `>= 0.18` 时直接交回正常跟岸巡逻，避免继续顶着海边空气墙斜走。
    """
    if pier_in_side_front:
        return False
    if float(coast.front_ocean_ratio) >= 0.28:
        return True
    on_lane = (
        coast.steer_err_x is not None
        and (
            (ocean_side == "left" and float(coast.steer_err_x) >= -float(lane_tol_px))
            or (ocean_side == "right" and float(coast.steer_err_x) <= float(lane_tol_px))
        )
    )
    if float(coast.ocean_ratio) >= 0.14 and on_lane:
        return True
    return int(pier_total_px) < 3500 and float(coast.ocean_ratio) >= 0.18


def _select_inland_nudge_budget(
    *,
    use_contour_2d: bool,
    quick_stall_streak: int,
    ocean_ratio: float,
    walk_time: float,
    last_inland_nudge_walk: float,
    ahead_corridor_ratio: float,
    player_ocean_dist_px: float | None = None,
    cooldown_s: float = _INLAND_NUDGE_COOLDOWN_S,
) -> tuple[int, float]:
    """决定卡阻后是否允许内陆轻绕及其最大阶数与保海下限 `(max_stages, min_ocean_ratio)`。

    返回 `max_stages == 0` 表示直接跳过内陆轻绕、立刻触发平滑掉头：
    - 已有连续卡阻（`quick_stall_streak != 0`）或距上次轻绕不足 `20s` 步行时间时，
      不再原地反复轻绕，直接掉头（根治 2 级星球尽头反复轻绕死循环）；
    - 在 2D 等高线模式下，若前方走廊为陆地障碍（非浅滩尖角，且角色已离水线较远 `>= 95px`），
      直接判定为尽头崖壁/大块陆地障碍并掉头；即便贴水线轻碰也仅允许 1 阶轻绕并收紧保海护栏（`0.14`），
      绝不进入 2/3 阶深层内陆绕行。
    """
    if quick_stall_streak != 0 or (float(walk_time) - float(last_inland_nudge_walk)) < float(cooldown_s):
        return (0, _INLAND_NUDGE_MIN_OCEAN_RATIO)
    if use_contour_2d:
        if float(ocean_ratio) < _CONTOUR_2D_NUDGE_MIN_OCEAN_RATIO:
            return (0, _CONTOUR_2D_NUDGE_MIN_OCEAN_RATIO)
        solid_land_barrier = (
            float(ahead_corridor_ratio) < 0.15
            and player_ocean_dist_px is not None
            and float(player_ocean_dist_px) >= _CONTOUR_2D_LAND_DEADEND_DIST_PX
        )
        if solid_land_barrier:
            return (0, _CONTOUR_2D_NUDGE_MIN_OCEAN_RATIO)
        return (1, _CONTOUR_2D_NUDGE_MIN_OCEAN_RATIO)
    if float(ocean_ratio) < 0.10:
        return (0, _INLAND_NUDGE_MIN_OCEAN_RATIO)
    return (3, _INLAND_NUDGE_MIN_OCEAN_RATIO)


def _should_contour_2d_sprint(
    *,
    walking: bool,
    plan: Contour2DPlan | None,
    ocean_ratio: float,
    ahead_corridor_ratio: float = 0.0,
    has_fish_candidate: bool = False,
    fish_confirm_streak: int = 0,
    turn_in_place: bool = False,
    stall_ticks: int = 0,
    currently_sprinting: bool = False,
    straight_patrol_ticks: int = 5,
) -> bool:
    """2D 等高线模式智能奔跑控速：结合 280px 远处弯道前瞻角提前减速，仅在确认拉直的开阔岸道提速。"""
    if (
        (not walking)
        or plan is None
        or has_fish_candidate
        or fish_confirm_streak > 0
        or turn_in_place
        or stall_ticks > 0
    ):
        return False
    min_ocean = 0.14 if currently_sprinting else 0.18
    max_corridor = 0.28 if currently_sprinting else 0.18
    if float(ocean_ratio) < min_ocean or float(ahead_corridor_ratio) >= max_corridor:
        return False
    max_dist = 150.0 if currently_sprinting else 110.0
    if float(plan.dist_to_lane_px) > max_dist:
        return False
    max_bearing = 18.0 if currently_sprinting else 12.0
    max_preview = 25.0 if currently_sprinting else 18.0
    if abs(float(plan.bearing_deg)) > max_bearing or abs(float(plan.preview_bearing_deg)) > max_preview:
        return False
    if (not currently_sprinting) and int(straight_patrol_ticks) < 5:
        return False
    return True


def _apply_concave_bay_steering(
    ocean_side: str,
    err_x: float,
    *,
    front_ocean_ratio: float,
    ahead_x: float | None = None,
    side_x: float | None = None,
    ahead_corridor_ratio: float | None = None,
) -> float:
    """仅当脚前直行走廊真正被 90° 内凹深水挡死时原地向内陆过弯；常规斜对海面贴边保持流畅步行蹭边。"""
    inland_sign = 1.0 if ocean_side == "left" else -1.0
    inward_bend = 0.0
    if ahead_x is not None and side_x is not None:
        inward_bend = (float(ahead_x) - float(side_x)) * inland_sign
    fr = float(front_ocean_ratio)
    if ahead_corridor_ratio is not None:
        cor = float(ahead_corridor_ratio)
        if (cor >= 0.45 and fr >= 0.58) or (cor >= 0.35 and fr >= 0.58 and inward_bend >= 240.0):
            if err_x * inland_sign < 230.0:
                return inland_sign * max(abs(err_x), 230.0)
    elif fr >= 0.58 and inward_bend >= 240.0:
        if err_x * inland_sign < 230.0:
            return inland_sign * max(abs(err_x), 230.0)
    if fr >= 0.68 and err_x * inland_sign < 145.0:
        # 与 v0.1.17 一致：远海铺满视野顶端时仅柔和向内陆轻偏（165px < 215px，保持步行不中断），
        # 允许角色维持约 15-18° 斜角紧贴水线蹭边过弯。
        return inland_sign * max(abs(err_x), 165.0)
    return err_x


def _ensure_patrol_sprint(
    runtime: Runtime,
    adapter: ForegroundInput,
    frame: np.ndarray | None,
    *,
    now: float,
    last_toggle_at: float,
    want_sprint: bool,
    min_interval_s: float = 1.8,
    stop_debounce_s: float = 0.40,
    last_stop_at: float | None = None,
    hold_s: float = 0.04,
    is_sprinting_fn=None,
    sleep_fn=None,
) -> float:
    """按右下角金色冲刺光晕切换奔跑/步行。

    为什么 `min_interval_s`（1.8s）仅限制 `want_sprint=True`：
    若刹车（`want_sprint=False`）也受 1.8s 冷却阻塞，刚加速后紧接着遇鱼、码头、急弯、卡阻或丢海时
    停跑命令会被静默跳过；刹车仅保留独立 `stop_debounce_s`（0.40s）防抖，避免光晕渐隐期间二次按 Shift 反相开跑。
    """
    if getattr(runtime, "stopped", False) or frame is None:
        return last_toggle_at
    if want_sprint:
        if (now - last_toggle_at) < min_interval_s:
            return last_toggle_at
    else:
        stop_ref = last_toggle_at if last_stop_at is None else last_stop_at
        if (now - stop_ref) < stop_debounce_s:
            return last_toggle_at

    fg_fn = getattr(adapter, "foreground", None)
    if not callable(fg_fn) or not fg_fn():
        return last_toggle_at
    chk_fn = _safe_is_sprinting if is_sprinting_fn is None else is_sprinting_fn
    if bool(chk_fn(frame)) == bool(want_sprint):
        return last_toggle_at

    sprint_b = (getattr(adapter, "bindings", {}) or {}).get("sprint")
    use_binding = sprint_b is not None and getattr(sprint_b, "kind", "") == "key"
    vk = int(getattr(sprint_b, "code", _VK_LSHIFT)) if use_binding else _VK_LSHIFT

    log_fn = getattr(runtime, "log", None)
    action_cn = "开启" if want_sprint else "退出"
    bind = sprint_b if use_binding else _LSHIFT_BINDING
    sleeper = wall_time.sleep if sleep_fn is None else sleep_fn
    adapter._down(bind)
    try:
        sleeper(hold_s)
    finally:
        _safe_release_binding(adapter, bind)
    if callable(log_fn):
        log_fn(f"海岸巡逻自动{action_cn}奔跑（vk={vk}，前台）。", detail=True)
    return now


class _PatrolSprintSync:
    """带「同帧对象引用去重」的巡逻奔跑/刹车同步器，防止静态旧图跨耗时操作二次按 Shift 反相开跑。"""

    def __init__(self, runtime: Runtime, adapter: ForegroundInput) -> None:
        self._runtime = runtime
        self._adapter = adapter
        self.last_toggle_at: float = -999.0
        self.last_stop_at: float = -999.0
        # 直接持有上次触发按键的帧对象引用并用 `is` 比较（绝不用 id()，防止 numpy 释放后地址复用）。
        self.last_toggled_frame: np.ndarray | None = None

    def sync(
        self,
        cur_frame: np.ndarray | None,
        cur_now: float,
        *,
        want: bool,
        is_sprinting_fn=None,
        sleep_fn=None,
    ) -> bool:
        if cur_frame is None or cur_frame is self.last_toggled_frame:
            return False
        nxt = _ensure_patrol_sprint(
            self._runtime,
            self._adapter,
            cur_frame,
            now=cur_now,
            last_toggle_at=self.last_toggle_at,
            last_stop_at=self.last_stop_at,
            want_sprint=want,
            is_sprinting_fn=is_sprinting_fn,
            sleep_fn=sleep_fn,
        )
        if nxt != self.last_toggle_at:
            self.last_toggle_at = nxt
            self.last_toggled_frame = cur_frame
            if not want:
                self.last_stop_at = nxt
            return True
        return False

    def brake_live(self, cur_now: float, *, is_sprinting_fn=None, sleep_fn=None) -> bool:
        """重新抓取实时画面并按需刹车，避免复用绕行/钓鱼前的过期旧截图。"""
        if getattr(self._runtime, "stopped", False):
            return False
        fresh = self._runtime.capture()
        return self.sync(fresh, cur_now, want=False, is_sprinting_fn=is_sprinting_fn, sleep_fn=sleep_fn)


@agent_action("maapetit.coastal_fishing")
class CoastalFishingAction(CustomAction):
    """Autonomous top-down coastal patrol fishing loop for 《星布谷地》."""

    @staticmethod
    def _is_zero_hunger(food_vision: FoodVision, frame) -> bool:
        if not food_vision.ready:
            return False
        st = food_vision.inspect(frame)
        return st.hud_visible and st.hunger_zero

    def _record_catch_info(
        self,
        runtime: Runtime,
        counts: Counter[str],
        *,
        dialogue_frame=None,
        toast_frames=(),
        live_fallback: bool = True,
    ):
        info = recognize_catch_info(
            runtime,
            dialogue_frame=dialogue_frame,
            toast_frames=toast_frames,
            live_fallback=live_fallback,
        )
        if info.name:
            counts[info.name] += 1
        return info

    def _record_catch_ocr(
        self,
        runtime: Runtime,
        counts: Counter[str],
        *,
        dialogue_frame=None,
        toast_frames=(),
        live_fallback: bool = True,
    ) -> str | None:
        return self._record_catch_info(
            runtime,
            counts,
            dialogue_frame=dialogue_frame,
            toast_frames=toast_frames,
            live_fallback=live_fallback,
        ).name

    def _ensure_stamina(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        food_vision: FoodVision,
        frame,
        *,
        auto_eat: bool,
        fishing_vision: FishingVision | None = None,
        dialogue_detector=None,
    ) -> tuple[bool, int, object]:
        """Ensure character is not at 0 hunger before continuing.

        Returns `(can_continue, eats_added, latest_frame)`.
        """
        self._last_ensure_stamina_released = False
        if not food_vision.ready:
            return (True, 0, frame)
        food_st = food_vision.inspect(frame)
        if not (food_st.hud_visible and food_st.hunger_zero):
            return (True, 0, frame)

        adapter.release()
        self._last_ensure_stamina_released = True
        if not auto_eat:
            runtime.log("检测到饥饿值为 0 且未开启自动吃食物，海岸巡逻钓鱼安全停止。")
            return (False, 0, frame)
        if not food_st.food_configured:
            runtime.log("检测到饥饿值为 0，但快捷栏未配置食物，海岸巡逻钓鱼安全停止。")
            return (False, 0, frame)

        ate_ok, eaten_now, latest = perform_safe_eat(
            runtime,
            food_vision,
            frame,
            max_attempts=MAX_EAT_ATTEMPTS,
            idle_hud_ready_fn=make_idle_hud_ready_fn(fishing_vision),
            pre_eat_ready_fn=make_pre_eat_ready_fn(fishing_vision, dialogue_detector=dialogue_detector),
            pre_eat_settle_s=0.12,
        )
        if ate_ok:
            if eaten_now > 0:
                runtime.log("检测到饥饿值为 0，已自动按 Z 补充食物。", detail=True)
            return (True, eaten_now, latest)
        runtime.log("连续 2 次按 Z 后饥饿值仍为 0（餐食已耗尽或处于冷却），海岸巡逻钓鱼安全停止。")
        return (False, 0, latest)

    def _try_fallback_eat(
        self,
        runtime: Runtime,
        food_vision: FoodVision,
        ref_frame,
        *,
        auto_eat: bool,
        exhausted_recoveries: int,
        reason: str,
        fishing_vision: FishingVision | None = None,
        adapter: ForegroundInput | None = None,
        dialogue_detector=None,
    ) -> tuple[bool, bool, int]:
        if adapter is not None:
            adapter.release()
        if not auto_eat or exhausted_recoveries >= MAX_EAT_ATTEMPTS:
            runtime.log(f"{reason}，海岸巡逻钓鱼安全停止。")
            return (False, False, exhausted_recoveries)
        st_now = food_vision.inspect(ref_frame) if (food_vision.ready and ref_frame is not None) else None
        if st_now is not None and st_now.hud_visible and not st_now.food_configured:
            runtime.log("检测到角色没有力气且快捷栏未配置食物，海岸巡逻钓鱼安全停止。")
            return (False, False, exhausted_recoveries)
        ref_frame = retract_if_line_still_active(
            runtime, adapter, fishing_vision, ref_frame, retract_fn=retract_cast_and_wait
        )
        if runtime.stopped:
            return (False, False, exhausted_recoveries)
        next_recoveries = exhausted_recoveries + 1
        toast_chk = (
            (lambda f: runtime.find_text(NO_STAMINA_KEYWORDS, roi=CENTER_TOAST_ROI, frame=f, ignore_case=True) is not None)
            if callable(getattr(runtime, "find_text", None))
            else None
        )
        recovered, eaten, _ = perform_safe_eat(
            runtime,
            food_vision,
            ref_frame,
            max_attempts=1,
            stamina_toast_active_fn=toast_chk,
            idle_hud_ready_fn=make_idle_hud_ready_fn(fishing_vision),
            pre_eat_ready_fn=make_pre_eat_ready_fn(fishing_vision, dialogue_detector=dialogue_detector),
            pre_eat_settle_s=0.12 if adapter is not None else 0.0,
        )
        if not recovered and not runtime.stopped:
            runtime.log("进食后未能确认体力恢复，海岸巡逻钓鱼安全停止。")
        return (recovered, eaten > 0, next_recoveries)

    @staticmethod
    def _dismiss_stuck_map_overlay(runtime: Runtime, frame: np.ndarray | None) -> bool:
        """Close an accidentally lingering `M` world map safely: press `M` first, click close only if OCR re-confirms."""
        if frame is None or not is_map_overlay_frame(frame):
            return False
        if not callable(getattr(runtime, "find_text", None)):
            return False
        from navigation.beacon_nav import MAP_CLOSE_PT, VK_M, _is_map_open

        if not _is_map_open(runtime, frame):
            return False
        runtime.log("检测到 M 地图意外滞留（OCR 二次确认），优先按 M 键关闭恢复巡逻。", detail=True)
        runtime.press_key(VK_M, post_delay=0.38)
        if not runtime.stopped:
            after_m = runtime.capture()
            if after_m is not None and _is_map_open(runtime, after_m):
                runtime.click(MAP_CLOSE_PT[0], MAP_CLOSE_PT[1], post_delay=0.32)
        return True

    def _pitch_to_top_down(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        *,
        steps: int = 12,
        dy_step: int = 240,
    ) -> None:
        """Push third-person camera pitch smoothly down to the maximum top-down angle."""
        adapter.check()
        for _ in range(steps):
            if runtime.stopped:
                return
            relative_camera(runtime.controller, 0, dy_step)
            runtime.sleep(0.03)
        runtime.sleep(0.12)

    @staticmethod
    def _is_reachable_fish(fish: FishShadow) -> bool:
        return 115.0 <= fish.cy <= COASTAL_FISH_MAX_Y and fish.dist_to_player <= 535.0

    def _verify_fish_multi_angle(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        ocean_side: str,
        candidate: FishShadow,
        *,
        target_quality: str = "all",
        tracker: CoastalAdaptiveTracker | None = None,
    ) -> tuple[FishShadow | None, int]:
        """Confirm a fish shadow from a shifted camera angle before committing to cast.

        Briefly yaws slightly toward the ocean (which shifts specular reflections and wave
        shadows differently from a real submerged fish silhouette), checks that a real
        fish shadow persists in open deep ocean, and returns `(verified_fish, yaw_applied)`.
        """
        adapter.check()
        # 1. Confirm after walking momentum settles.
        runtime.sleep(0.15)
        frame1 = runtime.capture()
        raw_f1 = detect_fish_shadows(frame1, max_y=COASTAL_FISH_MAX_Y, tracker=tracker)
        f1 = select_fish_shadows(
            [
                f
                for f in raw_f1
                if 125.0 <= f.cy <= COASTAL_FISH_MAX_Y and f.dist_to_player <= 520.0
            ],
            target_quality=target_quality,
        )
        first = match_fish_shadow(
            f1, (candidate.cx, candidate.cy), max_distance=95.0, is_gold=candidate.is_gold,
        )
        if first is None:
            return (None, 0)

        # 2. Shift viewing angle slightly toward the ocean side to confirm from a second angle.
        # Allow one brief re-capture (0.10s) if breaking surf momentarily hides the fish on frame2.
        yaw_dx = -65 if ocean_side == "left" else 65
        relative_camera(runtime.controller, yaw_dx, 0)
        for attempt in range(2):
            runtime.sleep(0.12 if attempt == 0 else 0.10)
            if runtime.stopped:
                return (None, yaw_dx)
            frame2 = runtime.capture()
            raw_f2 = detect_fish_shadows(frame2, max_y=COASTAL_FISH_MAX_Y, tracker=tracker)
            f2 = select_fish_shadows(
                [
                    f
                    for f in raw_f2
                    if self._is_reachable_fish(f)
                ],
                target_quality=target_quality,
            )
            verified = match_fish_shadow(
                f2, (first.cx, first.cy), max_distance=150.0, is_gold=first.is_gold,
            )
            if verified is not None:
                return (verified, yaw_dx)

        # No fish confirmed at second angle -> restore original coastline yaw and keep patrolling.
        relative_camera(runtime.controller, -yaw_dx, 0)
        runtime.sleep(0.08)
        return (None, 0)

    def _finish_cast_and_reel(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        vision: FishingVision,
        detector: DialogueDetector,
        food_vision: FoodVision,
        *,
        bite_timeout: float,
        reel_timeout: float,
        record_harvest: bool,
        harvest_counts: Counter[str],
        cast_idx: int,
        drop_xy: tuple[int, int] | None = None,
        tracker: CoastalAdaptiveTracker | None = None,
        detect_reticle=None,
        duration_expired_fn=None,
        network_guard: NetworkReconnectGuard | None = None,
    ) -> tuple[str, np.ndarray | None]:
        """Confirm cast, wait for golden hook bite, reel in, and dismiss catch dialogue.

        The optional frame shows a stamina interruption or the scene after a completed retraction.
        """
        self._last_catch_info: tuple[str | None, str | None, tuple[int, int, int] | None] = (None, None, None)
        self._last_catch_radiant = False
        self._last_catch_new = False
        self._last_network_error = ""
        # 1. Confirm cast entered fishing state (bottom-right Tab disappears).
        cast_confirm_deadline = task_time.monotonic() + 2.2
        cast_confirmed = not vision.tool_tab_ready
        exhausted_toast = False
        check_frame = runtime.capture()
        while task_time.monotonic() < cast_confirm_deadline and not runtime.stopped:
            runtime.sleep(0.12)
            check_frame = runtime.capture()
            if vision.tool_tab_ready and not vision.is_tool_visible(check_frame):
                if runtime.find_text(NO_STAMINA_KEYWORDS, roi=CENTER_TOAST_ROI, frame=check_frame, ignore_case=True) is not None:
                    exhausted_toast = True
                else:
                    cast_confirmed = True
                break

        if runtime.stopped:
            return ("stopped", None)

        if not exhausted_toast and not cast_confirmed:
            check_frame = runtime.capture()
            if runtime.find_text(NO_STAMINA_KEYWORDS, roi=CENTER_TOAST_ROI, frame=check_frame, ignore_case=True) is not None:
                exhausted_toast = True

        if exhausted_toast:
            return ("stamina", check_frame)

        if not cast_confirmed:
            if runtime.find_text(REJECT_CAST_KEYWORDS, roi=CENTER_TOAST_ROI, frame=check_frame, ignore_case=True) is not None:
                runtime.log("本次抛竿提示距离水面过远，恢复巡逻。", detail=True)
            else:
                runtime.log(f"第 {cast_idx} 次抛竿未确认入水，恢复巡逻。", detail=True)
            runtime.sleep(0.45)
            return ("miss", None)

        # 2. Wait for golden hook bite icon (with early retract if target fish clearly swam away).
        bite_deadline = task_time.monotonic() + bite_timeout
        bite_start = task_time.monotonic()
        bite_hit: BiteHit | None = None
        early_dialogue = False
        cast_cancelled = False
        cancelled_by_stamina = False
        escaped_retract = False
        duration_expired_waiting = False
        tab_return_streak = 0
        no_nearby_fish_streak = 0
        occluded_hud_streak = 0
        last_escape_check_at = bite_start
        last_popup_check_at = bite_start
        last_net_check_at = bite_start
        frame = check_frame

        def _dismiss_overlay_for_net(img) -> bool:
            pop_res = dismiss_fishing_blocking_popup(runtime, img)
            return bool(pop_res[0] if isinstance(pop_res, tuple) else pop_res)

        while task_time.monotonic() < bite_deadline and not runtime.stopped:
            if duration_expired_fn is not None and duration_expired_fn():
                duration_expired_waiting = True
                break
            frame = runtime.capture()
            now_b = task_time.monotonic()
            if network_guard is not None and (now_b - last_net_check_at) >= 1.0:
                last_net_check_at = now_b
                net_res = network_guard.check_and_recover(
                    runtime,
                    frame,
                    fishing_vision=vision,
                    adapter=adapter,
                    require_visual_hint=True,
                    dismiss_overlay_fn=_dismiss_overlay_for_net,
                )
                if net_res.fatal:
                    self._last_network_error = net_res.message
                    return ("network_failed", None)
                if net_res.status == "stopped":
                    return ("stopped", None)
                if net_res.recovered:
                    return ("network_recovered", net_res.frame)
            hit = vision.detect_bite(frame)
            if hit is not None:
                bite_hit = hit
                break
            if detector.detect(frame) is not None:
                early_dialogue = True
                break
            if (now_b - last_popup_check_at) >= 1.2:
                last_popup_check_at = now_b
                friend_hit = has_fishing_social_popup(frame)
                rod_occluded = False
                if (
                    not friend_hit
                    and getattr(vision, "rod_action_ready", False)
                    and not is_idle_hud(vision, frame)
                    and not is_cast_line_active(vision, frame)
                ):
                    occluded_hud_streak += 1
                    rod_occluded = occluded_hud_streak >= 2
                else:
                    occluded_hud_streak = 0
                if friend_hit or rod_occluded:
                    pop_res = dismiss_fishing_blocking_popup(runtime, frame)
                    cleared, after_pop = pop_res if isinstance(pop_res, tuple) else (bool(pop_res), None)
                    if cleared:
                        tab_return_streak = 0
                        no_nearby_fish_streak = 0
                        occluded_hud_streak = 0
                        if after_pop is not None:
                            frame = after_pop
                        continue
            if vision.tool_tab_ready and (now_b - bite_start) >= 1.8:
                if vision.is_tool_visible(frame):
                    tab_return_streak += 1
                    if tab_return_streak >= 3:
                        if network_guard is not None:
                            tab_net = network_guard.check_and_recover(
                                runtime,
                                frame,
                                fishing_vision=vision,
                                adapter=adapter,
                                require_visual_hint=True,
                                dismiss_overlay_fn=_dismiss_overlay_for_net,
                            )
                            if tab_net.fatal:
                                self._last_network_error = tab_net.message
                                return ("network_failed", None)
                            if tab_net.status == "stopped":
                                return ("stopped", None)
                            if tab_net.recovered:
                                return ("network_recovered", tab_net.frame)
                        if (
                            getattr(vision, "rod_action_ready", False)
                            and callable(getattr(vision, "is_fishing_rod_equipped", None))
                            and not vision.is_fishing_rod_equipped(frame)
                        ):
                            pop_tab = dismiss_fishing_blocking_popup(runtime, frame)
                            cleared_tab = pop_tab[0] if isinstance(pop_tab, tuple) else bool(pop_tab)
                            if cleared_tab:
                                tab_return_streak = 0
                                occluded_hud_streak = 0
                                continue
                        cast_cancelled = True
                        if (
                            self._is_zero_hunger(food_vision, frame)
                            or runtime.find_text(NO_STAMINA_KEYWORDS, roi=CENTER_TOAST_ROI, frame=frame, ignore_case=True) is not None
                        ):
                            cancelled_by_stamina = True
                        break
                else:
                    tab_return_streak = 0

            # Real bites on hooked fish arrive in ~4.5-7.5s. If >= 7.5s pass and no fish shadow
            # remains anywhere near the bobber drop point for 3 checks, the fish swam away -> retract early.
            if drop_xy is not None and (now_b - bite_start) >= 7.5 and (now_b - last_escape_check_at) >= 0.45:
                last_escape_check_at = now_b
                dx0, dy0 = drop_xy
                ocean_b = (
                    segment_open_ocean(frame, tracker=tracker)
                    if tracker is not None
                    else segment_open_ocean(frame)
                )
                detected_b = detect_fish_shadows(
                    frame, ocean_mask=ocean_b, max_y=COASTAL_FISH_MAX_Y, tracker=tracker,
                )
                nearby = [
                    f
                    for f in detected_b
                    if ((f.cx - dx0) ** 2 + (f.cy - dy0) ** 2) ** 0.5 <= 185.0
                ]
                if not nearby:
                    no_nearby_fish_streak += 1
                    if no_nearby_fish_streak >= 3:
                        escaped_retract = True
                        break
                else:
                    no_nearby_fish_streak = 0
            runtime.sleep(0.06)

        if runtime.stopped:
            return ("stopped", None)

        if cast_cancelled:
            if duration_expired_waiting or (duration_expired_fn is not None and duration_expired_fn()):
                return ("duration_reached", None)
            return ("stamina", frame) if cancelled_by_stamina else ("miss", None)

        if duration_expired_waiting or (bite_hit is None and not early_dialogue and duration_expired_fn is not None and duration_expired_fn()):
            retract_cast_and_wait(runtime, adapter, vision)
            return ("duration_reached", None)

        if bite_hit is None and not early_dialogue:
            if escaped_retract:
                runtime.log(f"第 {cast_idx} 竿落点附近鱼影已游走，提前收竿重寻。", detail=True)
            else:
                runtime.log(f"第 {cast_idx} 竿等待 {bite_timeout:.0f}s 未咬钩，收竿重寻。", detail=True)
            outcome = "escaped" if escaped_retract else "miss"
            if retract_cast_and_wait(runtime, adapter, vision) and not runtime.stopped:
                idle_frame = runtime.capture()
                if is_idle_hud(vision, idle_frame):
                    return (outcome, idle_frame)
            return (outcome, None)

        # 3. Reel in with top-down red-line bounds.
        reel_outcome = "new_catch" if early_dialogue else "timeout"
        red_pauses = 0
        dialogue_catch_frame = frame if early_dialogue else None
        toast_catch_frames: tuple = ()
        reel_toast_detected = False
        if bite_hit is not None:
            runtime.log(
                f"第 {cast_idx} 竿检测到咬钩图标（scale={bite_hit.scale:.2f}），自动收线。",
                detail=True,
            )
            def _dismiss_reel_popup(img) -> bool:
                pop_res = dismiss_fishing_blocking_popup(runtime, img)
                return bool(pop_res[0] if isinstance(pop_res, tuple) else pop_res)

            def _check_reel_network(img):
                if network_guard is None:
                    return None
                net_res = network_guard.check_and_recover(
                    runtime,
                    img,
                    fishing_vision=vision,
                    adapter=adapter,
                    require_visual_hint=True,
                    dismiss_overlay_fn=_dismiss_overlay_for_net,
                )
                if net_res.fatal:
                    self._last_network_error = net_res.message
                    return "failed"
                if net_res.recovered:
                    return "recovered"
                if net_res.status == "stopped":
                    return "stopped"
                return None

            reel_result = run_reel_loop(
                adapter,
                vision,
                capture_frame=runtime.capture,
                sleep_fn=runtime.sleep,
                is_stopped=lambda: runtime.stopped,
                now_fn=task_time.monotonic,
                detect_dialogue=detector.detect,
                detect_reticle=detect_reticle,
                reel_timeout=reel_timeout,
                allow_background=False,
                red_line_bounds=COAST_RED_LINE_ROI,
                dismiss_blocking_popup=_dismiss_reel_popup,
                check_network_disconnect=_check_reel_network if network_guard is not None else None,
            )
            reel_outcome = reel_result.outcome
            red_pauses = reel_result.red_events
            if reel_result.dialogue_frame is not None:
                dialogue_catch_frame = reel_result.dialogue_frame
            toast_catch_frames = reel_result.catch_toast_frames
            reel_toast_detected = bool(getattr(reel_result, "toast_detected", False))

        if runtime.stopped or reel_outcome == "stopped":
            return ("stopped", None)
        if reel_outcome == "network_failed":
            return ("network_failed", None)
        if reel_outcome == "network_recovered":
            return ("network_recovered", None)

        # 4. Dismiss new-catch dialogue & record harvest name.
        if reel_outcome == "new_catch":
            catch_rarity, catch_badge_bgr = inspect_catch_toast_rarity(toast_catch_frames)
            catch_info = finish_catch_dialogue(
                runtime,
                vision,
                detector.detect,
                dialogue_frame=dialogue_catch_frame,
                toast_frames=toast_catch_frames,
                harvest_counts=harvest_counts if record_harvest else None,
            )
            if runtime.stopped:
                return ("stopped", None)
            caught_name, caught_radiant = catch_info.name, catch_info.is_radiant
            name_tag = f"「{caught_name}」" if caught_name else ""
            radiant_tag = "【焕彩】" if caught_radiant else ""
            runtime.log(
                f"第 {cast_idx} 竿触发新图鉴/渔获气泡{name_tag}{radiant_tag}（红线控线 {red_pauses} 次）。",
                detail=True,
            )
            self._last_catch_info = (caught_name, catch_rarity, catch_badge_bgr)
            self._last_catch_radiant = caught_radiant
            self._last_catch_new = True
            return ("caught", None)

        if reel_outcome == "caught":
            if is_line_snap_after_reel(runtime, toast_detected=reel_toast_detected):
                runtime.log(f"第 {cast_idx} 竿检测到断线/脱钩提示，不计入钓获条数。", detail=True)
                return ("miss", None)
            catch_rarity, catch_badge_bgr = inspect_catch_toast_rarity(toast_catch_frames)
            caught_name = None
            caught_radiant = False
            if record_harvest:
                if not toast_catch_frames:
                    runtime.sleep(0.25)
                catch_info = self._record_catch_info(
                    runtime,
                    harvest_counts,
                    toast_frames=toast_catch_frames,
                    live_fallback=not bool(toast_catch_frames),
                )
                caught_name = catch_info.name
                caught_radiant = catch_info.is_radiant
            self._last_catch_info = (caught_name, catch_rarity, catch_badge_bgr)
            self._last_catch_radiant = caught_radiant
            self._last_catch_new = False
            name_tag = f"（{caught_name}）" if caught_name else ""
            radiant_tag = "【焕彩】" if caught_radiant else ""
            runtime.log(f"第 {cast_idx} 竿成功收竿{name_tag}{radiant_tag}（红线控线 {red_pauses} 次）。", detail=True)
            return ("caught", None)

        runtime.log(f"第 {cast_idx} 竿收线未完成（{reel_outcome}），恢复巡逻。", detail=True)
        return ("miss", None)

    @staticmethod
    def _hold_keys_timed(
        adapter: ForegroundInput,
        key_names: tuple[str, ...],
        duration_s: float,
    ) -> None:
        """Hold one or more movement bindings simultaneously for `duration_s`, always releasing cleanly."""
        bindings = [b for name in key_names if (b := adapter.bindings.get(name)) is not None]
        if not bindings:
            return
        pressed = []
        try:
            for b in bindings:
                adapter._down(b)
                pressed.append(b)
            adapter.wait(duration_s, restore=False)
        finally:
            for b in reversed(pressed):
                adapter._up(b)

    @staticmethod
    def _unwind_yaw(runtime: Runtime, yaw_dx: int) -> None:
        """Undo an accumulated horizontal camera yaw in safe <=240px chunks."""
        rem = -int(yaw_dx)
        while rem != 0 and not runtime.stopped:
            step = max(-240, min(240, rem))
            relative_camera(runtime.controller, step, 0)
            rem -= step
            runtime.sleep(0.06)

    @staticmethod
    def _walk_guarded(
        runtime: Runtime,
        adapter: ForegroundInput,
        key_names: tuple[str, ...],
        max_duration_s: float,
        *,
        ocean_side: str | None = None,
        tracker: CoastalAdaptiveTracker | None = None,
        stop_on_ocean: bool = False,
        stop_on_front_ocean: bool = False,
        stop_on_shore_lane: bool = False,
        stop_on_pier: bool = False,
        desired_offset_px: float = 45.0,
        stop_if_ocean_lost: bool = False,
        min_ocean_ratio: float = 0.06,
        stall_confirm_ticks: int = 4,
        step_s: float = 0.12,
    ) -> str:
        """Hold movement keys up to `max_duration_s`, aborting early on obstacle stall or ocean boundary.

        Returns `"stopped" | "ocean" | "ocean_lost" | "stalled" | "done"`.
        """
        bindings = [b for name in key_names if (b := adapter.bindings.get(name)) is not None]
        if not bindings:
            return "done"
        max_steps = max(1, int(round(max_duration_s / max(0.05, step_s))))
        prev_f = runtime.capture()
        stall_ticks = 0
        pressed = []
        t0 = task_time.monotonic()
        try:
            for b in bindings:
                adapter._down(b)
                pressed.append(b)
            for step_i in range(max_steps):
                if runtime.stopped:
                    return "stopped"
                runtime.sleep(step_s)
                if runtime.stopped:
                    return "stopped"
                cur_f = runtime.capture()
                oc = None
                if stop_on_ocean or stop_on_front_ocean or stop_on_shore_lane or stop_on_pier:
                    oc, pier_m = segment_coastal_scene(cur_f, tracker=tracker)
                    oh, ow = oc.shape[:2]
                    front_corridor = oc[: int(oh * 0.58), int(ow * 0.25) : int(ow * 0.75)]
                    if stop_on_pier and pier_m is not None:
                        p_guard = analyze_pier_obstacle(pier_m)
                        if p_guard.near_feet_px >= 2500 or p_guard.blocking_center:
                            return "stalled"
                    if stop_on_front_ocean and _ahead_corridor_water_ratio(oc) >= 0.22:
                        return "ocean"
                    if stop_on_shore_lane and ocean_side in ("left", "right"):
                        steer_oc = extend_ocean_with_surf(cur_f, oc, pier_mask=pier_m)
                        coast_g = analyze_coastline(
                            cur_f,
                            ocean_side,
                            desired_offset_px=desired_offset_px,
                            ocean_mask=steer_oc,
                        )
                        on_lane = (
                            coast_g.steer_err_x is not None
                            and (
                                (ocean_side == "left" and coast_g.steer_err_x >= -85.0)
                                or (ocean_side == "right" and coast_g.steer_err_x <= 85.0)
                            )
                        )
                        if coast_g.ocean_ratio >= 0.14 and on_lane:
                            return "ocean"
                    if stop_on_ocean:
                        if ocean_side in ("left", "right"):
                            side_half = oc[:, : ow // 2] if ocean_side == "left" else oc[:, ow // 2 :]
                            if (
                                float(np.mean(side_half > 0)) >= 0.06
                                or float(np.mean(front_corridor > 0)) >= 0.06
                            ):
                                return "ocean"
                        elif float(np.mean(oc > 0)) >= 0.05:
                            return "ocean"
                if stop_if_ocean_lost:
                    if oc is None:
                        oc = (
                            segment_open_ocean(cur_f, tracker=tracker)
                            if tracker is not None
                            else segment_open_ocean(cur_f)
                        )
                    if float(np.mean(oc > 0)) < min_ocean_ratio:
                        return "ocean_lost"
                mot = coastal_scene_motion(prev_f, cur_f, ocean_side=ocean_side, ocean_mask=oc)
                prev_f = cur_f
                # Ignore the initial ~0.25s character turn-around animation (especially when
                # pressing backward/strafe) so smooth beaches never abort retreats prematurely.
                if step_i >= 2 and mot < 1.25:
                    stall_ticks += 1
                    if stall_ticks >= stall_confirm_ticks:
                        return "stalled"
                else:
                    stall_ticks = 0
                if (task_time.monotonic() - t0) >= max_duration_s:
                    break
        finally:
            for b in reversed(pressed):
                adapter._up(b)
        return "done"

    def _scan_360_in_place(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        *,
        scan_sign: int,
        fallback_side: str,
        raised: bool = False,
        tracker: CoastalAdaptiveTracker | None = None,
        segment_fn=None,
    ) -> tuple[str | None, bool, np.ndarray | None]:
        """原地 360° 视觉找海（支持俯视弱海边锁定与多级递增抬头远望扫海，适配不同鼠标 DPI 并过滤顶部天空）。"""
        # 18 × 280 = 5040 px 水平总行程：即使在较低鼠标 DPI（~14 px/deg）下也能完整扫满 360°，
        # 避免低 DPI 电脑只转 2/3 圈留下盲区；高 DPI 电脑见海即早停，未早停时按精确像素步数原路回退。
        total_steps = 18
        step_dx = 280
        immediate_min = 0.08 if raised else 0.05
        sliver_min = 0.015
        total_up_dy = 0
        restored_pitch = False
        best_step = 0
        best_ratio = 0.0
        best_frame = None
        best_oc = None
        locked_early = False

        def _seg(frame):
            if callable(segment_fn):
                res = segment_fn(frame)
                return res if isinstance(res, tuple) else (res, None)
            return segment_coastal_scene(frame, tracker=tracker)

        def _eff_ocean(frame, oc, pr):
            if frame is not None and getattr(frame, "ndim", 0) == 3 and oc.shape == frame.shape[:2]:
                return extend_ocean_with_surf(frame, oc, pier_mask=pr)
            return oc

        def _align_side_on_ocean(frame, ocean_mask) -> tuple[str, np.ndarray]:
            side = detect_ocean_side(frame, ocean_mask=ocean_mask)
            if side is not None:
                return (side, frame)
            # Ocean is centered directly ahead/behind: turn ~90 deg so deep water sits cleanly along our flank.
            for _ in range(3):
                if runtime.stopped:
                    return (fallback_side, frame)
                relative_camera(runtime.controller, -scan_sign * step_dx, 0)
                runtime.sleep(0.08)
            chk_f = runtime.capture()
            chk_oc, chk_pr = _seg(chk_f)
            chk_eff = _eff_ocean(chk_f, chk_oc, chk_pr)
            return (detect_ocean_side(chk_f, ocean_mask=chk_eff) or fallback_side, chk_f)

        def _restore_top_down_pitch() -> None:
            nonlocal restored_pitch
            if total_up_dy <= 0 or restored_pitch or runtime.stopped:
                return
            restore_steps = max(8, int(math.ceil((total_up_dy + 600) / 200.0)))
            self._pitch_to_top_down(runtime, adapter, steps=restore_steps, dy_step=200)
            restored_pitch = True

        try:
            # 俯视模式扫 1 级；抬头远望模式分 3 级递增抬头（-560 -> -1120 -> -1680 dy，并随已标定灵敏度自适应缩放），
            # 兼顾高 DPI（第 1 级即命中早停）与低 DPI（第 2/3 级抬到真正远望海平线视角），逐级提高顶部天空排除比例。
            if raised:
                px_per_deg = float(_tracker_px_per_deg_kwargs(tracker).get("px_per_deg", 8.0))
                pitch_scale = max(0.85, min(1.5, px_per_deg / 8.0))
                stage_up_dy = int(round(560.0 * pitch_scale))
                stage_specs = (
                    (stage_up_dy, 0.32),
                    (stage_up_dy, 0.40),
                    (stage_up_dy, 0.45),
                )
            else:
                stage_specs = ((0, 0.0),)

            found_direction = False
            for up_dy, exclude_top in stage_specs:
                if runtime.stopped:
                    return (None, False, None)
                rem_up = int(up_dy)
                while rem_up > 0:
                    if runtime.stopped:
                        return (None, False, None)
                    chunk = min(280, rem_up)
                    relative_camera(runtime.controller, 0, -chunk)
                    total_up_dy += chunk
                    rem_up -= chunk
                    runtime.sleep(0.05)

                best_step = 0
                best_ratio = 0.0
                best_frame = None
                best_oc = None
                locked_early = False

                for step_idx in range(1, total_steps + 1):
                    if runtime.stopped:
                        return (None, False, None)
                    relative_camera(runtime.controller, scan_sign * step_dx, 0)
                    runtime.sleep(0.07)
                    f = runtime.capture()
                    oc, pr = _seg(f)
                    eff_oc = _eff_ocean(f, oc, pr)
                    oc_r = _ocean_scan_ratio(
                        f,
                        eff_oc,
                        exclude_top_frac=exclude_top,
                        filter_sky=raised,
                    )
                    if oc_r > best_ratio:
                        best_ratio = oc_r
                        best_step = step_idx
                        best_frame = f
                        best_oc = eff_oc
                    if oc_r >= immediate_min:
                        locked_early = True
                        break

                if locked_early or (best_ratio >= sliver_min and best_frame is not None and best_oc is not None):
                    found_direction = True
                    break

            if not found_direction or best_frame is None or best_oc is None:
                return (None, False, None)

            if not locked_early:
                rewind_steps = _rewind_scan_steps(best_step, total_steps)
                for _ in range(rewind_steps):
                    if runtime.stopped:
                        return (None, False, None)
                    relative_camera(runtime.controller, -scan_sign * step_dx, 0)
                    runtime.sleep(0.04)

            if raised:
                if runtime.stopped:
                    return (None, False, None)
                _restore_top_down_pitch()
                if runtime.stopped:
                    return (None, False, None)
                self._walk_guarded(
                    runtime,
                    adapter,
                    ("forward",),
                    4.5,
                    ocean_side=None,
                    tracker=tracker,
                    stop_on_ocean=True,
                    stop_on_front_ocean=True,
                )
                if runtime.stopped:
                    return (None, False, None)
                f2 = runtime.capture()
                oc2, pr2 = _seg(f2)
                eff2 = _eff_ocean(f2, oc2, pr2)
                if _ocean_scan_ratio(f2, eff2) >= 0.05:
                    aligned_side, aligned_f = _align_side_on_ocean(f2, eff2)
                    return (aligned_side, True, aligned_f)
                return (None, False, None)

            if locked_early and best_ratio >= 0.14:
                aligned_side, aligned_f = _align_side_on_ocean(best_frame, best_oc)
                return (aligned_side, True, aligned_f)

            # Distant ocean sliver (or 5%~14% edge strip): walk straight toward it before
            # resuming patrol so we don't resume marooned inland.
            self._walk_guarded(
                runtime,
                adapter,
                ("forward",),
                2.2 if locked_early else 2.8,
                ocean_side=None,
                tracker=tracker,
                stop_on_ocean=not locked_early,
                stop_on_front_ocean=True,
            )
            if runtime.stopped:
                return (None, False, None)
            f2 = runtime.capture()
            oc2, pr2 = _seg(f2)
            eff2 = _eff_ocean(f2, oc2, pr2)
            if _ocean_scan_ratio(f2, eff2) >= 0.05:
                aligned_side, aligned_f = _align_side_on_ocean(f2, eff2)
                return (aligned_side, True, aligned_f)
            if locked_early:
                aligned_side, aligned_f = _align_side_on_ocean(best_frame, best_oc)
                return (aligned_side, True, aligned_f)
            return (None, False, None)
        finally:
            _restore_top_down_pitch()

    def _reacquire_lost_coast(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        last_ocean_side: str,
        *,
        desired_offset_px: float,
        tracker: CoastalAdaptiveTracker | None = None,
        player_name: str | None = None,
        allow_map_return: bool = True,
    ) -> tuple[str | None, bool]:
        """Recover when deep ocean completely leaves view (e.g., wide shoal or inland drift).

        1. First scans 360 deg in place (top-down peak-sliver + raised-horizon sweep with sky filter).
        2. If still not found, optionally queries M-map for direct outer-ocean bearing (no NPC tracking).
        3. Otherwise probes up to 4 bounded outward headings with motion-guarded walking and boulder
           sidestepping; returns `(None, False)` if all probes fail so patrol stops safely.
        """
        adapter.release()
        scan_sign = -1 if last_ocean_side == "left" else 1

        def _align_side_on_ocean(frame, ocean_mask) -> str:
            side = detect_ocean_side(frame, ocean_mask=ocean_mask)
            if side is not None:
                return side
            # Ocean is centered directly ahead/behind: turn ~90 deg away from last_ocean_side
            # so the deep water sits cleanly along our flank.
            for _ in range(3):
                if runtime.stopped:
                    return last_ocean_side
                relative_camera(runtime.controller, -scan_sign * 240, 0)
                runtime.sleep(0.08)
            chk_f = runtime.capture()
            chk_oc, _ = segment_coastal_scene(chk_f, tracker=tracker)
            return detect_ocean_side(chk_f, ocean_mask=chk_oc) or last_ocean_side

        # 1. Clean in-place 360-degree top-down camera scan first (with peak-sliver + surf lock).
        found_side, ok, _ = self._scan_360_in_place(
            runtime,
            adapter,
            scan_sign=scan_sign,
            fallback_side=last_ocean_side,
            raised=False,
            tracker=tracker,
        )
        if ok or runtime.stopped:
            return (found_side, ok)

        # 1.2. If top-down view sees zero ocean (drifted inland), gently pitch up to a mid-horizon
        #      3rd-person view (filtering out top/sky) and sweep 360 deg to spot distant coastline.
        found_side, ok, _ = self._scan_360_in_place(
            runtime,
            adapter,
            scan_sign=scan_sign,
            fallback_side=last_ocean_side,
            raised=True,
            tracker=tracker,
        )
        if ok or runtime.stopped:
            return (found_side, ok)

        # 1.5. 仅在巡逻中途确认过海岸（allow_map_return=True）且原地扫海无果时，复用大地图定位并追踪返海。
        if allow_map_return:
            cur_name = player_name if player_name is not None else getattr(self, "_cached_player_name", None)
            map_side, map_ok, updated_name = return_to_coast_via_map(
                runtime,
                adapter,
                player_name=cur_name,
                segment_fn=lambda f: segment_coastal_scene(f, tracker=tracker)[0],
                label="海岸巡逻自动钓鱼",
                **_tracker_px_per_deg_kwargs(tracker),
            )
            if updated_name:
                self._cached_player_name = updated_name
            if map_ok and map_side is not None:
                return (map_side, True)
            if runtime.stopped:
                return (None, False)

        # 2. Outward guarded escape probes (start toward last_ocean_side, then +90 deg each leg).
        for probe_idx in range(4):
            if runtime.stopped:
                return (None, False)
            # Rotate ~90 deg toward next candidate direction, watching for ocean on every yaw step.
            for _ in range(3):
                if runtime.stopped:
                    return (None, False)
                relative_camera(runtime.controller, scan_sign * 240, 0)
                runtime.sleep(0.08)
                f_turn = runtime.capture()
                oc_turn, _ = segment_coastal_scene(f_turn, tracker=tracker)
                if float(np.mean(oc_turn > 0)) >= 0.05:
                    self._pitch_to_top_down(runtime, adapter, steps=6, dy_step=220)
                    return (_align_side_on_ocean(f_turn, oc_turn), True)

            walk_res = self._walk_guarded(
                runtime,
                adapter,
                ("forward",),
                2.2,
                ocean_side=None,
                tracker=tracker,
                stop_on_ocean=True,
            )
            if walk_res == "stopped" or runtime.stopped:
                return (None, False)
            if walk_res == "ocean":
                f_hit = runtime.capture()
                oc_hit, _ = segment_coastal_scene(f_hit, tracker=tracker)
                self._pitch_to_top_down(runtime, adapter, steps=6, dy_step=220)
                return (_align_side_on_ocean(f_hit, oc_hit), True)
            if walk_res == "stalled":
                # Blocked by a boulder/tree/fence: immediately back off and sidestep around it.
                self._walk_guarded(
                    runtime,
                    adapter,
                    ("backward",),
                    0.55,
                    ocean_side=None,
                    tracker=tracker,
                )
                if runtime.stopped:
                    return (None, False)
                strafe_key = "right" if probe_idx % 2 == 0 else "left"
                strafe_res = self._walk_guarded(
                    runtime,
                    adapter,
                    (strafe_key,),
                    0.85,
                    ocean_side=None,
                    tracker=tracker,
                    stop_on_ocean=True,
                )
                if strafe_res == "stopped" or runtime.stopped:
                    return (None, False)
                if strafe_res == "ocean":
                    f_hit = runtime.capture()
                    oc_hit, _ = segment_coastal_scene(f_hit, tracker=tracker)
                    self._pitch_to_top_down(runtime, adapter, steps=6, dy_step=220)
                    return (_align_side_on_ocean(f_hit, oc_hit), True)

        return (None, False)

    def _backoff_before_smooth_turn(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        ocean_side: str,
        *,
        duration_s: float = _SMOOTH_TURN_BACKOFF_S,
        tracker: CoastalAdaptiveTracker | None = None,
    ) -> str:
        """平滑掉头前的带运动/停止守护短暂物理后退（长于 ~0.25s 转身动画），异常失焦时兜底安全松键。"""
        if runtime.stopped or duration_s <= 0.0:
            return "stopped" if runtime.stopped else "done"
        back_b = (getattr(adapter, "bindings", {}) or {}).get("backward")
        try:
            return self._walk_guarded(
                runtime,
                adapter,
                ("backward",),
                float(duration_s),
                ocean_side=ocean_side,
                tracker=tracker,
            )
        except BaseException:
            # _walk_guarded 内部 _up() 在失焦/停止时可能因 check() 抛错，此处走 release_key 防止卡键。
            if back_b is not None:
                release_key = getattr(adapter, "release_key", None)
                code = getattr(back_b, "code", None)
                if getattr(back_b, "kind", "") == "key" and code is not None and callable(release_key):
                    release_key(code)
            raise

    def _smooth_turn_around(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        old_ocean_side: str,
        *,
        desired_offset_px: float,
        tracker: CoastalAdaptiveTracker | None = None,
        close_to_rock: bool = False,
        label: str = "海岸尽头岩石",
        config: SmoothTurnConfig | None = None,
        step_sleep_s: float = 0.035,
    ) -> tuple[str, bool]:
        """基于 `SmoothTurnServo` 的 S-curve 平滑 180° 转镜掉头，返回 `(new_side, ok)`。

        - 观测与压俯角复核均接入 `extend_ocean_with_surf`，适配晴天宽白浪海滩；
        - 压俯角复核严格校验海面像素/占比、`has_ahead_coast`、`inland_ocean_ratio < cfg.max_inland_ocean_ratio`
          与 `ahead_water <= cfg.max_ahead_water`，任一不足时显式清空目标方向并判失败；
        - 任何失败路径在返回 `(old_ocean_side, False)` 前均先调 `_unwind_yaw(runtime, sent_yaw_dx)`
          回正已转出的累计水平视角（`_unwind_yaw` 内部自动取负 `rem = -int(yaw_dx)`），
          避免回退 `_do_turnaround` 时带着歪角继续倒退和再转 180°。
        """
        self._last_smooth_turn_net_yaw_dx = 0
        if old_ocean_side not in ("left", "right") or runtime.stopped:
            return (old_ocean_side, False)
        cfg = SmoothTurnConfig() if config is None else config
        servo = SmoothTurnServo(old_ocean_side, config=cfg, close_to_rock=bool(close_to_rock))
        t0 = task_time.monotonic()
        final_reason = ""
        locked = False
        final_side: str | None = None
        sent_yaw_dx = 0
        succeeded = False
        adapter.release()

        def _send_yaw(dx_val: int) -> None:
            nonlocal sent_yaw_dx
            if dx_val != 0:
                relative_camera(runtime.controller, int(dx_val), 0)
                sent_yaw_dx += int(dx_val)
                self._last_smooth_turn_net_yaw_dx = sent_yaw_dx

        try:
            for _ in range(64):
                if runtime.stopped:
                    return (old_ocean_side, False)
                if servo.stage == "backoff":
                    b_step = servo.step(now=task_time.monotonic())
                    if b_step.backoff_s > 0.0:
                        back_res = self._backoff_before_smooth_turn(
                            runtime,
                            adapter,
                            old_ocean_side,
                            duration_s=b_step.backoff_s,
                            tracker=tracker,
                        )
                        if back_res == "stopped" or runtime.stopped:
                            return (old_ocean_side, False)
                    continue

                if servo.stage == "rollback":
                    rb = servo.step(now=task_time.monotonic())
                    final_reason = rb.reason
                    if rb.action == "rollback" and rb.yaw_dx != 0:
                        _send_yaw(int(rb.yaw_dx))
                        runtime.sleep(step_sleep_s)
                        continue
                    if rb.action == "locked":
                        locked = True
                        final_side = rb.target_side or servo.new_side
                    break

                obs_side: str | None = None
                oc_px = 0
                ahead_w = 0.0
                inland_r = 0.0
                has_ahead = False
                err_x: float | None = None
                any_ahead: bool | None = None
                any_err: float | None = None

                if servo.progress_yaw_dx >= min(cfg.converge_start_dx, cfg.min_turn_dx):
                    cur_f = runtime.capture()
                    if cur_f is not None and getattr(cur_f, "ndim", 0) == 3 and cur_f.size > 0:
                        raw_oc, pier_m = segment_coastal_scene(cur_f, tracker=tracker)
                        oc = extend_ocean_with_surf(cur_f, raw_oc, pier_mask=pier_m)
                        oc_px = int(np.count_nonzero(oc))
                        ahead_w = _ahead_corridor_water_ratio(oc)
                        if oc_px >= cfg.min_ocean_px:
                            obs_side = detect_ocean_side(cur_f, ocean_mask=oc)
                        c_tgt = analyze_coastline(
                            cur_f, servo.new_side, desired_offset_px=desired_offset_px, ocean_mask=oc
                        )
                        has_ahead = bool(c_tgt.has_ahead_coast)
                        err_x = c_tgt.steer_err_x
                        inland_r = float(c_tgt.inland_ocean_ratio)
                        if obs_side in ("left", "right") and obs_side != servo.new_side:
                            c_any = analyze_coastline(
                                cur_f, obs_side, desired_offset_px=desired_offset_px, ocean_mask=oc
                            )
                            any_ahead = bool(c_any.has_ahead_coast)
                            any_err = c_any.steer_err_x

                st = servo.step(
                    now=task_time.monotonic(),
                    obs_side=obs_side,
                    oc_px=oc_px,
                    has_ahead_coast=has_ahead,
                    steer_err_x=err_x,
                    ahead_w=ahead_w,
                    inland_ocean_ratio=inland_r,
                    any_has_ahead_coast=any_ahead,
                    any_steer_err_x=any_err,
                )
                final_reason = st.reason
                if st.action in ("yaw", "rollback"):
                    if st.yaw_dx != 0:
                        _send_yaw(int(st.yaw_dx))
                    runtime.sleep(step_sleep_s)
                    continue
                if st.action == "locked":
                    locked = True
                    final_side = st.target_side or servo.new_side
                break

            if runtime.stopped or not locked or final_side != servo.new_side or final_side == old_ocean_side:
                if not runtime.stopped and sent_yaw_dx != 0:
                    runtime.log(
                        f"平滑掉头未锁定目标侧海面（reason={final_reason or 'unfinished'}，净转 {sent_yaw_dx:+d} dx），"
                        "先回正视角再回退常规掉头。",
                        detail=True,
                    )
                return (old_ocean_side, False)

            # 压回最俯视后严格复核海面像素/占比、前向岸线与前向走廊水比，防止面向深海或 90° 湾口误报成功。
            self._pitch_to_top_down(runtime, adapter, steps=2, dy_step=150)
            if runtime.stopped:
                return (old_ocean_side, False)
            post_side: str | None = None
            obs_chk: str | None = None
            post_ocean_px = 0
            post_ocean_ratio = 0.0
            post_has_ahead = False
            post_inland_ratio = 1.0
            post_ahead_water = 1.0
            chk_f = runtime.capture()
            if chk_f is not None and getattr(chk_f, "ndim", 0) == 3 and chk_f.size > 0:
                chk_raw, chk_pier = segment_coastal_scene(chk_f, tracker=tracker)
                chk_oc = extend_ocean_with_surf(chk_f, chk_raw, pier_mask=chk_pier)
                post_ocean_px = int(np.count_nonzero(chk_oc))
                post_ocean_ratio = float(post_ocean_px) / float(max(1, chk_oc.size))
                post_ahead_water = _ahead_corridor_water_ratio(chk_oc)
                if (
                    post_ocean_px >= cfg.min_ocean_px
                    and post_ocean_ratio >= float(cfg.min_verify_ocean_ratio)
                ):
                    obs_chk = detect_ocean_side(chk_f, ocean_mask=chk_oc)
                    if obs_chk == servo.new_side:
                        c_post = analyze_coastline(
                            chk_f,
                            servo.new_side,
                            desired_offset_px=desired_offset_px,
                            ocean_mask=chk_oc,
                        )
                        post_has_ahead = bool(c_post.has_ahead_coast)
                        post_inland_ratio = float(c_post.inland_ocean_ratio)
                        post_steer_err = c_post.steer_err_x
                        post_patrol_ratio = getattr(c_post, "ocean_ratio", None)
                        if (
                            post_has_ahead
                            and post_steer_err is not None
                            and abs(float(post_steer_err)) <= 215.0
                            and (post_patrol_ratio is None or float(post_patrol_ratio) >= 0.06)
                            and post_inland_ratio < float(cfg.max_inland_ocean_ratio)
                            and post_ahead_water <= float(cfg.max_ahead_water)
                        ):
                            post_side = obs_chk
            if post_side is None or post_side == old_ocean_side or post_side != servo.new_side:
                servo.invalidate_lock("post_pitch_verify_failed")
                final_side = None
                runtime.log(
                    f"平滑掉头压俯角复核未通过（post_side={post_side}，obs={obs_chk}，期望={servo.new_side}，"
                    f"海面 {post_ocean_px}px / {post_ocean_ratio * 100:.1f}%，"
                    f"前岸={post_has_ahead}，内陆海比={post_inland_ratio:.2f}，前廊水比={post_ahead_water:.2f}，"
                    f"净转 {sent_yaw_dx:+d} dx），先回正视角再交由常规掉头兜底。",
                    detail=True,
                )
                return (old_ocean_side, False)
            final_side = post_side
            succeeded = True
        finally:
            if (not succeeded) and (not runtime.stopped) and sent_yaw_dx != 0:
                self._unwind_yaw(runtime, sent_yaw_dx)
            adapter.release()

        elapsed_s = max(0.0, task_time.monotonic() - t0)
        side_cn = "右侧" if final_side == "right" else "左侧"
        mode_cn = "平滑回拉" if final_reason.startswith("rollback") else "闭环锁定"
        runtime.log(
            f"识别{label}，已平滑掉头沿反方向继续巡逻"
            f"（{mode_cn}:{final_reason}，海面位于{side_cn}，净转 {sent_yaw_dx:+d} dx / {servo.step_count} 步，耗时 {elapsed_s:.2f}s）。"
        )
        return (final_side, True)

    def _try_smooth_turn_with_streak(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        ocean_side: str,
        *,
        desired_offset_px: float,
        walk_time: float,
        last_turnaround_walk: float,
        quick_stall_streak: int,
        tracker: CoastalAdaptiveTracker | None = None,
        backoff_s: float = _SMOOTH_TURN_BACKOFF_S,
        label: str = "海岸尽头障碍",
        config: SmoothTurnConfig | None = None,
    ) -> tuple[str, str, int]:
        """按 9s 连续卡阻规则分流平滑掉头与常规升级脱困，返回 `(outcome, new_side, next_streak)`。

        当 `next_streak >= 1` 时直接返回 `"fallback"` 跳过平滑掉头，由调用方以已更新的连击阶数
        交回 `_do_turnaround`（避免二次递增）；首次卡阻（`next_streak == 0`）先执行带运动/停止守护
        的短暂物理后退，再执行平滑掉头（`close_to_rock=False` 防止重复后退）。
        """
        next_streak = _next_quick_stall_streak(walk_time, last_turnaround_walk, quick_stall_streak)
        if next_streak >= 1:
            runtime.log(
                f"9s 内连续卡阻（第 {next_streak} 阶），跳过平滑掉头并直接升级常规脱困。",
                detail=True,
            )
            return ("fallback", ocean_side, next_streak)
        if backoff_s > 0.0:
            back_res = self._backoff_before_smooth_turn(
                runtime,
                adapter,
                ocean_side,
                duration_s=backoff_s,
                tracker=tracker,
            )
            if back_res == "stopped" or runtime.stopped:
                return ("stopped", ocean_side, next_streak)
        new_side, smooth_ok = self._smooth_turn_around(
            runtime,
            adapter,
            ocean_side,
            desired_offset_px=desired_offset_px,
            tracker=tracker,
            close_to_rock=False,
            label=label,
            config=config,
        )
        if runtime.stopped:
            return ("stopped", ocean_side, next_streak)
        if smooth_ok:
            return ("smooth_turned", new_side, next_streak)
        return ("fallback", ocean_side, next_streak)

    def _bypass_pier_with_pose(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        ocean_side: str,
        init_pose: PierPose,
        pier_loc,
        *,
        desired_offset_px: float,
        tracker: CoastalAdaptiveTracker | None = None,
        init_vo_anchor=None,
    ) -> str:
        """Closed-loop 3-DOF Bird's-Eye SIFT waypoint bypass around a recognized wooden pier.

        Navigates fixed pier-world waypoints `(WP1 -> WP2 -> WP3)` projected into camera-relative
        WASD controls via `pier_world_delta_to_keys`, immune to white umbrella occlusion and
        screen bounding-box jumps. Uses hybrid Atlas + same-lighting live BEV visual odometry
        when supported by `pier_loc` so night/overcast/sunset mid-pier corridors stay locked
        without needing static keyframes for every meter and lighting. Once the player passes
        behind the ramp onto the final return leg (`WP3`) and the pier scrolls off the bottom
        of the screen, smoothly holds diagonal `forward + seaward` until the normal shoreline
        lane is re-acquired.

        Returns `"ok" | "blocked" | "lost" | "stopped"`.
        """
        fwd_b = adapter.bindings.get("forward")
        inland_key = "right" if ocean_side == "left" else "left"
        seaward_key = "left" if ocean_side == "left" else "right"
        inland_b = adapter.bindings.get(inland_key)
        seaward_b = adapter.bindings.get(seaward_key)
        if fwd_b is None or seaward_b is None:
            return "lost"

        wps = plan_pier_bypass_waypoints(ocean_side, init_pose)
        wp_idx = 0
        last_pose = init_pose
        vo_anchor = init_vo_anchor
        vo_hits = 0
        vo_frozen_ticks = 0
        stall_anchor_xy = (init_pose.x, init_pose.y)
        reached_inland_corridor = (not is_pose_on_pier_deck(init_pose)) and init_pose.x <= -28.0
        pose_miss_ticks = 0
        stall_ticks = 0
        last_mot = 0.0
        reacquired = False
        blocked = False
        lost_early = False
        held_set: set = set()
        last_valid_keys: set = set()
        prev_f = runtime.capture()
        t_start = task_time.monotonic()
        last_pose_at = t_start
        player_feet_y = 420.0
        use_tracked_vo = callable(getattr(pier_loc, "estimate_pose_tracked", None))

        def _set_keys(want: set) -> None:
            for b in list(held_set - want):
                adapter._up(b)
                held_set.remove(b)
            for b in list(want - held_set):
                adapter._down(b)
                held_set.add(b)

        runtime.log(
            f"码头 3-DOF 位姿锁定（x={init_pose.x:+.0f}, y={init_pose.y:+.0f}, "
            f"朝向={init_pose.yaw_deg:+.0f}°, 内点={init_pose.inliers}），按固定航点闭环绕行。",
            detail=True,
        )

        try:
            # Square skewed camera yaw gently toward shore-parallel (`0°` / `180°`) using the
            # measured 3-DOF pier yaw so `W + seaward` return is never fighting an inland tilt.
            yaw_scale_kw = _tracker_px_per_deg_kwargs(tracker)
            init_eff_yaw = init_pose.yaw_deg
            if init_pose.inliers >= 12:
                init_align_dx = pier_yaw_align_dx(ocean_side, init_pose.yaw_deg, **yaw_scale_kw)
                if init_align_dx != 0:
                    relative_camera(runtime.controller, init_align_dx, 0)
                    init_eff_yaw += init_align_dx / float(yaw_scale_kw.get("px_per_deg", 8.0))
                    # On heavily skewed entries (>= ~30° off shore-parallel, e.g. right after a
                    # curved-coast turnaround), take one brief extra pre-align step before walking
                    # so WASD starts with a near-square camera instead of crab-walking into the pier.
                    if abs(init_align_dx) >= 160 and not runtime.stopped:
                        runtime.sleep(0.06)
                        if not runtime.stopped:
                            second_dx = pier_yaw_align_dx(ocean_side, init_eff_yaw, **yaw_scale_kw)
                            if second_dx != 0:
                                relative_camera(runtime.controller, second_dx, 0)
                                init_eff_yaw += second_dx / float(yaw_scale_kw.get("px_per_deg", 8.0))

            # Start moving immediately on tick 0 using the already-locked initial pose.
            init_keys = pier_world_delta_to_keys(
                wps[0][0] - init_pose.x,
                wps[0][1] - init_pose.y,
                init_eff_yaw,
                keep_forward=not is_pose_on_pier_deck(init_pose),
            )
            init_want = {
                b
                for k in init_keys
                if (b := adapter.bindings.get(k)) is not None
            }
            if init_want:
                _set_keys(init_want)
                last_valid_keys = set(init_want)

            while not runtime.stopped:
                runtime.sleep(0.09)
                if runtime.stopped:
                    return "stopped"
                now_t = task_time.monotonic()
                if (now_t - t_start) >= 11.0:
                    break

                cur_f = runtime.capture()
                oc_c, pr_c = segment_coastal_scene(cur_f, tracker=tracker)
                p_st = analyze_pier_obstacle(pr_c)
                # Use surf-extended ocean for shoreline-lane reacquisition once the pier has
                # scrolled off screen so wide daytime surf foam never delays return exit.
                coast_oc = (
                    extend_ocean_with_surf(cur_f, oc_c, pier_mask=pr_c)
                    if p_st.total_px < 3500
                    else oc_c
                )
                coast_c = analyze_coastline(
                    cur_f,
                    ocean_side,
                    desired_offset_px=desired_offset_px,
                    ocean_mask=coast_oc,
                )
                mot = coastal_scene_motion(prev_f, cur_f, ocean_side=ocean_side, ocean_mask=oc_c)
                last_mot = mot
                prev_f = cur_f

                pier_in_side_front = _is_pier_in_side_front(p_st, player_feet_y=player_feet_y)
                shore_reacquired = _pier_return_shoreline_reacquired(
                    coast_c,
                    ocean_side,
                    pier_in_side_front=pier_in_side_front,
                    pier_total_px=p_st.total_px,
                )

                if p_st.total_px < 3500:
                    # Pier has scrolled off screen: never run open-loop live_vo on blank sand or
                    # static HUD overlays (e.g. left-side area-building cards) which would freeze
                    # the pose and keep marching inland instead of returning seaward.
                    vo_anchor = None
                    vo_frozen_ticks = 0

                if use_tracked_vo:
                    pose, vo_anchor = pier_loc.estimate_pose_tracked(
                        cur_f,
                        ocean_mask=oc_c,
                        hint_xy=(last_pose.x, last_pose.y),
                        ocean_side=ocean_side,
                        vo_anchor=vo_anchor,
                    )
                    if pose is not None and pose.keyframe == "live_vo":
                        vo_step_px = math.hypot(pose.x - last_pose.x, pose.y - last_pose.y)
                        vo_step_yaw = abs(
                            ((pose.yaw_deg - last_pose.yaw_deg + 180.0) % 360.0) - 180.0
                        )
                        if p_st.total_px < 3500:
                            pose = None
                            vo_anchor = None
                            vo_frozen_ticks = 0
                        elif mot >= 2.5 and vo_step_px < 3.0 and vo_step_yaw < 1.0:
                            vo_frozen_ticks += 1
                            if vo_frozen_ticks >= 3:
                                pose = None
                                vo_anchor = None
                                vo_frozen_ticks = 0
                        else:
                            vo_frozen_ticks = 0
                    elif pose is not None:
                        vo_frozen_ticks = 0
                else:
                    pose = pier_loc.estimate_pose(
                        cur_f,
                        ocean_mask=oc_c,
                        hint_xy=(last_pose.x, last_pose.y),
                        ocean_side=ocean_side,
                    )
                pose_moved = False
                if pose is not None:
                    if pose.keyframe == "live_vo":
                        vo_hits += 1
                    if math.hypot(pose.x - stall_anchor_xy[0], pose.y - stall_anchor_xy[1]) >= 14.0:
                        pose_moved = True
                        stall_anchor_xy = (pose.x, pose.y)
                    last_pose = pose
                    last_pose_at = now_t
                    pose_miss_ticks = 0
                    if (not is_pose_on_pier_deck(pose)) and pose.x <= -28.0:
                        reached_inland_corridor = True
                    eff_yaw = pose.yaw_deg
                    if pose.inliers >= 11:
                        align_dx = pier_yaw_align_dx(ocean_side, pose.yaw_deg, **yaw_scale_kw)
                        if align_dx != 0:
                            relative_camera(runtime.controller, align_dx, 0)
                            eff_yaw += align_dx / float(yaw_scale_kw.get("px_per_deg", 8.0))
                    # Advance through reached waypoints (or waypoints already cleared inland along travel axis).
                    # Never skip an inland-corridor waypoint (`tx <= -30`) while still seaward of `x = -28`,
                    # otherwise approaching near `x = -17` would snap straight `W` into the ramp bevel.
                    while wp_idx < len(wps) - 1:
                        tx, ty = wps[wp_idx]
                        dist = math.hypot(tx - pose.x, ty - pose.y)
                        inland_clear = (tx > -30.0) or (pose.x <= -28.0)
                        past_entire_ramp = (not is_pose_on_pier_deck(pose)) and (
                            (ocean_side == "right" and pose.y >= 135.0)
                            or (ocean_side == "left" and pose.y <= -135.0)
                        )
                        cleared_axis = (
                            pose.x <= -28.0
                            and not is_pose_on_pier_deck(pose)
                            and (
                                (ocean_side == "right" and pose.y >= ty - 12.0)
                                or (ocean_side == "left" and pose.y <= ty + 12.0)
                            )
                        )
                        if (dist <= 55.0 and inland_clear) or cleared_axis or past_entire_ramp:
                            wp_idx += 1
                        else:
                            break
                    # Once we have rounded into the inland sand corridor AND crossed past the ramp
                    # center (`y >= 20` / `<= -20`), if the pier mask is already visibly behind feet
                    # (`total_px >= 3500` and `not pier_in_side_front`), switch straight to the
                    # diagonal return leg instead of holding extra straight `W`.
                    past_ramp_mid = (
                        (ocean_side == "right" and pose.y >= 20.0)
                        or (ocean_side == "left" and pose.y <= -20.0)
                    )
                    if (
                        reached_inland_corridor
                        and past_ramp_mid
                        and p_st.total_px >= 3500
                        and (not pier_in_side_front)
                        and wp_idx < len(wps) - 1
                    ):
                        wp_idx = len(wps) - 1

                    on_return_leg = wp_idx == len(wps) - 1
                    well_past_ramp = (
                        (ocean_side == "left" and pose.y <= -200.0)
                        or (ocean_side == "right" and pose.y >= 180.0)
                    )
                    return_side_blocked = pier_in_side_front and (
                        bool(p_st.blocking_center) or not well_past_ramp
                    )
                    if on_return_leg and not is_pose_on_pier_deck(pose):
                        if shore_reacquired or (
                            (not return_side_blocked)
                            and _pier_return_shoreline_reacquired(
                                coast_c,
                                ocean_side,
                                pier_in_side_front=False,
                                pier_total_px=p_st.total_px,
                            )
                        ):
                            reacquired = True
                            break
                        passed_return_wp = (
                            (ocean_side == "left" and pose.y <= wps[-1][1] + 55.0)
                            or (ocean_side == "right" and pose.y >= wps[-1][1] - 55.0)
                        )
                        if (
                            (
                                math.hypot(wps[-1][0] - pose.x, wps[-1][1] - pose.y) <= 65.0
                                or (passed_return_wp and pose.x >= 165.0)
                            )
                            and coast_c.ocean_ratio >= 0.08
                            and (coast_c.ocean_ratio >= 0.10 or coast_c.has_ahead_coast)
                            and not return_side_blocked
                        ):
                            reacquired = True
                            break

                    tx, ty = wps[wp_idx]
                    if on_return_leg and not is_pose_on_pier_deck(pose):
                        # Final return leg only advances forward/seaward toward the shoreline —
                        # never pull backwards or back inland to orbit `WP3` if already past it.
                        tx = max(tx, pose.x)
                        if ocean_side == "left" and pose.y <= ty + 40.0:
                            ty = pose.y - 180.0
                        elif ocean_side == "right" and pose.y >= ty - 40.0:
                            ty = pose.y + 180.0
                    key_names = pier_world_delta_to_keys(
                        tx - pose.x,
                        ty - pose.y,
                        eff_yaw,
                        keep_forward=not is_pose_on_pier_deck(pose),
                    )
                    want = {
                        b
                        for k in key_names
                        if (b := adapter.bindings.get(k)) is not None
                    }
                    # On the final return leg, never cut seaward while the ramp is still in side-front,
                    # but ignore offshore dock extensions once well past the ramp (`well_past_ramp`).
                    if on_return_leg and return_side_blocked:
                        want = {fwd_b}
                    if want:
                        _set_keys(want)
                        last_valid_keys = set(want)
                else:
                    pose_miss_ticks += 1
                    pier_visibly_behind = (
                        p_st.total_px >= 3500
                        and (not pier_in_side_front)
                        and p_st.pier_top_y is not None
                        and p_st.pier_top_y >= player_feet_y
                    )
                    passed_ramp = pier_visibly_behind or (
                        reached_inland_corridor
                        and (
                            (not pier_in_side_front)
                            or (
                                (ocean_side == "right" and last_pose.y >= 20.0)
                                or (ocean_side == "left" and last_pose.y <= -20.0)
                            )
                        )
                    )
                    if passed_ramp and wp_idx < len(wps) - 1:
                        wp_idx = len(wps) - 1
                    on_return_leg = wp_idx == len(wps) - 1
                    if on_return_leg:
                        well_past_ramp = (
                            (ocean_side == "left" and last_pose.y <= -200.0)
                            or (ocean_side == "right" and last_pose.y >= 180.0)
                        )
                        return_side_blocked = pier_in_side_front and (
                            bool(p_st.blocking_center) or not well_past_ramp
                        )
                        if shore_reacquired or (
                            (not return_side_blocked)
                            and _pier_return_shoreline_reacquired(
                                coast_c,
                                ocean_side,
                                pier_in_side_front=False,
                                pier_total_px=p_st.total_px,
                            )
                        ):
                            reacquired = True
                            break
                        # Pier naturally scrolled off screen after clearing ramp -> hold diagonal return!
                        _set_keys({fwd_b} if return_side_blocked else {fwd_b, seaward_b})
                    else:
                        # Bound blind dead-reckoning by real wall-clock time (`<= 0.65s`) so high
                        # stutter/low FPS never turns 5 miss ticks into 2+ seconds of blind marching.
                        # Never coast pure sideways inland (`inland_b` without `fwd_b`) blindly:
                        # hand off immediately to live 2D `pier_mask` fallback instead.
                        lost_elapsed = max(0.0, now_t - last_pose_at)
                        pure_inland_coast = (
                            inland_b is not None
                            and inland_b in last_valid_keys
                            and fwd_b not in last_valid_keys
                        )
                        if pure_inland_coast:
                            can_coast = pose_miss_ticks <= 1 and lost_elapsed <= 0.25 and bool(last_valid_keys)
                        else:
                            can_coast = pose_miss_ticks <= 5 and lost_elapsed <= 0.65 and bool(last_valid_keys)
                        if can_coast:
                            _set_keys(last_valid_keys)
                        else:
                            lost_early = True
                            break

                if (not pose_moved) and mot < 1.3 and (now_t - t_start) >= 0.30:
                    stall_ticks += 1
                else:
                    stall_ticks = 0
                if stall_ticks >= 6:
                    blocked = True
                    break
        finally:
            held_set.clear()
            adapter.release()

        if runtime.stopped:
            return "stopped"
        if lost_early:
            vo_note = f", vo={vo_hits}" if vo_hits > 0 else ""
            runtime.log(
                f"码头 3-DOF 位姿中途丢失（最后位姿=({last_pose.x:+.0f},{last_pose.y:+.0f}), "
                f"朝向={last_pose.yaw_deg:+.0f}°, wp={wp_idx}/{len(wps)}{vo_note}, 耗时={task_time.monotonic() - t_start:.2f}s）。",
                detail=True,
            )
            return "lost"
        if blocked:
            runtime.log(
                f"码头 3-DOF 绕行受阻退出（pos=({last_pose.x:+.0f},{last_pose.y:+.0f}), "
                f"朝向={last_pose.yaw_deg:+.0f}°, wp={wp_idx}/{len(wps)}, mot={last_mot:.1f}, "
                f"耗时={task_time.monotonic() - t_start:.2f}s）。",
                detail=True,
            )
            return "blocked"
        if reacquired:
            return "ok"
        final_f = runtime.capture()
        final_oc, final_pr = segment_coastal_scene(final_f, tracker=tracker)
        final_p = analyze_pier_obstacle(final_pr)
        final_coast_oc = (
            extend_ocean_with_surf(final_f, final_oc, pier_mask=final_pr)
            if final_p.total_px < 3500
            else final_oc
        )
        final_coast = analyze_coastline(
            final_f,
            ocean_side,
            desired_offset_px=desired_offset_px,
            ocean_mask=final_coast_oc,
        )
        ok_timeout = wp_idx == len(wps) - 1 and final_coast.ocean_ratio >= 0.10
        if not ok_timeout:
            runtime.log(
                f"码头 3-DOF 绕行超时退出（pos=({last_pose.x:+.0f},{last_pose.y:+.0f}), "
                f"朝向={last_pose.yaw_deg:+.0f}°, wp={wp_idx}/{len(wps)}, "
                f"oc={final_coast.ocean_ratio:.2f}, pier={final_p.total_px}, 耗时={task_time.monotonic() - t_start:.2f}s）。",
                detail=True,
            )
        return "ok" if ok_timeout else "blocked"

    def _bypass_pier_obstacle(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        ocean_side: str,
        *,
        desired_offset_px: float,
        tracker: CoastalAdaptiveTracker | None = None,
        near_feet_px: int = 0,
        init_frame: np.ndarray | None = None,
        init_ocean: np.ndarray | None = None,
    ) -> bool:
        """Proactively glide around a wooden coastal pier (3-DOF SIFT pose first, mask servo fallback).

        1. First probes `CoastalPierLocalizer` for metric 3-DOF pose `(x, y, yaw_deg)` in the
           unified wooden-pier frame and tracks fixed sand-corridor waypoints around both sides
           of the pier (including umbrella-occluded approaches and on-deck ramp exits).
        2. If the pier is not recognized in the atlas (e.g. unknown island pier or extreme dark),
           falls back seamlessly to closed-loop `pier_mask` diagonal glide (`forward + inland` ->
           `forward` -> `forward + seaward`).

        Returns True when the pier is cleared and the shoreline is re-acquired; returns False
        if physically blocked so the caller falls back to `_turn_around`.
        """
        adapter.release()
        fwd_b = adapter.bindings.get("forward")
        inland_key = "right" if ocean_side == "left" else "left"
        seaward_key = "left" if ocean_side == "left" else "right"
        inland_b = adapter.bindings.get(inland_key)
        seaward_b = adapter.bindings.get(seaward_key)
        if fwd_b is None or inland_b is None or seaward_b is None:
            return False

        # Prefer metric 3-DOF Bird's-Eye SIFT pier pose bypass when available and locked.
        self._last_pier_bypass_mode = "blocked"
        pose_lost_midway = False
        pier_loc = get_coastal_pier_localizer()

        def _probe_pier_pose(frame: np.ndarray, ocean_mask: np.ndarray | None):
            if pier_loc is None or not pier_loc.ready:
                return (None, None)
            if callable(getattr(pier_loc, "estimate_pose_tracked", None)):
                pose, anchor = pier_loc.estimate_pose_tracked(
                    frame,
                    ocean_mask=ocean_mask,
                    ocean_side=ocean_side,
                    min_inliers=12,
                )
            else:
                pose, anchor = (
                    pier_loc.estimate_pose(
                        frame,
                        ocean_mask=ocean_mask,
                        ocean_side=ocean_side,
                        min_inliers=12,
                    ),
                    None,
                )
            if pose is not None and int(getattr(pose, "inliers", 0)) < 12:
                return (None, None)
            return (pose, anchor)

        if pier_loc is not None and pier_loc.ready and not runtime.stopped:
            probe_f = init_frame if init_frame is not None else runtime.capture()
            init_pose, init_vo_anchor = _probe_pier_pose(probe_f, init_ocean)
            if init_pose is not None:
                pose_outcome = self._bypass_pier_with_pose(
                    runtime,
                    adapter,
                    ocean_side,
                    init_pose,
                    pier_loc,
                    desired_offset_px=desired_offset_px,
                    tracker=tracker,
                    init_vo_anchor=init_vo_anchor,
                )
                if pose_outcome == "ok":
                    self._last_pier_bypass_mode = "3dof"
                    return True
                if pose_outcome in ("blocked", "stopped"):
                    self._last_pier_bypass_mode = "blocked"
                    return False
                pose_lost_midway = True
                runtime.log("码头 3-DOF 位姿中途丢失，平滑切回分割轮廓绕行兜底。", detail=True)
                # Refresh live feet-on-pier state after 3-DOF motion so Step 0 never backs up on stale data.
                fresh_f = runtime.capture()
                if fresh_f is not None and getattr(fresh_f, "size", 0) > 0:
                    _, fresh_pr = segment_coastal_scene(fresh_f, tracker=tracker)
                    near_feet_px = analyze_pier_obstacle(fresh_pr).near_feet_px

        player_x = 640.0
        player_feet_y = 420.0
        clear_margin_x = 75.0
        hug_min_x = 50.0

        def _inland_clearance(p_st) -> float | None:
            if ocean_side == "left":
                return (player_x - p_st.pier_right_x) if p_st.pier_right_x is not None else None
            return (p_st.pier_left_x - player_x) if p_st.pier_left_x is not None else None

        # 0. If already standing ON TOP of the raised pier deck (`near_feet_px >= 12000`),
        #    you cannot step sideways off the pier drop-off onto the beach — back straight down
        #    the entrance ramp first until feet leave the pier mask, then detour inland.
        #    If merely grazing the lower edge on sand (`2500..11999`), step back-inland briefly.
        if near_feet_px >= 12000:
            back_b = adapter.bindings.get("backward")
            if back_b is not None:
                prev_b = runtime.capture()
                t_b0 = task_time.monotonic()
                back_stalls = 0
                adapter._down(back_b)
                try:
                    while not runtime.stopped and (task_time.monotonic() - t_b0) < 1.4:
                        runtime.sleep(0.14)
                        if runtime.stopped:
                            break
                        cur_b = runtime.capture()
                        oc_b, pr_b = segment_coastal_scene(cur_b, tracker=tracker)
                        if analyze_pier_obstacle(pr_b).near_feet_px < 4000:
                            break
                        if coastal_scene_motion(prev_b, cur_b, ocean_side=ocean_side, ocean_mask=oc_b) < 1.1:
                            back_stalls += 1
                            if back_stalls >= 3:
                                break
                        else:
                            back_stalls = 0
                        prev_b = cur_b
                finally:
                    adapter._up(back_b)
                if runtime.stopped:
                    return False
        elif near_feet_px >= 2500:
            self._hold_keys_timed(adapter, ("backward", inland_key), 0.30)
            if runtime.stopped:
                return False

        held_set: set = set()

        def _set_keys(want: set) -> None:
            for b in list(held_set - want):
                adapter._up(b)
                held_set.remove(b)
            for b in list(want - held_set):
                adapter._down(b)
                held_set.add(b)

        # 1. Continuous pier-watching glide: clear ramp tip and walk right past the pier.
        stalled = False
        seen_pier_beside = pose_lost_midway
        cleared_pier = False
        forward_s = 0.0
        inland_moved_s = 1.0 if pose_lost_midway else 0.0
        prev_f = runtime.capture()
        stall_ticks = 0
        t_last = task_time.monotonic()
        t_start = t_last
        # If frame 0 triggered slightly far away (e.g. 38k-48k px at sunset/night on ocean_side="right")
        # and missed the cold entry threshold, re-probe 3-DOF periodically throughout Phase 1 as the
        # player approaches the high-feature ramp corridor so we lock on, square the skewed camera,
        # and finish with deterministic waypoint guidance.
        reprobe_attempts = 0
        next_reprobe_at = t_start + 0.35

        try:
            while not runtime.stopped:
                cur_f = runtime.capture()
                now_t = task_time.monotonic()
                dt = max(0.0, now_t - t_last)
                t_last = now_t
                if fwd_b in held_set:
                    forward_s += dt

                oc_c, pr_c = segment_coastal_scene(cur_f, tracker=tracker)
                p_st = analyze_pier_obstacle(pr_c)
                mot = coastal_scene_motion(prev_f, cur_f, ocean_side=ocean_side, ocean_mask=oc_c)
                prev_f = cur_f
                if inland_b in held_set and mot >= 1.3:
                    # Diagonal (`forward + inland`) moves ~0.7x sideways per second compared to pure strafe.
                    inland_moved_s += dt * (0.7 if fwd_b in held_set else 1.0)

                has_pier = p_st.total_px >= 3500
                if has_pier and p_st.pier_bottom_y is not None and p_st.pier_bottom_y >= 310.0:
                    seen_pier_beside = True

                # Done passing pier once its trailing edge visibly slips behind player's feet,
                # OR it scrolled off the bottom after passing beside us, OR fallback forward time met.
                trailing_passed = (
                    has_pier
                    and p_st.pier_top_y is not None
                    and p_st.pier_top_y >= player_feet_y + 20.0
                    and forward_s >= 0.45
                )
                exited_after_pass = (
                    not has_pier
                    and ((seen_pier_beside and forward_s >= 0.65) or forward_s >= 1.75)
                )
                if trailing_passed or exited_after_pass:
                    cleared_pier = True
                    break

                if (
                    (not pose_lost_midway)
                    and pier_loc is not None
                    and pier_loc.ready
                    and reprobe_attempts < 12
                    and has_pier
                    and (p_st.ahead_px >= 16000 or p_st.total_px >= 25000)
                    and now_t >= next_reprobe_at
                    and (now_t - t_start) <= 6.50
                ):
                    reprobe_attempts += 1
                    next_reprobe_at = now_t + 0.50
                    re_pose, re_vo_anchor = _probe_pier_pose(cur_f, oc_c)
                    if re_pose is not None:
                        _set_keys(set())
                        pose_outcome = self._bypass_pier_with_pose(
                            runtime,
                            adapter,
                            ocean_side,
                            re_pose,
                            pier_loc,
                            desired_offset_px=desired_offset_px,
                            tracker=tracker,
                            init_vo_anchor=re_vo_anchor,
                        )
                        if pose_outcome == "ok":
                            self._last_pier_bypass_mode = "3dof"
                            return True
                        if pose_outcome in ("blocked", "stopped"):
                            self._last_pier_bypass_mode = "blocked"
                            return False
                        pose_lost_midway = True
                        seen_pier_beside = True
                        inland_moved_s = max(inland_moved_s, 1.0)
                        stall_ticks = 0
                        runtime.log("码头 3-DOF 位姿中途丢失，平滑切回分割轮廓绕行兜底。", detail=True)
                        t_last = task_time.monotonic()
                        t_start = t_last
                        prev_f = runtime.capture()
                        continue

                # Stop early before marching deep into an inland village/forest behind a wide pier.
                # Only trigger while still actively moving inland (never once we already cleared the
                # ramp tip and switched to pure forward), and allow ~6.0s of effective lateral travel
                # while the pier is still visible beside us so wide upgraded ramps finish rounding cleanly.
                inland_abort_s = 6.0 if has_pier else 3.0
                if (
                    inland_b in held_set
                    and inland_moved_s >= inland_abort_s
                    and float(np.mean(oc_c > 0)) < 0.04
                ):
                    runtime.log(
                        f"码头 2D 绕行内陆偏移达上限退出（inland={inland_moved_s:.2f}s, "
                        f"pier={p_st.total_px}, 耗时={now_t - t_start:.2f}s）。",
                        detail=True,
                    )
                    stalled = True
                    break

                clr = _inland_clearance(p_st)
                if not has_pier:
                    # Pier temporarily out of side view while passing -> walk straight forward.
                    want = {fwd_b}
                elif clr is not None and (
                    clr < hug_min_x or (clr < clear_margin_x and inland_b in held_set)
                ):
                    # Glide diagonally (`forward + inland`) by default, dropping `forward` into
                    # pure inland sidestep only when a close wide ramp extends far beyond the 45-deg
                    # diagonal clearance cone (or diagonal motion just stalled against the ramp wall).
                    wide_wall_ahead = (
                        clr <= -220.0
                        and p_st.pier_bottom_y is not None
                        and p_st.pier_bottom_y >= 240.0
                    )
                    stalled_against_pier = stall_ticks >= 2 and clr < hug_min_x
                    want = {inland_b} if (wide_wall_ahead or stalled_against_pier) else {fwd_b, inland_b}
                else:
                    # Horizontally clear of the ramp tip -> walk straight past the pier!
                    want = {fwd_b}

                _set_keys(want)

                if mot < 1.3 and (now_t - t_start) >= 0.25:
                    stall_ticks += 1
                else:
                    stall_ticks = 0
                if stall_ticks >= 6:
                    runtime.log(
                        f"码头 2D 绕行卡阻退出（mot={mot:.1f}, pier={p_st.total_px}, "
                        f"clr={clr}, 耗时={now_t - t_start:.2f}s）。",
                        detail=True,
                    )
                    stalled = True
                    break
                if (now_t - t_start) >= 9.5:
                    runtime.log(
                        f"码头 2D 绕行超时退出（inland={inland_moved_s:.2f}s, fwd={forward_s:.2f}s, "
                        f"pier={p_st.total_px}, clr={clr}, 耗时={now_t - t_start:.2f}s）。",
                        detail=True,
                    )
                    break
                runtime.sleep(0.10)

            if runtime.stopped or stalled or not cleared_pier:
                held_set.clear()
                adapter.release()
                if (not runtime.stopped) and inland_moved_s >= 0.45:
                    # Retrace diagonally (`backward + seaward`) back onto the approach sand rather than
                    # stepping pure sideways from the ramp tip (which walks straight up onto the pier deck),
                    # and abort immediately if feet approach the pier mask.
                    self._walk_guarded(
                        runtime,
                        adapter,
                        ("backward", seaward_key),
                        min(2.2, inland_moved_s),
                        ocean_side=ocean_side,
                        tracker=tracker,
                        stop_on_front_ocean=True,
                        stop_on_shore_lane=True,
                        stop_on_pier=True,
                        desired_offset_px=desired_offset_px,
                        step_s=0.10,
                        stall_confirm_ticks=3,
                    )
                return False

            # 2. Smooth diagonal return (`forward + seaward`) back onto the normal shoreline lane
            #    right past the pier, guarding against ever clipping the pier or walking into water.
            reacquired = False
            ret_stall = 0
            ret_budget_s = max(3.0, min(4.5, inland_moved_s + 1.2))
            t_ret = task_time.monotonic()
            while not runtime.stopped:
                cur_f = runtime.capture()
                now_t = task_time.monotonic()
                oc_c, pr_c = segment_coastal_scene(cur_f, tracker=tracker)
                p_st = analyze_pier_obstacle(pr_c)
                coast_oc = (
                    extend_ocean_with_surf(cur_f, oc_c, pier_mask=pr_c)
                    if p_st.total_px < 3500
                    else oc_c
                )
                coast_c = analyze_coastline(
                    cur_f,
                    ocean_side,
                    desired_offset_px=desired_offset_px,
                    ocean_mask=coast_oc,
                )
                mot = coastal_scene_motion(prev_f, cur_f, ocean_side=ocean_side, ocean_mask=oc_c)
                prev_f = cur_f

                pier_in_side_front = _is_pier_in_side_front(p_st, player_feet_y=player_feet_y)
                shore_reacquired = _pier_return_shoreline_reacquired(
                    coast_c,
                    ocean_side,
                    pier_in_side_front=pier_in_side_front,
                    pier_total_px=p_st.total_px,
                )
                if shore_reacquired:
                    reacquired = True
                    break

                # Wait until the pier completely clears the player's side-front zone before cutting
                # seaward; once clear, ALWAYS return diagonally (`forward + seaward`) and never drop
                # `forward` into pure sideways strafe when ocean is still small (which drives straight
                # back into the trailing pier corner/railing).
                if pier_in_side_front:
                    _set_keys({fwd_b})
                else:
                    _set_keys({fwd_b, seaward_b})

                if mot < 1.3 and (now_t - t_ret) >= 0.25:
                    ret_stall += 1
                else:
                    ret_stall = 0
                if ret_stall >= 6 or (now_t - t_ret) >= ret_budget_s:
                    break
                runtime.sleep(0.10)
        finally:
            held_set.clear()
            adapter.release()

        if runtime.stopped:
            return False

        final_f = runtime.capture()
        final_oc, _ = segment_coastal_scene(final_f, tracker=tracker)
        final_coast = analyze_coastline(
            final_f,
            ocean_side,
            desired_offset_px=desired_offset_px,
            ocean_mask=final_oc,
        )
        ok = reacquired or final_coast.ocean_ratio >= 0.10
        if ok:
            self._last_pier_bypass_mode = "3dof_lost_fallback" if pose_lost_midway else "2d_fallback"
        return ok

    def _turn_around(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        old_ocean_side: str,
        *,
        desired_offset_px: float,
        tracker: CoastalAdaptiveTracker | None = None,
        recovery_level: int = 0,
    ) -> str:
        """Back away from pier/end-of-beach obstacles and rotate ~180 deg onto the opposite coastline.

        Uses three planet-agnostic geometric safeguards:
        1. Escalating inland clearance (`recovery_level` 0 -> 1 -> 2+) to pull cleanly out of
           45-deg diagonal boulder wedges, 90-deg wooden pier L-corners, and concave rock coves.
        2. Sensitivity-invariant reverse-coastline lock requiring both low front-center ocean
           and dry inland half (`inland_ocean_ratio < 0.14`) plus hold-to-verify confirmation,
           preventing premature 65-110 deg stops caused by open ocean visible through transparent
           AirWalls or past pier decks.
        3. Best-heading rewind fallback if a full sweep finishes without strict lock so the
           camera never spins 360 deg back into the same dead end.
        """
        adapter.release()
        new_side = "right" if old_ocean_side == "left" else "left"
        inland_key = "right" if old_ocean_side == "left" else "left"
        # Turn toward the old ocean side (left when old ocean was on left, right when on right):
        # sweeps across open water until the opposite dry-inland / ocean-side orientation aligns.
        turn_sign = -1 if old_ocean_side == "left" else 1
        step_dx = 175

        if recovery_level <= 0:
            # Back straight out along the proven-clear arrival sand path first, then take a brief
            # collision- & sea-guarded inland sidestep so we clear pier/rock edges without ever
            # wedging into an inland cliff/snow-bank boulder crack.
            self._walk_guarded(
                runtime,
                adapter,
                ("backward",),
                0.95,
                ocean_side=old_ocean_side,
                tracker=tracker,
            )
            if not runtime.stopped:
                self._walk_guarded(
                    runtime,
                    adapter,
                    (inland_key,),
                    0.30,
                    ocean_side=old_ocean_side,
                    tracker=tracker,
                    stop_if_ocean_lost=True,
                    min_ocean_ratio=0.12,
                )
            min_steps = 4
        elif recovery_level == 1:
            # Re-stalled shortly after a turnaround (concave boulder cove / snow-cliff wedge):
            # retreat straight further along open sand first, then apply a guarded diagonal/inland
            # clearance that aborts immediately on rock contact or if the ocean leaves view.
            self._walk_guarded(
                runtime,
                adapter,
                ("backward",),
                1.10,
                ocean_side=old_ocean_side,
                tracker=tracker,
            )
            if not runtime.stopped:
                self._walk_guarded(
                    runtime,
                    adapter,
                    ("backward", inland_key),
                    0.55,
                    ocean_side=old_ocean_side,
                    tracker=tracker,
                    stop_if_ocean_lost=True,
                )
            if not runtime.stopped:
                self._walk_guarded(
                    runtime,
                    adapter,
                    (inland_key,),
                    0.35,
                    ocean_side=old_ocean_side,
                    tracker=tracker,
                    stop_if_ocean_lost=True,
                )
            min_steps = 4
        else:
            # Persistent corner lock / player furniture pocket: guarded diagonal retreat, turn ~80 deg
            # inland, guarded walk out (stopping immediately on rock collision or lost ocean), then
            # rotate back toward the reverse coast.
            back_res = self._walk_guarded(
                runtime,
                adapter,
                ("backward", inland_key),
                0.95,
                ocean_side=old_ocean_side,
                tracker=tracker,
                stop_if_ocean_lost=True,
            )
            if back_res == "stalled" and not runtime.stopped:
                self._walk_guarded(
                    runtime,
                    adapter,
                    ("backward",),
                    0.75,
                    ocean_side=old_ocean_side,
                    tracker=tracker,
                )
            for _ in range(4):
                if runtime.stopped:
                    return new_side
                relative_camera(runtime.controller, -turn_sign * step_dx, 0)
                runtime.sleep(0.075)
            if not runtime.stopped:
                self._walk_guarded(
                    runtime,
                    adapter,
                    ("forward",),
                    1.05,
                    ocean_side=None,
                    tracker=tracker,
                    stop_if_ocean_lost=True,
                )
            for _ in range(3):
                if runtime.stopped:
                    return new_side
                relative_camera(runtime.controller, -turn_sign * step_dx, 0)
                runtime.sleep(0.075)
            min_steps = 1

        best_step: int | None = None
        best_score = float("inf")
        total_steps = 0
        locked = False
        max_steps = 18

        for step in range(1, max_steps + 1):
            if runtime.stopped:
                return new_side
            relative_camera(runtime.controller, turn_sign * step_dx, 0)
            total_steps = step
            runtime.sleep(0.085)
            if step >= min_steps:
                frame = runtime.capture()
                ocean = (
                    segment_open_ocean(frame, tracker=tracker)
                    if tracker is not None
                    else segment_open_ocean(frame)
                )
                steer_ocean = extend_ocean_with_surf(frame, ocean)
                coast = analyze_coastline(
                    frame,
                    new_side,
                    desired_offset_px=desired_offset_px,
                    ocean_mask=steer_ocean,
                )
                if coast.has_ahead_coast and coast.steer_err_x is not None:
                    score = (
                        abs(coast.steer_err_x)
                        + 320.0 * max(0.0, coast.inland_ocean_ratio - 0.10)
                        + 260.0 * max(0.0, coast.front_ocean_ratio - 0.50)
                    )
                    if score < best_score:
                        best_score = score
                        best_step = step
                    if (
                        abs(coast.steer_err_x) <= 165.0
                        and coast.front_ocean_ratio < 0.55
                        and coast.inland_ocean_ratio < 0.14
                    ):
                        # Hold-to-verify on a fresh frame without sending another blind turn step.
                        runtime.sleep(0.06)
                        if runtime.stopped:
                            return new_side
                        frame2 = runtime.capture()
                        ocean2 = (
                            segment_open_ocean(frame2, tracker=tracker)
                            if tracker is not None
                            else segment_open_ocean(frame2)
                        )
                        steer_ocean2 = extend_ocean_with_surf(frame2, ocean2)
                        coast2 = analyze_coastline(
                            frame2,
                            new_side,
                            desired_offset_px=desired_offset_px,
                            ocean_mask=steer_ocean2,
                        )
                        if (
                            coast2.has_ahead_coast
                            and coast2.steer_err_x is not None
                            and abs(coast2.steer_err_x) <= 185.0
                            and coast2.front_ocean_ratio < 0.58
                            and coast2.inland_ocean_ratio < 0.18
                        ):
                            locked = True
                            break

        if not locked and best_step is not None and best_step < total_steps:
            for _ in range(total_steps - best_step):
                if runtime.stopped:
                    return new_side
                relative_camera(runtime.controller, -turn_sign * step_dx, 0)
                runtime.sleep(0.06)

        self._last_turnaround_found_coast = bool(locked or best_step is not None)
        self._pitch_to_top_down(runtime, adapter, steps=3, dy_step=160)
        side_cn = "右侧" if new_side == "right" else "左侧"
        if not self._last_turnaround_found_coast:
            runtime.log("掉头环顾暂未看到深海，准备启动绕障寻海恢复。", detail=True)
        elif recovery_level > 0:
            runtime.log(f"检测到死角反复受阻，已升级脱困并掉头沿反方向继续巡逻（海面位于{side_cn}）。")
        else:
            runtime.log(f"检测到海岸尽头或障碍，已掉头沿反方向继续巡逻（海面位于{side_cn}）。")
        return new_side

    def _return_seaward_after_bypass(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        ocean_side: str,
        *,
        desired_offset_px: float,
        tracker: CoastalAdaptiveTracker | None = None,
        max_duration_s: float = 2.8,
    ) -> None:
        """Glide diagonally back toward the shoreline after clearing a deep concave cove or wide obstacle.

        Uses zero camera rotation (like pier bypass phase 2) so the character smoothly rejoins
        the coastline past the cove's far lip instead of snapping back into the cove wall. If
        ocean temporarily left view after a deep inland bypass, steps pure seaward to re-acquire
        the coast instead of aborting inland. If the seaward diagonal grazes the upper lip and
        stalls, releases seaward and glides pure forward briefly to finish clearing it.
        """
        bindings = getattr(adapter, "bindings", None)
        if not bindings:
            return
        fwd_b = bindings.get("forward")
        seaward_key = "left" if ocean_side == "left" else "right"
        seaward_b = bindings.get(seaward_key)
        if fwd_b is None or seaward_b is None:
            return

        held: set = set()

        def _set_keys(want: set) -> None:
            for b in list(held - want):
                adapter._up(b)
                held.remove(b)
            for b in list(want - held):
                adapter._down(b)
                held.add(b)

        prev_f = runtime.capture()
        stall_ticks = 0
        grazed_lip = False
        t0 = task_time.monotonic()
        try:
            _set_keys({fwd_b, seaward_b})
            while not runtime.stopped:
                runtime.sleep(0.10)
                if runtime.stopped:
                    return
                cur_f = runtime.capture()
                oc_c, pr_c = segment_coastal_scene(cur_f, tracker=tracker)
                steer_oc = extend_ocean_with_surf(cur_f, oc_c, pier_mask=pr_c)
                coast_c = analyze_coastline(
                    cur_f,
                    ocean_side,
                    desired_offset_px=desired_offset_px,
                    ocean_mask=steer_oc,
                )
                mot = coastal_scene_motion(prev_f, cur_f, ocean_side=ocean_side, ocean_mask=oc_c)
                prev_f = cur_f

                if _pier_return_shoreline_reacquired(
                    coast_c,
                    ocean_side,
                    pier_in_side_front=False,
                    pier_total_px=int(np.count_nonzero(pr_c)),
                    lane_tol_px=85.0,
                ):
                    break

                _set_keys({seaward_b} if coast_c.ocean_ratio < 0.05 else {fwd_b, seaward_b})

                elapsed = task_time.monotonic() - t0
                if elapsed >= 0.25 and mot < 1.25:
                    stall_ticks += 1
                    if stall_ticks >= 3:
                        grazed_lip = True
                        break
                else:
                    stall_ticks = 0

                if elapsed >= max_duration_s:
                    break
        finally:
            held.clear()
            adapter.release()

        if grazed_lip and not runtime.stopped:
            # Grazed the far lip of the cove while returning seaward -> glide straight past it.
            self._walk_guarded(
                runtime,
                adapter,
                ("forward",),
                0.60,
                ocean_side=ocean_side,
                tracker=tracker,
                stop_on_front_ocean=True,
                stop_if_ocean_lost=True,
                min_ocean_ratio=0.035,
                step_s=0.10,
                stall_confirm_ticks=3,
            )

    def _try_inland_edge_nudge(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        ocean_side: str,
        *,
        desired_offset_px: float = 45.0,
        tracker: CoastalAdaptiveTracker | None = None,
        max_stages: int = 3,
        min_ocean_ratio: float = _INLAND_NUDGE_MIN_OCEAN_RATIO,
    ) -> int:
        """Multi-stage closed-loop inland bypass for minor shore bumps and deep concave coves.

        - Stage 1 (fast path, ~1.7s): brief peel-off + 0.50s inland step + 0.90s forward check.
          Clears minor mid-coast bumps at full speed while immediately aborting (`0`) if an
          inland cliff/boulder dead-end blocks the inland step or ocean leaves view.
        - Stages 2–3 (contour escalation): if inland movement is open but forward still stalls
          against a slanted concave water cove ("尖峰") or wide protruding boulder, escalates
          inland clearance (`+0.65s`, `+0.75s`) and verifies a full unobstructed forward push
          (`1.40s`, `1.70s`) past the apex, followed by a zero-rotation diagonal seaward return
          back onto the shoreline lane.
        - Abort coastline recovery: if escalation fails after moving inland (dead-end AirWall
          or scarce ocean), unwinds any applied inland yaw and steps back seaward so the player
          is never stranded deep inland before `_turn_around` runs.

        Returns the cleared stage number (`1`, `2`, or `3` — truthy) on success, or `0` (falsy)
        if blocked so the caller falls back cleanly to `_turn_around`.
        """
        adapter.release()
        inland_key = "right" if ocean_side == "left" else "left"
        seaward_key = "left" if ocean_side == "left" else "right"
        inland_yaw = 55 if ocean_side == "left" else -55
        min_ocean_ratio = float(min_ocean_ratio)
        applied_yaw = 0
        inland_walked_s = 0.0

        def _abort_and_recover(reason: str) -> int:
            del reason
            if runtime.stopped:
                return 0
            if applied_yaw != 0:
                self._unwind_yaw(runtime, applied_yaw)
            if runtime.stopped:
                return 0
            if inland_walked_s > 0.0:
                ret_dur = min(1.6, max(0.35, inland_walked_s))
                self._walk_guarded(
                    runtime,
                    adapter,
                    (seaward_key,),
                    ret_dur,
                    ocean_side=ocean_side,
                    tracker=tracker,
                    stop_on_front_ocean=True,
                    stop_on_shore_lane=True,
                    desired_offset_px=desired_offset_px,
                    step_s=0.10,
                    stall_confirm_ticks=3,
                )
            return 0

        # Initial unhook from the collider before testing inland clearance.
        t_init0 = task_time.monotonic()
        res = self._walk_guarded(
            runtime,
            adapter,
            ("backward", inland_key),
            0.30,
            ocean_side=ocean_side,
            tracker=tracker,
            stop_if_ocean_lost=True,
            min_ocean_ratio=min_ocean_ratio,
            step_s=0.10,
            stall_confirm_ticks=3,
        )
        if runtime.stopped:
            return 0
        if res == "ocean_lost":
            inland_walked_s += min(0.30, max(0.15, task_time.monotonic() - t_init0))
            return _abort_and_recover("ocean_lost")
        if res != "done":
            return 0
        inland_walked_s += 0.30

        stage_specs = (
            (0.35, 0.90),
            (0.65, 1.40),
            (0.75, 1.70),
        )[: max(1, int(max_stages))]
        for stage_idx, (inland_dur, fwd_dur) in enumerate(stage_specs):
            if stage_idx > 0:
                t_back0 = task_time.monotonic()
                res_back = self._walk_guarded(
                    runtime,
                    adapter,
                    ("backward", inland_key),
                    0.25,
                    ocean_side=ocean_side,
                    tracker=tracker,
                    stop_if_ocean_lost=True,
                    min_ocean_ratio=min_ocean_ratio,
                    step_s=0.10,
                    stall_confirm_ticks=3,
                )
                if res_back == "done":
                    inland_walked_s += 0.25
                elif res_back == "ocean_lost":
                    inland_walked_s += min(0.25, max(0.10, task_time.monotonic() - t_back0))
                elif res_back == "stalled":
                    inland_walked_s += min(0.25, max(0.0, task_time.monotonic() - t_back0))
                if runtime.stopped or res_back == "ocean_lost":
                    return _abort_and_recover("ocean_lost")

            t_in0 = task_time.monotonic()
            res_in = self._walk_guarded(
                runtime,
                adapter,
                (inland_key,),
                inland_dur,
                ocean_side=ocean_side,
                tracker=tracker,
                stop_if_ocean_lost=True,
                min_ocean_ratio=min_ocean_ratio,
                step_s=0.10,
                stall_confirm_ticks=3,
            )
            if res_in == "ocean_lost":
                inland_walked_s += min(inland_dur, max(0.35 * inland_dur, task_time.monotonic() - t_in0))
            if runtime.stopped or res_in == "ocean_lost":
                return _abort_and_recover("ocean_lost")
            inland_blocked_deep = False
            if res_in != "done":
                inland_walked_s += min(inland_dur, max(0.0, task_time.monotonic() - t_in0))
                if stage_idx == 0:
                    # Blocked on inland side after initial peel-off -> abort fast and step back seaward.
                    return _abort_and_recover("stalled")
                # Already moved inland on earlier stage(s) and bumped an inland rock/tree beside
                # the cove apex: test whether the forward gap right here is already open before aborting.
                inland_blocked_deep = True
            else:
                inland_walked_s += inland_dur

            if stage_idx <= 1:
                relative_camera(runtime.controller, inland_yaw, 0)
                applied_yaw += inland_yaw
                runtime.sleep(0.06)
                if runtime.stopped:
                    return 0

            res_fwd = self._walk_guarded(
                runtime,
                adapter,
                ("forward",),
                fwd_dur,
                ocean_side=ocean_side,
                tracker=tracker,
                stop_on_front_ocean=True,
                stop_if_ocean_lost=True,
                min_ocean_ratio=min_ocean_ratio,
                step_s=0.10,
                stall_confirm_ticks=3,
            )
            if runtime.stopped or res_fwd == "ocean_lost":
                return _abort_and_recover("ocean_lost")
            if res_fwd == "done":
                # Always restore accumulated inland yaw after clearing the obstacle so normal
                # patrol resumes parallel to the shore instead of drifting diagonally inland.
                if applied_yaw != 0:
                    self._unwind_yaw(runtime, applied_yaw)
                    applied_yaw = 0
                    if runtime.stopped:
                        return 0
                need_seaward_return = stage_idx >= 1
                if not need_seaward_return:
                    capture_fn = getattr(runtime, "capture", None)
                    chk_f = capture_fn() if callable(capture_fn) else None
                    if chk_f is not None and getattr(chk_f, "ndim", 0) == 3 and getattr(chk_f, "size", 0) > 0:
                        oc_chk, pr_chk = segment_coastal_scene(chk_f, tracker=tracker)
                        steer_chk = extend_ocean_with_surf(chk_f, oc_chk, pier_mask=pr_chk)
                        coast_chk = analyze_coastline(
                            chk_f,
                            ocean_side,
                            desired_offset_px=desired_offset_px,
                            ocean_mask=steer_chk,
                        )
                        off_lane_inland = (
                            coast_chk.ocean_ratio < 0.14
                            or coast_chk.steer_err_x is None
                            or (ocean_side == "left" and coast_chk.steer_err_x < -85.0)
                            or (ocean_side == "right" and coast_chk.steer_err_x > 85.0)
                        )
                        if off_lane_inland:
                            need_seaward_return = True
                if need_seaward_return:
                    if stage_idx >= 1:
                        self._return_seaward_after_bypass(
                            runtime,
                            adapter,
                            ocean_side,
                            desired_offset_px=desired_offset_px,
                            tracker=tracker,
                        )
                    else:
                        self._return_seaward_after_bypass(
                            runtime,
                            adapter,
                            ocean_side,
                            desired_offset_px=desired_offset_px,
                            tracker=tracker,
                            max_duration_s=1.2,
                        )
                    if runtime.stopped:
                        return 0
                return stage_idx + 1
            if inland_blocked_deep:
                return _abort_and_recover("stalled")

        return _abort_and_recover("stalled")

    def _try_inland_edge_nudge_v0117(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        ocean_side: str,
        *,
        tracker: CoastalAdaptiveTracker | None = None,
    ) -> bool:
        """v0.1.17 原版单步内陆轻绕：后退半步 → 内陆横移 → 轻转 55px → 沿新线前走 0.85s，任一步丢海/受阻即退回掉头。"""
        adapter.release()
        inland_key = "right" if ocean_side == "left" else "left"
        inland_yaw = 55 if ocean_side == "left" else -55

        res = self._walk_guarded(
            runtime,
            adapter,
            ("backward", inland_key),
            0.30,
            ocean_side=ocean_side,
            tracker=tracker,
            stop_if_ocean_lost=True,
        )
        if runtime.stopped or res != "done":
            return False

        res = self._walk_guarded(
            runtime,
            adapter,
            (inland_key,),
            0.35,
            ocean_side=ocean_side,
            tracker=tracker,
            stop_if_ocean_lost=True,
        )
        if runtime.stopped or res != "done":
            return False

        relative_camera(runtime.controller, inland_yaw, 0)
        runtime.sleep(0.06)
        if runtime.stopped:
            return False

        res = self._walk_guarded(
            runtime,
            adapter,
            ("forward",),
            0.85,
            ocean_side=ocean_side,
            tracker=tracker,
            stop_if_ocean_lost=True,
        )
        return (not runtime.stopped) and res == "done"

    def run(self, context, argv):
        runtime = Runtime(context)
        fishing_vision = FishingVision(fullscreen=runtime.display_profile == DisplayProfile.FULLSCREEN)
        coastal_vision = CoastalVision()
        adaptive_tracker = CoastalAdaptiveTracker()
        detector = DialogueDetector(vertical_scale_fn=lambda: runtime.capture_vertical_scale)
        food_vision = FoodVision()
        sampler = CoastalSampleCollector(controller=runtime.controller)
        adapter = runtime._foreground_input()

        params = parse_custom_param(argv.custom_action_param)
        node_name = str(getattr(argv, "node_name", "") or "")
        pier_shuttle_test = bool(params.get("pier_shuttle_test", False)) or node_name == "MaaPetit_PierBypassTest"
        patrol_only = pier_shuttle_test or bool(params.get("patrol_only", False)) or node_name == "MaaPetit_CoastalPatrolTest"
        shuttle_post_pass_s = max(0.8, min(12.0, float(params.get("shuttle_post_pass_s", 2.5))))
        if pier_shuttle_test:
            sampler = type(
                "_NoopSampler",
                (),
                {
                    "submit": staticmethod(lambda *a, **kw: None),
                    "maybe_capture_lighting_shift": staticmethod(lambda *a, **kw: None),
                },
            )()
        patrol_profile = _normalize_patrol_profile(params.get("patrol_profile", "contour_2d"))
        use_contour_2d = patrol_profile in ("contour_2d", "contour_2d_walk")
        legacy_v0117 = patrol_profile == "v0117"
        legacy_steering = patrol_profile in ("v0117", "v0118")
        enable_sprint = patrol_profile in ("current", "contour_2d")
        stop_policy = parse_fishing_stop_policy(params, mode="coastal", patrol_only=patrol_only)
        if stop_policy.is_invalid_custom:
            runtime.log("已启用自定义停止条件，但未设置有效的钓获条数或最长执行时长，海岸巡逻自动钓鱼安全停止。")
            return False
        bite_timeout = max(8.0, min(40.0, float(params.get("bite_timeout", 18.0))))
        reel_timeout = max(15.0, min(60.0, float(params.get("reel_timeout", 45.0))))
        auto_eat = False if patrol_only else bool(params.get("auto_eat", True))
        record_harvest = False if patrol_only else bool(params.get("record_harvest", True))
        auto_claim_footprints = False if patrol_only else bool(params.get("auto_claim_footprints", False))
        footprints_vision = CollectionAssistVision() if auto_claim_footprints else None
        footprints_state = HudFootprintsClaimState()
        target_quality = normalize_fish_target_quality(params.get("target_quality", "all"))
        desired_offset_px = max(-40.0, min(260.0, float(params.get("coast_offset_px", 45.0))))
        allow_start_map_return = False if legacy_steering else bool(params.get("allow_start_map_return", False))

        if not patrol_only:
            if not fishing_vision.bite_ready:
                runtime.log("缺少咬钩图标模板 resource/image/fishing/bite_icon.png，无法启动海岸巡逻钓鱼。")
                return False
            if not coastal_vision.reticle_ready:
                runtime.log("缺少抛竿落点模板 resource/image/fishing/cast_bobber_*.png，无法启动海岸巡逻钓鱼。")
                return False

        stop_ctrl = FishingStopController(stop_policy)
        stop_ctrl.start()

        if pier_shuttle_test:
            runtime.log(
                f"开始木码头往返绕行测试（仅在码头两侧往返绕行、不钓鱼；过码头后续行 {shuttle_post_pass_s:.1f}s 自动掉头折返）……"
            )
        elif patrol_only:
            profile_label = {
                "contour_2d": "方案一：2D 距离场等高线纯追踪（智能弯道控速）",
                "contour_2d_walk": "方案一：2D 距离场等高线纯追踪（纯步行）",
                "current": "原一维扫描线（含自动奔跑）",
                "no_sprint": "原一维扫描线（关闭自动奔跑，纯步行）",
                "v0118": "v0.1.18 规则（纯步行 + 原版转向 + 分层内陆绕障）",
                "v0117": "完全 v0.1.17 原版巡逻与绕行规则（纯步行）",
            }[patrol_profile]
            runtime.log(f"开始海岸巡逻跑图测试（仅绕海跑图、不钓鱼；规则：{profile_label}）……")
        else:
            target_note = stop_policy.startup_target_note()
            quality_note = (
                " + 仅钓金边高品质鱼"
                if target_quality == "gold_only"
                else (" + 优先金边高品质鱼" if target_quality == "gold_priority" else "")
            )
            eat_note = " + 零饥饿自动吃食物" if (auto_eat and food_vision.ready) else ""
            fp_note = " + 自动领足迹" if (auto_claim_footprints and footprints_vision is not None and footprints_vision.ready) else ""
            runtime.log(f"开始海岸巡逻自动钓鱼（{target_note}，最俯视循海岸线 + 落点闭环瞄准{quality_note}{eat_note}{fp_note}）……")

        fwd_b = adapter.bindings.get("forward")

        casts = 0
        catches = 0
        gold_catches = 0
        eats = 0
        turnarounds = 0
        pier_bypasses = 0
        pier_shuttle_3dof = 0
        pier_shuttle_fallback = 0
        pier_shuttle_blocked = 0
        shuttle_turn_at_walk: float | None = None
        shuttle_initial_flip_done = False
        pier_seen_ticks = 0
        pier_bypass_cooldown_until = 0.0
        ever_saw_coast = False
        sprint_sync = _PatrolSprintSync(runtime, adapter)
        last_patrol_frame = None
        self._cached_player_name: str | None = None
        aim_cancels = 0
        cancel_reasons: Counter[str] = Counter()
        escaped = 0
        misses = 0
        stop_reason = ""
        harvest_counts: Counter[str] = Counter()
        stats_tracker = (
            None
            if patrol_only
            else FishingSessionTracker(
                "coastal",
                record_harvest=record_harvest,
                meta={"target_quality": target_quality},
            )
        )

        walking = False
        walk_time = 0.0
        last_loop_at = task_time.monotonic()
        stall_ticks = 0
        place_warned = False
        lost_coast_ticks = 0
        turn_in_place_ticks = 0
        turn_in_place_yaw_accum = 0
        straight_patrol_ticks = 0
        last_turnaround_walk = -999.0
        last_inland_nudge_walk = -999.0
        quick_stall_streak = 0
        fish_confirm_streak = 0
        fish_miss_grace = 0
        skip_fish_until = 0.0
        prev_motion_frame = None
        prev_motion_at = 0.0
        place_history: list[tuple[float, ShoreFeatures]] = []
        last_place_sample_walk = -1.0
        stall_grace_until = 0.0
        last_bag_check_at = 0.0
        last_incoming_call_check_at = 0.0
        last_network_check_at = 0.0
        network_guard = NetworkReconnectGuard.from_context(getattr(runtime, "context", context), params=params)
        network_error_reason = ""
        self._last_network_error = ""
        last_pitch_keep_at = task_time.monotonic()
        last_fish_seen_at = last_pitch_keep_at
        last_no_fish_hint_at = last_pitch_keep_at
        last_err_x = 0.0
        contour_bump_boost_until = 0.0
        retract_attempts = 0
        rejected_verify_count = 0

        def _sync_sprint(cur_frame, cur_now: float, *, want: bool) -> None:
            if not enable_sprint:
                return
            sprint_sync.sync(cur_frame, cur_now, want=want)

        def _brake_live_sprint() -> None:
            if not enable_sprint:
                return
            if not runtime.stopped:
                try:
                    sprint_sync.brake_live(task_time.monotonic())
                except Exception:
                    pass

        def retry_candidates(frame):
            fishes = detect_fish_shadows(frame, max_y=COASTAL_FISH_MAX_Y, tracker=adaptive_tracker)
            return (fish for fish in fishes if self._is_reachable_fish(fish))

        def _stop_walking() -> None:
            nonlocal walking
            if walking:
                _safe_release_binding(adapter, fwd_b)
                walking = False

        def _check_stop_reached() -> str | None:
            nonlocal stop_reason
            reason = stop_ctrl.check(catches)
            if reason is not None:
                _stop_walking()
                stop_reason = reason
                runtime.log(f"已满足停止条件（{reason}），海岸巡逻自动钓鱼安全收尾。")
            return reason

        def _summary(ending: str) -> str:
            reason_tag = "" if ending == "已停止" else format_stop_reason_tag(stop_reason)
            gold_note_end = f"（含金边 {gold_catches} 次）" if gold_catches > 0 else ""
            eat_note_end = f"，自动进食 {eats} 次" if eats > 0 else ""
            fp_note_end = f"，顺手领足迹 {footprints_state.total_claimed} 项" if footprints_state.total_claimed > 0 else ""
            turn_note_end = f"，折返 {turnarounds} 次" if turnarounds > 0 else ""
            harvest_summary = format_harvest_summary(harvest_counts, catches, fish_rarity=stats_tracker.fish_rarity)
            harvest_note = f"；渔获统计：{harvest_summary}" if harvest_summary else ""
            return (
                f"海岸巡逻自动钓鱼{ending}{reason_tag}：共抛竿 {casts} 次，完成收竿 {catches} 次"
                f"{gold_note_end}{turn_note_end}{eat_note_end}{fp_note_end}{harvest_note}。"
            )

        try:
            # Auto-equip fishing rod via Tab tool wheel if holding another tool at startup.
            if not patrol_only and not ensure_fishing_rod_equipped(runtime, adapter, fishing_vision):
                return False
            if runtime.stopped:
                return False

            if auto_claim_footprints and footprints_vision is not None:
                maybe_claim_hud_footprints(
                    runtime,
                    runtime.capture(),
                    footprints_vision,
                    footprints_state,
                    adapter=adapter,
                    now_fn=task_time.monotonic,
                )
                if runtime.stopped:
                    return False

            # Lock camera down to full top-down angle (generous stroke for low-DPI mice) and detect initial ocean side.
            self._pitch_to_top_down(runtime, adapter, steps=12, dy_step=240)
            if runtime.stopped:
                return False

            init_frame = runtime.capture()
            init_net = network_guard.check_and_recover(
                runtime,
                init_frame,
                fishing_vision=fishing_vision,
                adapter=adapter,
                require_visual_hint=True,
                dismiss_overlay_fn=lambda img: bool(dismiss_fishing_blocking_popup(runtime, img)[0]),
            )
            if init_net.fatal:
                network_error_reason = init_net.message
                stop_reason = init_net.message
                return False
            if init_net.status == "stopped" or runtime.stopped:
                return False
            if init_net.recovered:
                if not patrol_only and not ensure_fishing_rod_equipped(runtime, adapter, fishing_vision):
                    return False
                self._pitch_to_top_down(runtime, adapter, steps=6, dy_step=200)
                init_frame = runtime.capture()
            init_hud_checkable = bool(
                getattr(fishing_vision, "tool_tab_ready", False)
                if patrol_only
                else (
                    getattr(fishing_vision, "tool_tab_ready", False)
                    or getattr(fishing_vision, "rod_action_ready", False)
                )
            )
            if has_fishing_social_popup(init_frame) or (
                init_hud_checkable and not is_idle_hud(fishing_vision, init_frame)
            ):
                pop_res = dismiss_fishing_blocking_popup(runtime, init_frame)
                cleared_init = pop_res[0] if isinstance(pop_res, tuple) else bool(pop_res)
                if cleared_init and not runtime.stopped:
                    self._pitch_to_top_down(runtime, adapter, steps=3, dy_step=180)
                    init_frame = runtime.capture()
            init_ocean = segment_open_ocean(init_frame, tracker=adaptive_tracker)
            ocean_side = detect_ocean_side(init_frame, ocean_mask=init_ocean)
            matched_startup_frame = init_frame
            if ocean_side is None:
                # Player may be facing inland or starting slightly back from the shoreline:
                # run in-place 360 deg top-down scan (with weak-edge/surf capture) first, then
                # gently pitch up for a sky-filtered 360 deg horizon scan to walk straight to sea.
                def _startup_seg(f):
                    return (segment_open_ocean(f, tracker=adaptive_tracker), None)

                for raised_scan in (False, True):
                    if runtime.stopped:
                        return False
                    adapter.check()
                    scan_side, scan_ok, scan_frame = self._scan_360_in_place(
                        runtime,
                        adapter,
                        scan_sign=1,
                        fallback_side="right",
                        raised=raised_scan,
                        tracker=adaptive_tracker,
                        segment_fn=_startup_seg,
                    )
                    if scan_ok and scan_side is not None:
                        ocean_side = scan_side
                        if scan_frame is not None:
                            matched_startup_frame = scan_frame
                        break
            if ocean_side is None and allow_start_map_return and not runtime.stopped and not stop_ctrl.is_duration_reached():
                runtime.log("开局原地 360° 未识别到深海（已显式开启开局地图返海），尝试定位并返回海边……", detail=True)
                map_side, map_ok, updated_name = return_to_coast_via_map(
                    runtime,
                    adapter,
                    player_name=self._cached_player_name,
                    segment_fn=lambda f: segment_coastal_scene(f, tracker=adaptive_tracker)[0],
                    label="海岸巡逻自动钓鱼",
                    **_tracker_px_per_deg_kwargs(adaptive_tracker),
                )
                if updated_name:
                    self._cached_player_name = updated_name
                if map_ok and map_side is not None:
                    ocean_side = map_side
                    matched_startup_frame = runtime.capture()
            if ocean_side is None:
                sampler.submit(init_frame, "ocean_not_found", meta={"frame_kind": "startup"}, priority=True)
                runtime.log(
                    "附近未检测到海岸，若当前位于城内或淡水钓点请先前往海边后再启动海岸巡逻"
                    "（淡水河塘请改用「定点自动钓鱼」，星空街市请使用「星空街市绕桥自动钓鱼」）。"
                )
                return False
            ever_saw_coast = True
            sampler.submit(matched_startup_frame, "startup_ocean", meta={"frame_kind": "startup", "ocean_side": ocean_side})
            side_cn = "左侧" if ocean_side == "left" else "右侧"
            runtime.log(f"已锁定最俯视视角，检测到海面位于画面{side_cn}，开始沿海岸线巡逻。", detail=True)
            last_loop_at = task_time.monotonic()
            last_fish_seen_at = last_loop_at
            last_no_fish_hint_at = last_loop_at
            stall_grace_until = last_loop_at + 2.0
            consecutive_skip_ticks = 0
            hidden_hud_miss_streak = 0
            blurred_rod_occluded_streak = 0
            hidden_hud_diag_logged = False

            while not runtime.stopped:
                if _check_stop_reached() is not None:
                    break

                adapter.check()
                frame = runtime.capture()
                last_patrol_frame = frame
                now = task_time.monotonic()
                dt_loop = max(0.0, min(0.5, now - last_loop_at))
                last_loop_at = now
                if walking:
                    walk_time += dt_loop

                # 0. Network disconnect / fluctuation auto-reconnect guard (<0.3ms visual check).
                if (now - last_network_check_at) >= 1.0:
                    last_network_check_at = now
                    net_res = network_guard.check_and_recover(
                        runtime,
                        frame,
                        fishing_vision=fishing_vision,
                        adapter=adapter,
                        require_visual_hint=True,
                        dismiss_overlay_fn=lambda img: bool(dismiss_fishing_blocking_popup(runtime, img)[0]),
                    )
                    if net_res.fatal:
                        _sync_sprint(frame, now, want=False)
                        _stop_walking()
                        network_error_reason = net_res.message
                        stop_reason = net_res.message
                        break
                    if net_res.status == "stopped" or runtime.stopped:
                        return False
                    if net_res.recovered:
                        _stop_walking()
                        if not patrol_only and not ensure_fishing_rod_equipped(runtime, adapter, fishing_vision):
                            return False
                        self._pitch_to_top_down(runtime, adapter, steps=6, dy_step=200)
                        retract_attempts = 0
                        hidden_hud_miss_streak = 0
                        hidden_hud_diag_logged = False
                        consecutive_skip_ticks = 0
                        stall_ticks = 0
                        lost_coast_ticks = 0
                        turn_in_place_ticks = 0
                        turn_in_place_yaw_accum = 0
                        fish_confirm_streak = 0
                        prev_motion_frame = None
                        place_history.clear()
                        place_warned = False
                        stall_grace_until = task_time.monotonic() + 2.5
                        continue

                # 1. Periodic bag full / rod durability stop guard (scoped to toast ROI to avoid full-screen OCR stalls).
                if (not patrol_only) and now - last_bag_check_at >= 3.0:
                    last_bag_check_at = now
                    if runtime.find_text(BAG_FULL_KEYWORDS, roi=CENTER_TOAST_ROI, frame=frame, ignore_case=True) is not None:
                        runtime.log("检测到背包已满或钓具状态提示，海岸巡逻钓鱼安全停止。")
                        break

                # 2. Dismiss lingering catch/dialogue bubble or "还不是很饿" overeat confirmation choice.
                d_hit = detector.detect(frame)
                if d_hit is not None:
                    if walking:
                        adapter._up(fwd_b)
                        walking = False
                    if d_hit.kind == "choice" and dismiss_overeat_confirm(runtime, frame):
                        consecutive_skip_ticks = 0
                        prev_motion_frame = None
                        place_history.clear()
                        place_warned = False
                        stall_grace_until = task_time.monotonic() + 2.0
                        continue
                    consecutive_skip_ticks += 1
                    if consecutive_skip_ticks >= 3:
                        # If repeated skip keys didn't clear the overlay (e.g. warm-colored monthly-card modal
                        # falsely matching DialogueDetector), attempt full blocking-popup dismissal instead of looping F.
                        pop_d = dismiss_fishing_blocking_popup(runtime, frame)
                        cleared_d = pop_d[0] if isinstance(pop_d, tuple) else bool(pop_d)
                        if cleared_d:
                            consecutive_skip_ticks = 0
                            hidden_hud_miss_streak = 0
                            hidden_hud_diag_logged = False
                            if not runtime.stopped:
                                self._pitch_to_top_down(runtime, adapter, steps=2, dy_step=160)
                            prev_motion_frame = None
                            place_history.clear()
                            place_warned = False
                            stall_grace_until = task_time.monotonic() + 2.5
                            continue
                    runtime.press_key("skip", post_delay=0.45)
                    prev_motion_frame = None
                    place_history.clear()
                    place_warned = False
                    continue
                consecutive_skip_ticks = 0

                # 2.1 Auto-dismiss top-right incoming friend-call capsule (1.5s throttled, <0.1ms OpenCV).
                if (now - last_incoming_call_check_at) >= 1.5:
                    last_incoming_call_check_at = now
                    call_xy = detect_incoming_call_popup(frame)
                    if call_xy is not None:
                        if walking:
                            adapter._up(fwd_b)
                            walking = False
                        runtime.log("检测到右上角「友邻来电」弹窗，自动按住 Alt 点击挂断恢复巡逻。")
                        runtime.click(call_xy[0], call_xy[1], post_delay=0.45, hold_alt=True)
                        if runtime.stopped:
                            return False
                        self._pitch_to_top_down(runtime, adapter, steps=2, dy_step=160)
                        prev_motion_frame = None
                        turn_in_place_ticks = 0
                        turn_in_place_yaw_accum = 0
                        stall_grace_until = task_time.monotonic() + 2.0
                        continue

                # 3. Guard against blocking popups (06:00 monthly card / friend summary / overeat confirm) or lingering cast line
                #    BEFORE inspecting hunger HUD so a full-screen monthly-card modal can never trigger false zero-hunger stop.
                hud_checkable = bool(
                    getattr(fishing_vision, "tool_tab_ready", False)
                    if patrol_only
                    else (
                        getattr(fishing_vision, "tool_tab_ready", False)
                        or getattr(fishing_vision, "rod_action_ready", False)
                    )
                )
                friend_popup_hint = has_fishing_social_popup(frame)
                # Guard against translucent/blurred modals (e.g. monthly card) where the blurred Tab
                # icon still satisfies `is_tool_visible` while the crisp idle rod icon disappears.
                if (
                    not patrol_only
                    and getattr(fishing_vision, "tool_tab_ready", False)
                    and getattr(fishing_vision, "rod_action_ready", False)
                    and callable(getattr(fishing_vision, "is_fishing_rod_equipped", None))
                    and fishing_vision.is_tool_visible(frame)
                    and not fishing_vision.is_fishing_rod_equipped(frame)
                ):
                    blurred_rod_occluded_streak += 1
                else:
                    blurred_rod_occluded_streak = 0
                blurred_modal_hint = blurred_rod_occluded_streak >= 4
                if (hud_checkable and not is_idle_hud(fishing_vision, frame)) or friend_popup_hint or blurred_modal_hint:
                    _sync_sprint(frame, now, want=False)
                    if walking:
                        adapter._up(fwd_b)
                        walking = False
                    runtime.sleep(0.22)
                    rechk = runtime.capture()
                    if not runtime.stopped and self._dismiss_stuck_map_overlay(runtime, rechk):
                        hidden_hud_miss_streak = 0
                        hidden_hud_diag_logged = False
                        prev_motion_frame = None
                        stall_ticks = 0
                        lost_coast_ticks = 0
                        fish_confirm_streak = 0
                        stall_grace_until = task_time.monotonic() + 2.0
                        continue
                    rechk_friend_popup = has_fishing_social_popup(rechk)
                    if (
                        not runtime.stopped
                        and detector.detect(rechk) is None
                        and (not is_idle_hud(fishing_vision, rechk) or rechk_friend_popup or blurred_modal_hint)
                    ):
                        pop_res = dismiss_fishing_blocking_popup(runtime, rechk)
                        cleared = pop_res[0] if isinstance(pop_res, tuple) else bool(pop_res)
                        if cleared:
                            if not runtime.stopped:
                                self._pitch_to_top_down(runtime, adapter, steps=2, dy_step=160)
                            retract_attempts = 0
                            hidden_hud_miss_streak = 0
                            blurred_rod_occluded_streak = 0
                            hidden_hud_diag_logged = False
                            stall_ticks = 0
                            lost_coast_ticks = 0
                            turn_in_place_ticks = 0
                            turn_in_place_yaw_accum = 0
                            fish_confirm_streak = 0
                            prev_motion_frame = None
                            place_history.clear()
                            place_warned = False
                            stall_grace_until = task_time.monotonic() + 2.5
                            continue
                        if patrol_only or is_idle_hud(fishing_vision, rechk):
                            hidden_hud_miss_streak = 0
                            blurred_rod_occluded_streak = 0
                            continue
                        # Only click LMB to retract when the shifted active-cast rod icon confirms
                        # the line is actually in the water; never click during eating/UI fade animations
                        # (which would accidentally cast an idle rod and trigger a cast/retract loop).
                        if not is_cast_line_active(fishing_vision, rechk):
                            hidden_hud_miss_streak += 1
                            if hidden_hud_miss_streak == 12 and not hidden_hud_diag_logged:
                                hidden_hud_diag_logged = True
                                fallback_net = network_guard.check_and_recover(
                                    runtime,
                                    rechk,
                                    fishing_vision=fishing_vision,
                                    adapter=adapter,
                                    force_ocr=True,
                                    dismiss_overlay_fn=lambda img: bool(dismiss_fishing_blocking_popup(runtime, img)[0]),
                                )
                                if fallback_net.fatal:
                                    network_error_reason = fallback_net.message
                                    stop_reason = fallback_net.message
                                    break
                                if fallback_net.status == "stopped" or runtime.stopped:
                                    return False
                                if fallback_net.recovered:
                                    if not patrol_only and not ensure_fishing_rod_equipped(runtime, adapter, fishing_vision):
                                        return False
                                    self._pitch_to_top_down(runtime, adapter, steps=6, dy_step=200)
                                    hidden_hud_miss_streak = 0
                                    hidden_hud_diag_logged = False
                                    prev_motion_frame = None
                                    place_history.clear()
                                    place_warned = False
                                    stall_grace_until = task_time.monotonic() + 2.5
                                    continue
                                runtime.log("检测到主界面工具栏持续被遮挡且未匹配已知弹窗，正在继续等待界面恢复……")
                                if callable(getattr(runtime, "diagnostic", None)):
                                    runtime.diagnostic("coastal_hidden_hud_stuck", "主界面工具栏持续被未知界面遮挡")
                            runtime.sleep(0.25)
                            continue
                        hidden_hud_miss_streak = 0
                        retract_attempts += 1
                        runtime.log("检测到鱼线仍处于抛出状态，先自动收竿再继续巡逻。", detail=True)
                        retracted = retract_cast_and_wait(
                            runtime, adapter, fishing_vision, timeout_s=2.6, retries=1
                        )
                        if retracted:
                            retract_attempts = 0
                        elif retract_attempts >= 2:
                            # If clicking still didn't restore the idle HUD (e.g. cast animation
                            # just landed or UI momentarily hid HUD), pause briefly then allow retry
                            # instead of deadlocking forever.
                            runtime.sleep(1.2)
                            retract_attempts = 0
                        prev_motion_frame = None
                        stall_ticks = 0
                        fish_confirm_streak = 0
                        continue
                else:
                    retract_attempts = 0
                    hidden_hud_miss_streak = 0
                    hidden_hud_diag_logged = False

                # 4. Pre-patrol zero-hunger check.
                if not patrol_only:
                    can_cont, eat_inc, frame = self._ensure_stamina(
                        runtime,
                        adapter,
                        food_vision,
                        frame,
                        auto_eat=auto_eat,
                        fishing_vision=fishing_vision,
                        dialogue_detector=detector,
                    )
                    # `_ensure_stamina` 内部一旦调用过 `adapter.release()`（即便取消「还不是很饿」返回 eat_inc==0），
                    # 必须同步将 `walking` 置 False，防止外层误以为仍在按住前进键导致状态失步。
                    if getattr(self, "_last_ensure_stamina_released", False):
                        walking = False
                    eats += eat_inc
                    if not can_cont:
                        break
                    if eat_inc > 0:
                        walking = False
                        prev_motion_frame = None
                        place_history.clear()
                        place_warned = False
                        stall_ticks = 0
                        # Allow eating animation to finish (it temporarily hides Tab) before
                        # checking for lingering casts or walking stall.
                        stall_grace_until = task_time.monotonic() + 3.2
                        if fishing_vision.tool_tab_ready or fishing_vision.rod_action_ready:
                            eat_settle_until = task_time.monotonic() + 1.8
                            while task_time.monotonic() < eat_settle_until and not runtime.stopped:
                                if is_idle_hud(fishing_vision, frame):
                                    break
                                runtime.sleep(0.15)
                                frame = runtime.capture()
                        continue

                # 5. Non-blocking periodic downward pitch keep-down (never stops walking or loops on bright surf foam).
                if now - last_pitch_keep_at >= 6.0:
                    relative_camera(runtime.controller, 0, 120)
                    last_pitch_keep_at = now

                ocean, pier_mask = segment_coastal_scene(frame, tracker=adaptive_tracker)
                if adaptive_tracker.last_ocean_mode == "ema_tracked" and adaptive_tracker.fallback_streak == 1:
                    runtime.log(
                        f"当前海面处于光照过渡带，已切换跨帧 EMA 连续追踪（V≈{adaptive_tracker.ema_v:.0f}）。",
                        detail=True,
                    )
                sampler.maybe_capture_lighting_shift(frame)

                # 6. Scan open ocean for castable fish shadows (skipped in patrol-only test mode).
                raw_fishes = (
                    detect_fish_shadows(
                        frame,
                        ocean_mask=ocean,
                        max_y=COASTAL_FISH_MAX_Y,
                        tracker=adaptive_tracker,
                        pier_mask=pier_mask,
                    )
                    if (not patrol_only) and now >= skip_fish_until
                    else []
                )
                fishes = select_fish_shadows(raw_fishes, target_quality=target_quality)
                castable = [
                    f
                    for f in fishes
                    if 130.0 <= f.cy <= COASTAL_FISH_MAX_Y and f.dist_to_player <= 515.0
                ]
                if castable:
                    _sync_sprint(frame, now, want=False)
                    best_fish = castable[0]
                    # If fish is still far ahead near top of screen, keep walking closer first.
                    if best_fish.cy >= 180.0 or best_fish.dist_to_player <= 400.0:
                        fish_miss_grace = 0
                        fish_confirm_streak += 1
                        if fish_confirm_streak == 1:
                            # Stop walking on the first close sighting so momentum & steering
                            # don't carry the player past the fish before frame 2 confirms it.
                            if walking and (best_fish.cy >= 230.0 or best_fish.dist_to_player <= 400.0):
                                adapter._up(fwd_b)
                                walking = False
                                runtime.sleep(0.08)
                                continue
                        if fish_confirm_streak >= 2:
                            fish_confirm_streak = 0
                            fish_miss_grace = 0
                            if walking:
                                adapter._up(fwd_b)
                                walking = False

                            if _check_stop_reached() is not None:
                                break
                            verified_fish, verify_yaw = self._verify_fish_multi_angle(
                                runtime,
                                adapter,
                                ocean_side,
                                best_fish,
                                target_quality=target_quality,
                                tracker=adaptive_tracker,
                            )
                            if runtime.stopped:
                                return False
                            if _check_stop_reached() is not None:
                                break
                            verify_note = adaptive_tracker.record_verify_result(
                                verified=verified_fish is not None,
                                candidate=best_fish,
                                now=task_time.monotonic(),
                            )
                            if verify_note:
                                runtime.log(verify_note, detail=True)
                            if verified_fish is None:
                                rejected_verify_count += 1
                                runtime.log("换视角二次确认未见符合条件的鱼影（疑似水面反光或目标游走），继续沿海岸巡逻。", detail=True)
                                skip_fish_until = task_time.monotonic() + 0.55
                                prev_motion_frame = None
                                continue
                            best_fish = verified_fish
                            last_fish_seen_at = task_time.monotonic()
                            last_no_fish_hint_at = last_fish_seen_at
                            rejected_verify_count = 0
                            pre_aim_frame = runtime.capture()
                            if best_fish.is_gold:
                                gold_meta = {
                                    "frame_kind": "pre_aim",
                                    "target_xy": [round(float(best_fish.cx), 1), round(float(best_fish.cy), 1)],
                                    "box": [int(v) for v in best_fish.box],
                                    "source": str(best_fish.source),
                                    "is_gold": True,
                                    "ocean_side": ocean_side,
                                }
                                if best_fish.source in ("ai_fish", "ai_gold"):
                                    gold_meta["ai_conf"] = round(float(best_fish.peak_contrast) / 100.0, 3)
                                sampler.submit(pre_aim_frame, "gold_fish", meta=gold_meta, priority=True)

                            gold_tag = "金边高品质" if best_fish.is_gold else ""
                            runtime.log(
                                f"多视角确认{gold_tag}鱼影（位置 {int(best_fish.cx)},{int(best_fish.cy)}，面积 {best_fish.area_px}），开始闭环瞄准抛竿。",
                                detail=True,
                            )
                            exhausted_recoveries = 0
                            recast_used = False
                            while True:
                                if stop_ctrl.is_duration_reached():
                                    outcome, recovery_frame = "duration_reached", None
                                    break
                                aim_res = aim_and_cast_reticle(
                                    runtime,
                                    adapter,
                                    coastal_vision,
                                    fishing_vision,
                                    mode="strict",
                                    initial_target=best_fish,
                                    ocean_side=ocean_side,
                                    target_quality=target_quality,
                                    tracker=adaptive_tracker,
                                    abort_check=stop_ctrl.make_duration_abort_check(),
                                )
                                if aim_res.status == "stopped" or runtime.stopped:
                                    return False
                                if aim_res.status == "cancelled" and aim_res.cancel_reason == "duration_reached":
                                    outcome, recovery_frame = "duration_reached", None
                                    break
                                if aim_res.status in ("cancelled", "stamina"):
                                    outcome, recovery_frame = aim_res.status, aim_res.frame
                                else:
                                    outcome, recovery_frame = self._finish_cast_and_reel(
                                        runtime,
                                        adapter,
                                        fishing_vision,
                                        detector,
                                        food_vision,
                                        bite_timeout=bite_timeout,
                                        reel_timeout=reel_timeout,
                                        record_harvest=record_harvest,
                                        harvest_counts=harvest_counts,
                                        cast_idx=casts + 1,
                                        drop_xy=aim_res.drop_xy,
                                        tracker=adaptive_tracker,
                                        detect_reticle=(
                                            (lambda img: detect_runtime_reticle(coastal_vision, runtime, img))
                                            if coastal_vision.reticle_ready
                                            else None
                                        ),
                                        duration_expired_fn=(
                                            stop_ctrl.is_duration_reached
                                            if stop_policy.max_duration_seconds > 0.0
                                            else None
                                        ),
                                        network_guard=network_guard,
                                    )
                                if outcome in ("duration_reached", "network_failed", "network_recovered"):
                                    break
                                if outcome == "stamina":
                                    if stop_ctrl.is_duration_reached():
                                        outcome = "duration_reached"
                                        break
                                    recovered, ate, exhausted_recoveries = self._try_fallback_eat(
                                        runtime,
                                        food_vision,
                                        recovery_frame,
                                        auto_eat=auto_eat,
                                        exhausted_recoveries=exhausted_recoveries,
                                        reason="抛竿时检测到角色没有力气",
                                        fishing_vision=fishing_vision,
                                        adapter=adapter,
                                        dialogue_detector=detector,
                                    )
                                    if runtime.stopped:
                                        return False
                                    if not recovered:
                                        outcome = "stop"
                                        break
                                    if ate:
                                        eats += 1
                                    runtime.log("体力已恢复，原地重新确认刚才的鱼影。", detail=True)
                                    refreshed = reacquire_nearby_fish(runtime, best_fish, retry_candidates)
                                    if refreshed is None:
                                        outcome = "target_lost"
                                        break
                                else:
                                    if outcome != "cancelled":
                                        casts += 1
                                    if outcome == "stopped" or runtime.stopped:
                                        return False
                                    aim_extra_meta = {
                                        "target_quality": target_quality,
                                        "ocean_side": ocean_side,
                                        "ocean_mode": adaptive_tracker.last_ocean_mode,
                                    }
                                    adapt_note = adaptive_tracker.record_aim_outcome(
                                        aim_res,
                                        candidate=best_fish,
                                        now=task_time.monotonic(),
                                    )
                                    if adapt_note:
                                        runtime.log(adapt_note, detail=True)
                                    if (
                                        recast_used
                                        or outcome not in ("escaped", "miss")
                                        or recovery_frame is None
                                        or stop_ctrl.is_duration_reached()
                                    ):
                                        break
                                    refreshed = reacquire_nearby_fish(
                                        runtime, best_fish, retry_candidates,
                                        first_frame=recovery_frame, search_radius_px=RECAST_SEARCH_RADIUS_PX,
                                    )
                                    if refreshed is None:
                                        break
                                    recast_used = True
                                    if outcome == "escaped":
                                        escaped += 1
                                    else:
                                        misses += 1
                                    submit_aim_samples(
                                        sampler,
                                        aim_res,
                                        pre_aim_frame=pre_aim_frame,
                                        target=best_fish,
                                        bite_outcome=outcome,
                                        extra_meta=aim_extra_meta,
                                    )
                                    runtime.log(f"第 {casts} 竿收竿后重新找到附近鱼影，原地补抛。", detail=True)
                                best_fish, pre_aim_frame = refreshed

                            last_bag_check_at = 0.0
                            prev_motion_frame = None
                            place_history.clear()
                            place_warned = False
                            stall_ticks = 0
                            lost_coast_ticks = 0
                            if outcome == "stopped" or runtime.stopped:
                                return False
                            if outcome == "network_failed":
                                network_error_reason = self._last_network_error or "网络断线重连失败"
                                stop_reason = network_error_reason
                                break
                            if outcome == "network_recovered":
                                if not patrol_only and not ensure_fishing_rod_equipped(runtime, adapter, fishing_vision):
                                    return False
                                self._pitch_to_top_down(runtime, adapter, steps=6, dy_step=200)
                                retract_attempts = 0
                                hidden_hud_miss_streak = 0
                                hidden_hud_diag_logged = False
                                stall_grace_until = task_time.monotonic() + 2.5
                                continue
                            if outcome == "duration_reached":
                                stop_reason = stop_ctrl.duration_reason_label()
                                runtime.log(f"已满足停止条件（{stop_reason}），海岸巡逻自动钓鱼安全收尾。")
                                break
                            if outcome in ("stop", "target_lost"):
                                if verify_yaw:
                                    relative_camera(runtime.controller, -verify_yaw, 0)
                                    runtime.sleep(0.08)
                                if outcome == "stop":
                                    stop_reason = "体力不足，未能恢复抛竿"
                                    break
                                runtime.log("进食后附近未找到原鱼影，继续沿岸搜索。", detail=True)
                                stall_grace_until = task_time.monotonic() + 2.5
                                continue
                            if aim_res.status != "hit_cast":
                                submit_aim_samples(
                                    sampler,
                                    aim_res,
                                    pre_aim_frame=pre_aim_frame,
                                    target=best_fish,
                                    extra_meta=aim_extra_meta,
                                )
                            if outcome == "cancelled":
                                aim_cancels += 1
                                cancel_reasons[str(aim_res.cancel_reason or "timeout")] += 1
                                if verify_yaw:
                                    relative_camera(runtime.controller, -verify_yaw, 0)
                                    runtime.sleep(0.08)
                                # Resume scanning quickly after transient reticle loss; walk past
                                # confirmed static misses or unreachable targets before re-attempting.
                                skip_fish_until = task_time.monotonic() + _cancel_fish_cooldown_s(
                                    aim_res.cancel_reason
                                )
                                continue

                            c_name, c_rarity, c_badge_bgr = getattr(self, "_last_catch_info", (None, None, None))
                            submit_aim_samples(
                                sampler,
                                aim_res,
                                pre_aim_frame=pre_aim_frame,
                                target=best_fish,
                                bite_outcome=outcome,
                                catch_name=c_name,
                                catch_rarity=c_rarity,
                                catch_badge_bgr=c_badge_bgr,
                                extra_meta=aim_extra_meta,
                            )
                            if outcome == "caught":
                                catches += 1
                                if best_fish.is_gold:
                                    gold_catches += 1
                                stats_tracker.note_catch_rarity(c_name, c_rarity)
                                if getattr(self, "_last_catch_radiant", False):
                                    stats_tracker.note_catch_radiant(c_name)
                                if getattr(self, "_last_catch_new", False):
                                    stats_tracker.new_catches += 1
                                stats_tracker.sync(
                                    casts=casts,
                                    catches=catches,
                                    gold_catches=gold_catches,
                                    eats=eats,
                                    escaped=escaped,
                                    timeouts=misses,
                                    fish=harvest_counts,
                                    meta={"target_quality": target_quality, "turnarounds": turnarounds},
                                )
                                stats_tracker.flush(force=True)
                            elif outcome == "escaped":
                                escaped += 1
                                # Fish swam away: brief cooldown so if it is still nearby we can re-aim quickly.
                                skip_fish_until = task_time.monotonic() + 0.45
                            else:
                                misses += 1
                                skip_fish_until = task_time.monotonic() + 1.8

                            if _check_stop_reached() is not None:
                                break
                            # Restore coastline yaw & top-down pitch after catch animation before resuming patrol.
                            runtime.sleep(0.45)
                            if verify_yaw:
                                relative_camera(runtime.controller, -verify_yaw, 0)
                                runtime.sleep(0.08)
                            self._pitch_to_top_down(runtime, adapter, steps=3, dy_step=160)
                            if (
                                outcome == "caught"
                                and auto_claim_footprints
                                and footprints_vision is not None
                                and not runtime.stopped
                            ):
                                fp_res = maybe_claim_hud_footprints(
                                    runtime,
                                    runtime.capture(),
                                    footprints_vision,
                                    footprints_state,
                                    adapter=adapter,
                                    now_fn=task_time.monotonic,
                                )
                                if fp_res.triggered and not runtime.stopped:
                                    self._pitch_to_top_down(runtime, adapter, steps=3, dy_step=160)
                                    prev_motion_frame = None
                                    last_loop_at = task_time.monotonic()
                                    last_pitch_keep_at = last_loop_at
                            stall_grace_until = task_time.monotonic() + 2.5
                            continue
                else:
                    if fish_confirm_streak > 0 and fish_miss_grace < 1:
                        fish_miss_grace += 1
                    else:
                        fish_confirm_streak = 0
                        fish_miss_grace = 0

                # 6. Coastline visual-servoing steering (pure pursuit along surf/waterline boundary).
                # Extend deep-ocean mask across attached bright cool-white surf foam for steering
                # only (fish detection still uses the strict deep-water `ocean` mask) so wide sunlit
                # surf bands never steer the player into the invisible water collider.
                steer_ocean = extend_ocean_with_surf(frame, ocean, pier_mask=pier_mask)
                coast = analyze_coastline(
                    frame,
                    ocean_side,
                    desired_offset_px=desired_offset_px,
                    ocean_mask=steer_ocean,
                )
                patrol_adapt_note = adaptive_tracker.record_patrol_tick(
                    now,
                    ocean_ratio=coast.ocean_ratio,
                    had_candidates=bool(raw_fishes) or (now < skip_fish_until),
                )
                if patrol_adapt_note:
                    runtime.log(patrol_adapt_note, detail=True)

                # Periodic actionable diagnostic hint if patrolling for a long stretch without confirming fish.
                if (not patrol_only) and (now - last_fish_seen_at) >= 45.0 and (now - last_no_fish_hint_at) >= 60.0:
                    last_no_fish_hint_at = now
                    quality_label = {
                        "all": "全部鱼影",
                        "gold_priority": "优先金边",
                        "gold_only": "仅钓金边",
                    }.get(target_quality, "全部鱼影")
                    reject_note = (
                        f"，近段二次确认过滤 {rejected_verify_count} 次"
                        if rejected_verify_count > 0
                        else ""
                    )
                    adapt_tag = adaptive_tracker.diagnostic_tag()
                    adapt_suffix = f"，{adapt_tag}" if adapt_tag else ""
                    runtime.log(
                        f"已沿海岸巡逻 {int(now - last_fish_seen_at)}s 暂未确认可抛竿鱼影"
                        f"（当前深海占比 {coast.ocean_ratio * 100:.0f}%，目标策略：{quality_label}{reject_note}{adapt_suffix}）；"
                        "如附近明显有鱼却走过，请确认已关闭 HDR/画面滤镜、将视角滚轮拉远，并确保位于海边沙滩。"
                    )
                    sampler.submit(
                        frame,
                        "lighting_shift",
                        meta={
                            "sub_event": "no_fish_patrol",
                            "frame_kind": "patrol",
                            "no_fish_s": int(now - last_fish_seen_at),
                            "ocean_ratio": round(float(coast.ocean_ratio), 3),
                            "rejected_verify": int(rejected_verify_count),
                            "target_quality": target_quality,
                            "ocean_side": ocean_side,
                        },
                        priority=True,
                    )

                def _do_turnaround(*, sample_frame=None, _streak_updated: bool = False) -> bool:
                    nonlocal walking, ocean_side, turnarounds, lost_coast_ticks, stall_ticks
                    nonlocal turn_in_place_ticks, turn_in_place_yaw_accum, place_warned, prev_motion_frame, stall_grace_until
                    nonlocal last_turnaround_walk, quick_stall_streak
                    if sample_frame is not None:
                        sampler.submit(sample_frame, "turnaround", meta={"frame_kind": "patrol", "ocean_side": ocean_side})
                    # 绕行或平滑掉头失败后可能已耗时数秒，必须抓实时画面检查是否仍在奔跑，绝不复用旧 sample_frame。
                    _brake_live_sprint()
                    walking = False
                    if not _streak_updated:
                        quick_stall_streak = _next_quick_stall_streak(
                            walk_time, last_turnaround_walk, quick_stall_streak
                        )
                        last_turnaround_walk = walk_time
                    ocean_side = self._turn_around(
                        runtime,
                        adapter,
                        ocean_side,
                        desired_offset_px=desired_offset_px,
                        tracker=adaptive_tracker,
                        recovery_level=quick_stall_streak,
                    )
                    turnarounds += 1
                    lost_coast_ticks = 0
                    stall_ticks = 0
                    turn_in_place_ticks = 0
                    turn_in_place_yaw_accum = 0
                    place_history.clear()
                    place_warned = False
                    prev_motion_frame = None
                    stall_grace_until = task_time.monotonic() + 1.8
                    if not getattr(self, "_last_turnaround_found_coast", True) and not runtime.stopped:
                        rec_side, rec_ok = self._reacquire_lost_coast(
                            runtime,
                            adapter,
                            ocean_side,
                            desired_offset_px=desired_offset_px,
                            tracker=adaptive_tracker,
                            allow_map_return=(not legacy_steering) and ever_saw_coast,
                        )
                        if rec_ok and rec_side is not None:
                            ocean_side = rec_side
                            quick_stall_streak = 0
                            stall_grace_until = task_time.monotonic() + 2.0
                            return True
                        if not runtime.stopped:
                            sampler.submit(
                                sample_frame if sample_frame is not None else frame,
                                "ocean_not_found",
                                meta={"sub_event": "lost_coast_abort", "frame_kind": "patrol", "ocean_side": ocean_side},
                                priority=True,
                            )
                            runtime.log("掉头后视野内仍未重新发现海面，海岸巡逻安全停止，避免在障碍物处卡住。")
                        return False
                    return True

                def _turn_with_smooth_fallback(
                    *,
                    sample_frame=None,
                    backoff_s: float = _SMOOTH_TURN_BACKOFF_S,
                    label: str = "海岸尽头障碍",
                ) -> bool:
                    nonlocal walking, ocean_side, turnarounds, lost_coast_ticks, stall_ticks
                    nonlocal turn_in_place_ticks, turn_in_place_yaw_accum, place_warned, prev_motion_frame
                    nonlocal stall_grace_until, last_turnaround_walk, quick_stall_streak
                    if _check_stop_reached() is not None:
                        return False
                    if legacy_steering:
                        return _do_turnaround(sample_frame=sample_frame)
                    _brake_live_sprint()
                    if walking:
                        adapter._up(fwd_b)
                        walking = False
                    turn_in_place_ticks = 0
                    turn_in_place_yaw_accum = 0
                    outcome, new_side, next_streak = self._try_smooth_turn_with_streak(
                        runtime,
                        adapter,
                        ocean_side,
                        desired_offset_px=desired_offset_px,
                        walk_time=walk_time,
                        last_turnaround_walk=last_turnaround_walk,
                        quick_stall_streak=quick_stall_streak,
                        tracker=adaptive_tracker,
                        backoff_s=backoff_s,
                        label=label,
                    )
                    if outcome == "stopped" or runtime.stopped:
                        return False
                    quick_stall_streak = next_streak
                    last_turnaround_walk = walk_time
                    if outcome == "smooth_turned":
                        if sample_frame is not None:
                            sampler.submit(
                                sample_frame,
                                "turnaround",
                                meta={"sub_event": "smooth_turn", "frame_kind": "patrol", "ocean_side": ocean_side},
                            )
                        ocean_side = new_side
                        turnarounds += 1
                        lost_coast_ticks = 0
                        stall_ticks = 0
                        place_history.clear()
                        place_warned = False
                        prev_motion_frame = None
                        stall_grace_until = task_time.monotonic() + 2.0
                        return True
                    return _do_turnaround(sample_frame=sample_frame, _streak_updated=True)

                # 6.5. Proactive wooden-pier bypass: steer inland around approaching piers before bumping & stalling.
                # Enabled in both legacy and 2D contour modes so raised wooden piers/stairs/posts are bypassed
                # cleanly inland instead of hugging the L-shaped stair corner too tightly.
                pier_state = analyze_pier_obstacle(pier_mask)
                if pier_shuttle_test and not pier_state.detected:
                    if shuttle_turn_at_walk is not None and walk_time >= shuttle_turn_at_walk:
                        shuttle_turn_at_walk = None
                        _sync_sprint(frame, now, want=False)
                        if walking:
                            adapter._up(fwd_b)
                            walking = False
                        # Intentional test shuttle turnaround is not a repeated dead-end stall.
                        last_turnaround_walk = -999.0
                        quick_stall_streak = 0
                        runtime.log("已驶离木码头一段距离，自动平滑掉头折返准备下一轮绕码头测试……")
                        if not _turn_with_smooth_fallback(
                            sample_frame=None,
                            backoff_s=0.0,
                            label="往返测试折返点",
                        ):
                            break
                        pier_bypass_cooldown_until = 0.0
                        quick_stall_streak = 0
                        continue
                    if (
                        not shuttle_initial_flip_done
                        and (pier_bypasses + pier_shuttle_blocked) == 0
                        and shuttle_turn_at_walk is None
                        and walk_time >= 12.0
                    ):
                        shuttle_initial_flip_done = True
                        _sync_sprint(frame, now, want=False)
                        if walking:
                            adapter._up(fwd_b)
                            walking = False
                        last_turnaround_walk = -999.0
                        quick_stall_streak = 0
                        runtime.log("开局 12s 内未遇到木码头，自动掉头沿反方向寻找木码头……")
                        if not _turn_with_smooth_fallback(
                            sample_frame=None,
                            backoff_s=0.0,
                            label="开局寻码头折返",
                        ):
                            break
                        pier_bypass_cooldown_until = 0.0
                        quick_stall_streak = 0
                        continue
                if pier_state.detected and now >= pier_bypass_cooldown_until:
                    _sync_sprint(frame, now, want=False)
                    pier_seen_ticks += 1
                    if pier_seen_ticks >= 2:
                        pier_seen_ticks = 0
                        if walking:
                            adapter._up(fwd_b)
                            walking = False
                        runtime.log(
                            f"检测到前方木码头（前方像素 {pier_state.ahead_px // 1000}k），主动向内陆绕行避让。",
                            detail=True,
                        )
                        bypassed = self._bypass_pier_obstacle(
                            runtime,
                            adapter,
                            ocean_side,
                            desired_offset_px=desired_offset_px,
                            tracker=adaptive_tracker,
                            near_feet_px=pier_state.near_feet_px,
                            init_frame=frame,
                            init_ocean=ocean,
                        )
                        if runtime.stopped:
                            return False
                        if not pier_shuttle_test:
                            sampler.submit(
                                frame,
                                "turnaround",
                                meta={
                                    "sub_event": "pier_bypass_ok" if bypassed else "pier_bypass_blocked",
                                    "frame_kind": "patrol",
                                    "ocean_side": ocean_side,
                                    "pier_ahead_px": int(pier_state.ahead_px),
                                    "pier_near_px": int(pier_state.near_feet_px),
                                },
                                priority=True,
                            )
                        pier_bypass_cooldown_until = task_time.monotonic() + (4.0 if pier_shuttle_test else 10.0)
                        if bypassed:
                            pier_bypasses += 1
                            stall_ticks = 0
                            lost_coast_ticks = 0
                            turn_in_place_ticks = 0
                            turn_in_place_yaw_accum = 0
                            place_history.clear()
                            place_warned = False
                            prev_motion_frame = None
                            stall_grace_until = task_time.monotonic() + 2.2
                            if pier_shuttle_test:
                                mode_tag = getattr(self, "_last_pier_bypass_mode", "2d_fallback")
                                if mode_tag == "3dof":
                                    pier_shuttle_3dof += 1
                                    mode_cn = "3-DOF 闭环"
                                elif mode_tag == "3dof_lost_fallback":
                                    pier_shuttle_fallback += 1
                                    mode_cn = "3-DOF 中途切兜底"
                                else:
                                    pier_shuttle_fallback += 1
                                    mode_cn = "普通兜底"
                                side_cn = "左侧" if ocean_side == "left" else "右侧"
                                round_no = pier_bypasses + pier_shuttle_blocked
                                shuttle_turn_at_walk = walk_time + shuttle_post_pass_s
                                runtime.log(
                                    f"第 {round_no} 轮绕码头成功（{mode_cn}，海面位于{side_cn}），"
                                    f"续行 {shuttle_post_pass_s:.1f}s 后自动掉头折返。"
                                )
                            else:
                                runtime.log("已绕过前方码头并回到海岸线，继续同向巡逻。", detail=True)
                            continue
                        if pier_shuttle_test:
                            pier_shuttle_blocked += 1
                            side_cn = "左侧" if ocean_side == "left" else "右侧"
                            round_no = pier_bypasses + pier_shuttle_blocked
                            shuttle_turn_at_walk = walk_time + shuttle_post_pass_s
                            runtime.log(
                                f"第 {round_no} 轮绕码头受阻（海面位于{side_cn}），先安全掉头并续行 {shuttle_post_pass_s:.1f}s 后再次折返测试。"
                            )
                        else:
                            runtime.log("码头内陆绕行受阻，回退为安全掉头。", detail=True)
                        if not _do_turnaround(sample_frame=None if pier_shuttle_test else frame):
                            break
                        continue
                else:
                    pier_seen_ticks = 0

                contour_offset_px = max(55.0, desired_offset_px) + (
                    65.0 if now < contour_bump_boost_until else 0.0
                )
                contour_plan = (
                    plan_coastal_contour_2d(
                        steer_ocean,
                        ocean_side,
                        pier_mask=pier_mask,
                        desired_offset_px=contour_offset_px,
                    )
                    if (use_contour_2d and coast.ocean_ratio >= 0.03)
                    else None
                )
                if coast.ocean_ratio < 0.03 or (
                    contour_plan is None if use_contour_2d else coast.steer_err_x is None
                ):
                    _sync_sprint(frame, now, want=False)
                    if walking:
                        adapter._up(fwd_b)
                        walking = False
                    if turn_in_place_ticks >= 3 and lost_coast_ticks == 0:
                        # Already rotated ~60-80 deg seaward at a sharp corner; take at most one
                        # more gentle seaward turn before probing so we stay near ~85-90 deg.
                        lost_coast_ticks = 4
                        turn_in_place_ticks = 0
                        turn_in_place_yaw_accum = 0
                    else:
                        lost_coast_ticks += 1
                    # Wide-beach horizon return: if patrol-band ocean disappeared while clear ocean
                    # still sits directly ahead at the top of the screen, walk straight toward it
                    # first instead of yawing ~80 deg away and losing sight of the waterline.
                    if (not legacy_steering) and lost_coast_ticks == 1 and _ahead_horizon_ocean_ratio(steer_ocean) >= 0.08:
                        horizon_res = self._walk_guarded(
                            runtime,
                            adapter,
                            ("forward",),
                            2.2,
                            ocean_side=ocean_side,
                            tracker=adaptive_tracker,
                            stop_on_ocean=True,
                            stop_on_front_ocean=True,
                        )
                        if runtime.stopped:
                            return False
                        if horizon_res == "ocean":
                            lost_coast_ticks = 0
                            turn_in_place_ticks = 0
                            turn_in_place_yaw_accum = 0
                            prev_motion_frame = None
                            stall_grace_until = task_time.monotonic() + 1.4
                            if not use_contour_2d:
                                align_inland_dx = 320 if ocean_side == "left" else -320
                                relative_camera(runtime.controller, align_inland_dx, 0)
                                runtime.sleep(0.08)
                            runtime.log("检测到前方远处海面，已直行贴回海岸线继续巡逻。", detail=True)
                            continue
                    # Rotate up to ~80-85 deg (4 ticks x 165px; 90 deg ~= 720px) toward the
                    # expected ocean side BEFORE walking forward so 90-deg outward corners swing
                    # the coastline right back into view without walking diagonally into shallow
                    # inland shoals, and only probe seaward if open water is still out of sight.
                    if lost_coast_ticks == 5:
                        probe_res = self._walk_guarded(
                            runtime,
                            adapter,
                            ("forward",),
                            2.0,
                            ocean_side=ocean_side,
                            tracker=adaptive_tracker,
                            stop_on_ocean=True,
                        )
                        if runtime.stopped:
                            return False
                        if probe_res == "ocean":
                            lost_coast_ticks = 0
                            turn_in_place_ticks = 0
                            turn_in_place_yaw_accum = 0
                            prev_motion_frame = None
                            stall_grace_until = task_time.monotonic() + 1.4
                            align_inland_dx = 160 if ocean_side == "left" else -160
                            relative_camera(runtime.controller, align_inland_dx, 0)
                            runtime.sleep(0.08)
                            continue
                        if probe_res == "stalled":
                            # Blocked by an inland boulder/cliff while probing seaward -> recover now.
                            lost_coast_ticks = 7
                    if lost_coast_ticks >= 7:
                        lost_coast_ticks = 0
                        runtime.log("视野内暂未看到深海，正在原地环顾并尝试绕障返回海岸线……", detail=True)
                        rec_side, rec_ok = self._reacquire_lost_coast(
                            runtime,
                            adapter,
                            ocean_side,
                            desired_offset_px=desired_offset_px,
                            tracker=adaptive_tracker,
                            allow_map_return=(not legacy_steering) and ever_saw_coast,
                        )
                        if runtime.stopped:
                            return False
                        if rec_ok and rec_side is not None:
                            ocean_side = rec_side
                            prev_motion_frame = None
                            place_history.clear()
                            place_warned = False
                            stall_ticks = 0
                            quick_stall_streak = 0
                            stall_grace_until = task_time.monotonic() + 2.0
                            runtime.log(
                                f"已重新找到海岸线（海面位于{'左侧' if ocean_side == 'left' else '右侧'}），继续巡逻。",
                                detail=True,
                            )
                            continue
                        sampler.submit(
                            frame,
                            "ocean_not_found",
                            meta={"sub_event": "lost_coast_abort", "frame_kind": "patrol", "ocean_side": ocean_side},
                            priority=True,
                        )
                        runtime.log("已偏离海岸较远且周围未重新发现海面，海岸巡逻安全停止，避免在障碍物处卡住。")
                        break
                    # Gently yaw in place toward the expected ocean side to re-acquire shoreline.
                    search_dx = -165 if ocean_side == "left" else 165
                    relative_camera(runtime.controller, search_dx, 0)
                    runtime.sleep(0.10)
                    continue
                lost_coast_ticks = 0
                ever_saw_coast = True

                ahead_corridor_ratio = _ahead_corridor_water_ratio(steer_ocean)
                if use_contour_2d:
                    assert contour_plan is not None
                    err_x = float(contour_plan.bearing_deg)
                    need_pivot, turning_seaward, steer_dx = _contour_2d_steer_step(
                        ocean_side,
                        err_x,
                        last_err_x,
                    )
                elif legacy_steering:
                    err_x = coast.steer_err_x
                    if coast.front_ocean_ratio >= 0.68:
                        inland_sign = 1.0 if ocean_side == "left" else -1.0
                        if err_x * inland_sign < 145.0:
                            err_x = inland_sign * max(abs(err_x), 165.0)
                    need_pivot = abs(err_x) > 215.0
                    turning_seaward = (
                        (ocean_side == "left" and err_x < -215.0)
                        or (ocean_side == "right" and err_x > 215.0)
                    )
                    if need_pivot:
                        steer_dx = int(max(-260, min(260, round(err_x * 0.50))))
                    elif abs(err_x) > 38.0:
                        gain = 0.20 if (last_err_x * err_x < 0 and abs(last_err_x) < 180.0) else 0.28
                        dx_cand = int(max(-145, min(145, round(err_x * gain))))
                        steer_dx = dx_cand if abs(dx_cand) >= 12 else 0
                    else:
                        steer_dx = 0
                else:
                    err_x = _apply_concave_bay_steering(
                        ocean_side,
                        coast.steer_err_x,
                        front_ocean_ratio=coast.front_ocean_ratio,
                        ahead_x=getattr(coast, "ahead_x", None),
                        side_x=getattr(coast, "side_x", None),
                        ahead_corridor_ratio=ahead_corridor_ratio,
                    )
                    need_pivot, turning_seaward, steer_dx = _patrol_steer_step(ocean_side, err_x, last_err_x)
                if need_pivot:
                    _sync_sprint(frame, now, want=False)
                    straight_patrol_ticks = 0
                    # Sharp bend (90-deg outward shoal corner / cape / bay): rotate in place first
                    # (~4-5 ticks ~= 80-95 deg) before stepping forward so outward corners re-lock
                    # onto the continuing coastline without marching diagonally off the beach.
                    if walking:
                        adapter._up(fwd_b)
                        walking = False
                    dx = steer_dx
                    relative_camera(runtime.controller, dx, 0)
                    last_err_x = err_x
                    prev_motion_frame = None
                    turn_in_place_ticks += 1
                    turn_in_place_yaw_accum += dx
                    if (
                        turn_in_place_ticks == 5
                        and turning_seaward
                        and coast.ocean_ratio >= 0.03
                        and coast.front_ocean_ratio < 0.25
                    ):
                        step_res = self._walk_guarded(
                            runtime,
                            adapter,
                            ("forward",),
                            1.25,
                            ocean_side=ocean_side,
                            tracker=adaptive_tracker,
                            stop_on_front_ocean=True,
                        )
                        if runtime.stopped:
                            return False
                        if step_res == "ocean":
                            turn_in_place_ticks = 0
                            turn_in_place_yaw_accum = 0
                            prev_motion_frame = None
                        elif step_res == "stalled":
                            # Turned seaward into an unwalkable concave water cove or shore rock:
                            # unwind back to the pre-turn coastline heading and try inland contour bypass.
                            nudge_stages, nudge_min_ocean = _select_inland_nudge_budget(
                                use_contour_2d=use_contour_2d,
                                quick_stall_streak=quick_stall_streak,
                                ocean_ratio=coast.ocean_ratio,
                                walk_time=walk_time,
                                last_inland_nudge_walk=last_inland_nudge_walk,
                                ahead_corridor_ratio=ahead_corridor_ratio,
                                player_ocean_dist_px=(
                                    contour_plan.player_ocean_dist_px if contour_plan is not None else None
                                ),
                            )
                            if (not legacy_v0117) and nudge_stages > 0:
                                self._unwind_yaw(runtime, turn_in_place_yaw_accum)
                                turn_in_place_ticks = 0
                                turn_in_place_yaw_accum = 0
                                if runtime.stopped:
                                    return False
                                last_inland_nudge_walk = walk_time
                                bypass_stage = self._try_inland_edge_nudge(
                                    runtime,
                                    adapter,
                                    ocean_side,
                                    desired_offset_px=desired_offset_px,
                                    tracker=adaptive_tracker,
                                    max_stages=nudge_stages,
                                    min_ocean_ratio=nudge_min_ocean,
                                )
                                if runtime.stopped:
                                    return False
                                if bypass_stage:
                                    stall_ticks = 0
                                    lost_coast_ticks = 0
                                    turn_in_place_ticks = 0
                                    turn_in_place_yaw_accum = 0
                                    place_history.clear()
                                    place_warned = False
                                    prev_motion_frame = None
                                    stall_grace_until = task_time.monotonic() + 1.8
                                    runtime.log(
                                        f"向海探路遇内凹浅湾或障碍受阻，已回正并沿内陆分层绕行（第 {bypass_stage} 阶）越过继续巡逻。",
                                        detail=True,
                                    )
                                    continue
                            if not _turn_with_smooth_fallback(sample_frame=frame, label="内凹湾或礁石"):
                                break
                        continue
                    if turn_in_place_ticks >= 10:
                        if not _turn_with_smooth_fallback(sample_frame=frame, label="急弯死角"):
                            break
                        continue
                    runtime.sleep(0.10)
                    continue
                turn_in_place_ticks = 0
                turn_in_place_yaw_accum = 0

                if steer_dx != 0:
                    relative_camera(runtime.controller, steer_dx, 0)
                last_err_x = err_x

                # 7. Hold forward key to patrol along the shoreline & sync no-stamina auto-sprint.
                if not walking:
                    adapter._down(fwd_b)
                    walking = True
                    prev_motion_frame = frame
                    prev_motion_at = now
                    stall_ticks = 0
                    straight_patrol_ticks = 0
                if use_contour_2d:
                    assert contour_plan is not None
                    if (
                        abs(contour_plan.bearing_deg) <= 12.0
                        and abs(contour_plan.preview_bearing_deg) <= 18.0
                        and contour_plan.dist_to_lane_px <= 110.0
                        and coast.ocean_ratio >= 0.18
                        and ahead_corridor_ratio < 0.18
                        and pier_seen_ticks == 0
                        and stall_ticks == 0
                        and not castable
                        and fish_confirm_streak == 0
                    ):
                        straight_patrol_ticks = min(10, straight_patrol_ticks + 1)
                    else:
                        straight_patrol_ticks = 0
                    want_sprint = (pier_seen_ticks == 0) and _should_contour_2d_sprint(
                        walking=walking,
                        plan=contour_plan,
                        ocean_ratio=coast.ocean_ratio,
                        ahead_corridor_ratio=ahead_corridor_ratio,
                        has_fish_candidate=bool(castable),
                        fish_confirm_streak=fish_confirm_streak,
                        turn_in_place=False,
                        stall_ticks=stall_ticks,
                        currently_sprinting=_safe_is_sprinting(frame),
                        straight_patrol_ticks=straight_patrol_ticks,
                    )
                else:
                    if (
                        abs(err_x) <= 95.0
                        and coast.ocean_ratio >= 0.18
                        and ahead_corridor_ratio < 0.18
                        and pier_seen_ticks == 0
                        and stall_ticks == 0
                        and not castable
                        and fish_confirm_streak == 0
                    ):
                        straight_patrol_ticks = min(10, straight_patrol_ticks + 1)
                    else:
                        straight_patrol_ticks = 0
                    want_sprint = _should_patrol_sprint(
                        walking=walking,
                        err_x=err_x,
                        ocean_ratio=coast.ocean_ratio,
                        front_ocean_ratio=coast.front_ocean_ratio,
                        ahead_corridor_ratio=ahead_corridor_ratio,
                        has_fish_candidate=bool(castable),
                        fish_confirm_streak=fish_confirm_streak,
                        pier_seen_ticks=pier_seen_ticks,
                        turn_in_place=False,
                        stall_ticks=stall_ticks,
                        currently_sprinting=_safe_is_sprinting(frame),
                        straight_patrol_ticks=straight_patrol_ticks,
                    )
                _sync_sprint(frame, now, want=want_sprint)

                # 8. Dual-layer stall & loop-closure detection with post-action grace period:
                #    - Rolling rotation/slide-invariant ORB visual odometry (`place_history`, indexed
                #      by pure walking time): catches pier stalls, diagonal boulder wall sliding, AND
                #      left-right ping-pong oscillations (even across 15deg yaw + 300px lateral sway)
                #      while tracking normal walking (`+34..55 px/s`) with sub-pixel accuracy.
                #    - Short-term (0.40s x 5 = ~2.0s) strict dry-shore diff as fallback on smooth piers.
                trigger_turnaround = False
                if now < stall_grace_until:
                    prev_motion_frame = frame
                    prev_motion_at = now
                    place_history.clear()
                    last_place_sample_walk = walk_time
                    place_warned = False
                    stall_ticks = 0
                else:
                    if not place_history or walk_time - last_place_sample_walk >= 0.65:
                        curr_feat = extract_shore_features(frame, ocean_mask=steer_ocean)
                        stagnant_match: tuple[float, int, float, float] | None = None
                        for old_wt, old_feat in place_history:
                            dt_w = walk_time - old_wt
                            if dt_w < 1.8:
                                continue
                            matched, n_in, dy_px, dx_px, angle_deg = match_shore_progress(old_feat, curr_feat)
                            fwd_px = dy_px if legacy_steering else _curved_forward_progress_px(dy_px, dx_px, angle_deg)
                            if matched and (fwd_px / dt_w) <= 20.0:
                                stagnant_match = (dt_w, n_in, dy_px, dx_px)
                                break
                        if stagnant_match is not None:
                            dt_w, n_in, dy_px, dx_px = stagnant_match
                            hard_pinned = n_in >= 20 and dy_px <= 12.0 and abs(dx_px) <= 18.0
                            if place_warned or hard_pinned:
                                runtime.log(
                                    f"视觉地标持续未前进（{dt_w:.1f}s 内纵向位移 {dy_px:+.0f}px，横向 {dx_px:+.0f}px，匹配 {n_in} 点），触发掉头。",
                                    detail=True,
                                )
                                trigger_turnaround = True
                            else:
                                place_warned = True
                        else:
                            place_warned = False
                        place_history.append((walk_time, curr_feat))
                        place_history = [item for item in place_history if walk_time - item[0] <= 7.5]
                        last_place_sample_walk = walk_time

                    if not trigger_turnaround:
                        if prev_motion_frame is None:
                            prev_motion_frame = frame
                            prev_motion_at = now
                        elif now - prev_motion_at >= 0.40:
                            motion = coastal_scene_motion(
                                prev_motion_frame,
                                frame,
                                ocean_side=ocean_side,
                                ocean_mask=ocean,
                            )
                            prev_motion_frame = frame
                            prev_motion_at = now
                            if motion < 1.8 or (not coast.has_ahead_coast and motion < 2.8):
                                stall_ticks += 1
                            else:
                                stall_ticks = 0
                            if stall_ticks >= 5:
                                trigger_turnaround = True

                if trigger_turnaround:
                    _sync_sprint(frame, now, want=False)
                    if use_contour_2d and pier_state.detected and now >= pier_bypass_cooldown_until:
                        if walking:
                            adapter._up(fwd_b)
                            walking = False
                        runtime.log(
                            f"2D 贴岸绕行木码头受阻（前方像素 {pier_state.ahead_px // 1000}k），切换内陆绕码头避让。",
                            detail=True,
                        )
                        bypassed = self._bypass_pier_obstacle(
                            runtime,
                            adapter,
                            ocean_side,
                            desired_offset_px=desired_offset_px,
                            tracker=adaptive_tracker,
                            near_feet_px=pier_state.near_feet_px,
                            init_frame=frame,
                            init_ocean=ocean,
                        )
                        if runtime.stopped:
                            return False
                        pier_bypass_cooldown_until = task_time.monotonic() + (4.0 if pier_shuttle_test else 10.0)
                        if bypassed:
                            pier_bypasses += 1
                            stall_ticks = 0
                            lost_coast_ticks = 0
                            turn_in_place_ticks = 0
                            turn_in_place_yaw_accum = 0
                            place_history.clear()
                            place_warned = False
                            prev_motion_frame = None
                            stall_grace_until = task_time.monotonic() + 2.2
                            if pier_shuttle_test:
                                mode_tag = getattr(self, "_last_pier_bypass_mode", "2d_fallback")
                                if mode_tag == "3dof":
                                    pier_shuttle_3dof += 1
                                else:
                                    pier_shuttle_fallback += 1
                                shuttle_turn_at_walk = walk_time + shuttle_post_pass_s
                                runtime.log(
                                    f"第 {pier_bypasses + pier_shuttle_blocked} 轮绕码头成功，续行 {shuttle_post_pass_s:.1f}s 后自动掉头折返。"
                                )
                            else:
                                runtime.log("已绕过前方码头并回到海岸线，继续同向巡逻。", detail=True)
                            continue
                    nudge_stages, nudge_min_ocean = _select_inland_nudge_budget(
                        use_contour_2d=use_contour_2d,
                        quick_stall_streak=quick_stall_streak,
                        ocean_ratio=coast.ocean_ratio,
                        walk_time=walk_time,
                        last_inland_nudge_walk=last_inland_nudge_walk,
                        ahead_corridor_ratio=ahead_corridor_ratio,
                        player_ocean_dist_px=(
                            contour_plan.player_ocean_dist_px if contour_plan is not None else None
                        ),
                    )
                    if nudge_stages > 0:
                        if walking:
                            adapter._up(fwd_b)
                            walking = False
                        last_inland_nudge_walk = walk_time
                        if legacy_v0117:
                            bypass_stage = (
                                1
                                if self._try_inland_edge_nudge_v0117(
                                    runtime,
                                    adapter,
                                    ocean_side,
                                    tracker=adaptive_tracker,
                                )
                                else 0
                            )
                        else:
                            bypass_stage = self._try_inland_edge_nudge(
                                runtime,
                                adapter,
                                ocean_side,
                                desired_offset_px=desired_offset_px,
                                tracker=adaptive_tracker,
                                max_stages=nudge_stages,
                                min_ocean_ratio=nudge_min_ocean,
                            )
                        if runtime.stopped:
                            return False
                        if bypass_stage:
                            stall_ticks = 0
                            lost_coast_ticks = 0
                            turn_in_place_ticks = 0
                            turn_in_place_yaw_accum = 0
                            place_history.clear()
                            place_warned = False
                            prev_motion_frame = None
                            stall_grace_until = task_time.monotonic() + (1.6 if bypass_stage == 1 else 1.8)
                            if use_contour_2d:
                                contour_bump_boost_until = task_time.monotonic() + 3.5
                            if bypass_stage == 1:
                                runtime.log(
                                    "贴海前行轻微受阻，已向内陆轻绕一小步越过障碍并继续同向巡逻。",
                                    detail=True,
                                )
                            else:
                                runtime.log(
                                    f"检测到前方岸线内凹或较宽障碍，已沿内陆分层绕行（第 {bypass_stage} 阶）越过并回到海岸线继续同向巡逻。",
                                    detail=True,
                                )
                            continue
                    if not _turn_with_smooth_fallback(sample_frame=frame, label="海岸尽头障碍"):
                        break
                    continue

                runtime.sleep(0.08)
        finally:
            adapter.release()
            if not runtime.stopped and last_patrol_frame is not None:
                _brake_live_sprint()
            sprint_sync.last_toggled_frame = None
            if stats_tracker is not None:
                stats_tracker.finish(
                    status=(
                        "stopped"
                        if runtime.stopped
                        else ("interrupted" if network_error_reason else "completed")
                    ),
                    stop_reason=network_error_reason or stop_reason or ("手动停止" if runtime.stopped else ""),
                    casts=casts,
                    catches=catches,
                    gold_catches=gold_catches,
                    eats=eats,
                    escaped=escaped,
                    timeouts=misses,
                    fish=harvest_counts,
                    meta={
                        "target_quality": target_quality,
                        "turnarounds": turnarounds,
                        "pier_bypasses": pier_bypasses,
                        **stop_ctrl.stats_meta(),
                    },
                )
            if not patrol_only:
                from telemetry import record_task_metrics

                record_task_metrics(
                    mode="coastal",
                    casts=casts,
                    catches=catches,
                    gold_catches=gold_catches,
                    eats=eats,
                    turnarounds=turnarounds,
                    pier_bypasses=pier_bypasses,
                    target_quality=target_quality,
                    walk_s=round(walk_time, 1),
                    aim_cancels=aim_cancels,
                    cancel_reasons=dict(cancel_reasons),
                    escaped=escaped,
                    misses=misses,
                )
            adapter.release()
            if runtime.stopped and not patrol_only and casts > 0:
                runtime.log(_summary("已停止"), after_stop=True)

        if network_error_reason:
            return False

        if pier_shuttle_test:
            total_rounds = pier_bypasses + pier_shuttle_blocked
            runtime.log(
                f"木码头往返测试结束：共测试 {total_rounds} 轮，成功 {pier_bypasses} 次"
                f"（3-DOF 闭环 {pier_shuttle_3dof} 次 / 兜底 {pier_shuttle_fallback} 次），"
                f"受阻 {pier_shuttle_blocked} 次，累计步行 {walk_time:.1f}s。"
            )
            return True

        if patrol_only:
            runtime.log(
                f"海岸巡逻跑图测试结束：累计步行 {walk_time:.1f}s，折返 {turnarounds} 次，绕过码头 {pier_bypasses} 次。"
            )
            return True

        runtime.log(_summary("结束"))
        return True

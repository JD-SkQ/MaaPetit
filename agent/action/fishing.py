"""Fixed-spot automatic fishing state machine for 《星布谷地》(Petit Planet).

Built on verified 《星布谷地》 fishing mechanics (referencing `mywen35-beep/XXB`, GPL-3.0):
1. Hunger & stamina guard (`零饥饿自动吃食物与空挥熔断`): Inspect the `[Z]` hunger HUD via
   `FoodVision`; auto-eat when configured, or stop safely instead of empty-casting
   when food is unconfigured, exhausted, or `"没有力气时无法使用工具"` appears.
2. Cast (`抛竿`): Hold Left Mouse for `cast_hold` seconds and release. Once cast,
   the bottom-right `Tab` tool indicator disappears. (If `Tab` is already hidden
   when the task starts, skip casting and monitor the active line directly.)
3. Wait for bite (`等待咬钩`): Multi-scale template match for 《星布谷地》's golden
   hook bite icon (`resource/image/fishing/bite_icon.png`) with shape + color
   verification. If `bite_timeout` expires, click once to retract and recast.
4. Reel & anti-snap (`拉线与红线松手`): Hold Left Mouse continuously to reel in;
   monitor the water band for a thin red tension line (HSV red mask + HoughLinesP
   + cross-section thickness & vertical continuity). Whenever a red line is
   detected, immediately release Left Mouse until tension clears.
5. Completion & harvest stats (`收竿、新图鉴与渔获统计`): Finish as soon as the
   bottom-right `Tab` tool indicator reappears or dismiss the new-species catch
   dialogue bubble, optionally recording caught fish names via OCR.
"""
from __future__ import annotations

from collections import Counter

from maa.custom_action import CustomAction

from bazaar_fishing_vision import (
    detect_bazaar_canal_fish,
    is_bazaar_canal_water,
    segment_bazaar_canal,
)
from claim_assist import (
    CollectionAssistVision,
    HudFootprintsClaimState,
    maybe_claim_hud_footprints,
)
from client_config import parse_custom_param
from coastal_samples import CoastalSampleCollector, submit_aim_samples
from coastal_vision import (
    CoastalAdaptiveTracker,
    CoastalVision,
    aim_and_cast_reticle,
    detect_runtime_reticle,
    detect_fish_shadows,
    normalize_fish_target_quality,
)
from daily.exploration import DialogueDetector
from daily.runtime import Runtime
from game_view import DisplayProfile
from fishing_stats import FishingSessionTracker
from network_recovery import NetworkReconnectGuard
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
    dismiss_fishing_blocking_popup,
    has_fishing_social_popup,
    ensure_fishing_rod_equipped,
    extract_catch_name,
    format_harvest_summary,
    inspect_catch_toast_rarity,
    is_cast_line_active,
    is_idle_hud,
    is_line_snap_after_reel,
    make_idle_hud_ready_fn,
    make_pre_eat_ready_fn,
    finish_catch_dialogue,
    recognize_catch_info,
    recognize_catch_name,
    retract_cast_and_wait,
    retract_if_line_still_active,
    run_reel_loop,
    set_left_hold as _set_left_hold,
)
from food_vision import FoodVision, dismiss_overeat_confirm, perform_safe_eat
from registration import agent_action
from task_control import task_time


@agent_action("maapetit.fishing")
class FishingAction(CustomAction):
    """Fixed-spot auto-fishing loop for 《星布谷地》."""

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

    @staticmethod
    def _is_zero_hunger(food_vision: FoodVision, frame) -> bool:
        if not food_vision.ready:
            return False
        st = food_vision.inspect(frame)
        return st.hud_visible and st.hunger_zero

    @classmethod
    def _try_fallback_eat(
        cls,
        runtime: Runtime,
        food_vision: FoodVision,
        ref_frame,
        *,
        auto_eat: bool,
        exhausted_recoveries: int,
        reason: str,
        fishing_vision: FishingVision | None = None,
        adapter=None,
        dialogue_detector=None,
    ) -> tuple[bool, bool, int]:
        """Attempt one fallback `[Z]` eat after a stamina toast.

        Returns `(should_continue, ate_succeeded, next_exhausted_recoveries)`.
        """
        if adapter is not None:
            adapter.release()
        if not auto_eat or exhausted_recoveries >= MAX_EAT_ATTEMPTS:
            runtime.log(f"{reason}，自动钓鱼安全停止。")
            return (False, False, exhausted_recoveries)
        st_now = food_vision.inspect(ref_frame) if (food_vision.ready and ref_frame is not None) else None
        if st_now is not None and st_now.hud_visible and not st_now.food_configured:
            runtime.log("检测到角色没有力气且快捷栏未配置食物，自动钓鱼安全停止。")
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
        ate_ok, _, _ = perform_safe_eat(
            runtime,
            food_vision,
            ref_frame,
            max_attempts=1,
            stamina_toast_active_fn=toast_chk,
            idle_hud_ready_fn=make_idle_hud_ready_fn(fishing_vision),
            pre_eat_ready_fn=make_pre_eat_ready_fn(fishing_vision, dialogue_detector=dialogue_detector),
            pre_eat_settle_s=0.12 if adapter is not None else 0.0,
        )
        return (True, ate_ok, next_recoveries)

    def run(self, context, argv):
        runtime = Runtime(context)
        vision = FishingVision(fullscreen=runtime.display_profile == DisplayProfile.FULLSCREEN)
        coastal_vision = CoastalVision()
        adaptive_tracker = CoastalAdaptiveTracker()
        detector = DialogueDetector(vertical_scale_fn=lambda: runtime.capture_vertical_scale)
        food_vision = FoodVision()
        sampler = CoastalSampleCollector(mode="spot", controller=runtime.controller)
        adapter = runtime._foreground_input()

        params = parse_custom_param(argv.custom_action_param)
        stop_policy = parse_fishing_stop_policy(params, mode="spot")
        if stop_policy.is_invalid_custom:
            runtime.log("已启用自定义停止条件，但未设置有效的钓获条数或最长执行时长，定点自动钓鱼安全停止。")
            return False
        max_casts = stop_policy.legacy_max_casts or 20
        cast_hold = max(0.08, min(1.5, float(params.get("cast_hold", 0.35))))
        bite_timeout = max(8.0, min(40.0, float(params.get("bite_timeout", 18.0))))
        reel_timeout = max(15.0, min(60.0, float(params.get("reel_timeout", 45.0))))
        auto_eat = bool(params.get("auto_eat", True))
        auto_aim = bool(params.get("auto_aim", True))
        record_harvest = bool(params.get("record_harvest", True))
        auto_claim_footprints = bool(params.get("auto_claim_footprints", False))
        footprints_vision = CollectionAssistVision() if auto_claim_footprints else None
        footprints_state = HudFootprintsClaimState()
        raw_quality = normalize_fish_target_quality(params.get("target_quality", "all"))
        # Stationary fishing supports gold prioritization without stalling at freshwater ponds.
        target_quality = "gold_priority" if raw_quality in ("gold_priority", "gold_only") else "all"

        if not vision.bite_ready:
            runtime.log("缺少咬钩图标模板 resource/image/fishing/bite_icon.png，无法启动自动钓鱼。")
            return False

        stop_ctrl = FishingStopController(stop_policy)
        stop_ctrl.start()

        aim_enabled = auto_aim and coastal_vision.reticle_ready
        aim_suffix = "（优先金边）" if (aim_enabled and target_quality == "gold_priority") else ""
        aim_note = f" + 抛竿落点自动瞄准鱼影{aim_suffix}" if aim_enabled else ""
        eat_note = " + 零饥饿自动吃食物" if (auto_eat and food_vision.ready) else ""
        fp_note = (
            " + 自动领足迹"
            if (auto_claim_footprints and footprints_vision is not None and footprints_vision.ready)
            else ""
        )
        runtime.log(
            f"开始定点自动钓鱼（{stop_policy.startup_target_note()}，抛竿蓄力 {cast_hold:.2f}s{aim_note}，咬钩图标 + 红线防断线{eat_note}{fp_note}）……"
        )
        casts = 0
        catches = 0
        gold_catches = 0
        new_catches = 0
        eats = 0
        hit_casts = 0
        fallback_casts = 0
        gold_casts = 0
        rejected_candidates = 0
        cast_cancels = 0
        bite_timeouts = 0
        reel_failures = 0
        exhausted_recoveries = 0
        startup_sampled = False
        stop_reason = ""
        network_error_reason = ""
        network_guard = NetworkReconnectGuard.from_context(getattr(runtime, "context", context), params=params)
        harvest_counts: Counter[str] = Counter()
        stats_tracker = FishingSessionTracker(
            "spot",
            record_harvest=record_harvest,
            meta={"auto_aim": aim_enabled, "target_quality": target_quality},
        )
        max_loop_guards = max_casts * 2 + 8
        loop_steps = 0

        def _summary(ending: str) -> str:
            reason_tag = "" if ending == "已停止" else format_stop_reason_tag(stop_reason)
            eat_note_end = f"，自动进食 {eats} 次" if eats > 0 else ""
            fp_note_end = f"，顺手领足迹 {footprints_state.total_claimed} 项" if footprints_state.total_claimed > 0 else ""
            harvest_summary = format_harvest_summary(harvest_counts, catches, fish_rarity=stats_tracker.fish_rarity)
            harvest_note = f"；渔获统计：{harvest_summary}" if harvest_summary else ""
            return (
                f"定点自动钓鱼{ending}{reason_tag}：共抛竿 {casts} 次，完成收竿 {catches} 次"
                f"{eat_note_end}{fp_note_end}{harvest_note}。"
            )

        try:
            while (
                (casts < max_casts and loop_steps < max_loop_guards)
                if stop_policy.uses_legacy_cast_cap
                else (not runtime.stopped)
            ):
                loop_steps += 1
                idx = casts + 1
                if runtime.stopped:
                    stop_reason = "手动停止"
                    return False
                reached_reason = stop_ctrl.check(catches)
                if reached_reason is not None:
                    stop_reason = reached_reason
                    runtime.log(f"已满足自定义停止条件（{reached_reason}），定点自动钓鱼安全收尾。")
                    break

                pre_frame = runtime.capture()
                pre_net = network_guard.check_and_recover(
                    runtime,
                    pre_frame,
                    fishing_vision=vision,
                    adapter=adapter,
                    require_visual_hint=True,
                    dismiss_overlay_fn=lambda img: bool(dismiss_fishing_blocking_popup(runtime, img)[0]),
                )
                if pre_net.fatal:
                    network_error_reason = pre_net.message
                    stop_reason = pre_net.message
                    break
                if pre_net.status == "stopped" or runtime.stopped:
                    stop_reason = "手动停止"
                    return False
                if pre_net.recovered:
                    if vision.tool_tab_ready:
                        if not ensure_fishing_rod_equipped(runtime, adapter, vision):
                            return False
                    continue

                if runtime.find_text(BAG_FULL_KEYWORDS, roi=CENTER_TOAST_ROI, frame=pre_frame, ignore_case=True) is not None:
                    stop_reason = "背包已满或钓具异常"
                    runtime.log("检测到背包已满或钓具状态提示，自动钓鱼安全停止。")
                    break

                # Dismiss any lingering catch/dialogue bubble or overeat confirmation choice before casting.
                d_hit = detector.detect(pre_frame)
                if d_hit is not None:
                    if d_hit.kind == "choice" and dismiss_overeat_confirm(runtime, pre_frame):
                        pre_frame = runtime.capture()
                    else:
                        runtime.press_key("skip", post_delay=0.5)
                        pre_frame = runtime.capture()

                # Clear daily-reset monthly card / item-reward / friend-summary / overeat modals blocking the HUD.
                if (
                    (
                        (vision.tool_tab_ready or vision.rod_action_ready)
                        and not is_idle_hud(vision, pre_frame)
                        and not is_cast_line_active(vision, pre_frame)
                    )
                    or has_fishing_social_popup(pre_frame)
                ):
                    cleared, refreshed = dismiss_fishing_blocking_popup(runtime, pre_frame)
                    if cleared and refreshed is not None:
                        pre_frame = refreshed

                # On first idle cast, auto-switch to fishing rod if another tool is equipped.
                if casts == 0 and vision.tool_tab_ready and vision.is_tool_visible(pre_frame):
                    if not ensure_fishing_rod_equipped(runtime, adapter, vision, frame=pre_frame):
                        return False
                    pre_frame = runtime.capture()
                    if auto_claim_footprints and footprints_vision is not None and not runtime.stopped:
                        fp_res = maybe_claim_hud_footprints(
                            runtime,
                            pre_frame,
                            footprints_vision,
                            footprints_state,
                            adapter=adapter,
                            now_fn=task_time.monotonic,
                        )
                        if fp_res.triggered and not runtime.stopped:
                            pre_frame = runtime.capture()

                # Pre-cast zero-hunger check via FoodVision: auto-eat if configured, else stop safely.
                if food_vision.ready:
                    food_st = food_vision.inspect(pre_frame)
                    if food_st.hud_visible and food_st.hunger_zero:
                        if not auto_eat:
                            runtime.log("检测到饥饿值为 0 且未开启自动吃食物，无法使用鱼竿，自动钓鱼安全停止。")
                            break
                        if not food_st.food_configured:
                            runtime.log("检测到饥饿值为 0，但快捷栏未配置食物，自动钓鱼安全停止。")
                            break
                        if food_st.should_eat:
                            adapter.release()
                            ate_ok, eaten_now, after_eat = perform_safe_eat(
                                runtime,
                                food_vision,
                                pre_frame,
                                max_attempts=MAX_EAT_ATTEMPTS,
                                idle_hud_ready_fn=make_idle_hud_ready_fn(vision),
                                pre_eat_ready_fn=make_pre_eat_ready_fn(vision, dialogue_detector=detector),
                                pre_eat_settle_s=0.12,
                            )
                            if after_eat is not None:
                                pre_frame = after_eat
                            if ate_ok:
                                if eaten_now > 0:
                                    eats += eaten_now
                                    runtime.log(f"检测到饥饿值为 0，已自动按 Z 吃食物（累计 {eats} 次）。", detail=True)
                            else:
                                runtime.log("连续 2 次按 Z 后饥饿值仍为 0（可能餐食已耗尽或处于冷却），自动钓鱼安全停止。")
                                break

                if not startup_sampled:
                    startup_sampled = True
                    sampler.submit(
                        pre_frame,
                        "startup_ocean",
                        meta={
                            "sub_event": "spot_startup",
                            "frame_kind": "startup",
                            "auto_aim": aim_enabled,
                            "target_quality": target_quality,
                        },
                        priority=True,
                    )
                else:
                    sampler.maybe_capture_lighting_shift(pre_frame)

                cast_aim_res = None
                cast_pre_frame = None
                cast_water_type: str | None = None

                def _flush_cast_samples(
                    bite_outcome: str,
                    *,
                    catch_name: str | None = None,
                    catch_rarity: str | None = None,
                    catch_badge_bgr: tuple[int, int, int] | None = None,
                ) -> None:
                    nonlocal cast_aim_res
                    if cast_aim_res is None:
                        return
                    submit_aim_samples(
                        sampler,
                        cast_aim_res,
                        pre_aim_frame=cast_pre_frame,
                        bite_outcome=bite_outcome,
                        catch_name=catch_name,
                        catch_rarity=catch_rarity,
                        catch_badge_bgr=catch_badge_bgr,
                        extra_meta={
                            "water_type": cast_water_type,
                            "target_quality": target_quality,
                        },
                    )
                    cast_aim_res = None

                # ── Stage 1: Cast (or resume if already cast manually) ──────────────
                already_cast = (
                    (vision.tool_tab_ready or vision.rod_action_ready)
                    and is_cast_line_active(vision, pre_frame)
                    and not vision.is_tool_visible(pre_frame, runtime, allow_ocr=True)
                )
                reached_reason = stop_ctrl.check(catches)
                if reached_reason is not None:
                    if already_cast:
                        retract_cast_and_wait(runtime, adapter, vision)
                    stop_reason = reached_reason
                    runtime.log(f"已满足自定义停止条件（{reached_reason}），定点自动钓鱼安全收尾。")
                    break
                if already_cast:
                    if runtime.find_text(NO_STAMINA_KEYWORDS, roi=CENTER_TOAST_ROI, frame=pre_frame, ignore_case=True) is not None:
                        cont, ate_ok, exhausted_recoveries = self._try_fallback_eat(
                            runtime,
                            food_vision,
                            pre_frame,
                            auto_eat=auto_eat,
                            exhausted_recoveries=exhausted_recoveries,
                            reason="检测到角色没有力气无法使用鱼竿",
                            fishing_vision=vision,
                            adapter=adapter,
                            dialogue_detector=detector,
                        )
                        if not cont:
                            break
                        if ate_ok:
                            eats += 1
                            runtime.log(f"检测到「没有力气」提示，已按 Z 补充食物（累计 {eats} 次）。", detail=True)
                        continue
                    runtime.log(f"第 {idx} 竿检测到已处于抛竿状态，直接等待咬钩。", detail=True)
                    casts += 1
                else:
                    if aim_enabled:
                        used_coastal_detector = False
                        used_bazaar_detector = False

                        def _detect_stationary_fish(frame):
                            nonlocal used_coastal_detector, used_bazaar_detector
                            bazaar_water = segment_bazaar_canal(frame)
                            if is_bazaar_canal_water(frame, water_mask=bazaar_water):
                                used_bazaar_detector = True
                                return detect_bazaar_canal_fish(frame, water_mask=bazaar_water)
                            used_coastal_detector = True
                            return detect_fish_shadows(frame, tracker=adaptive_tracker)

                        aim_res = aim_and_cast_reticle(
                            runtime,
                            adapter,
                            coastal_vision,
                            vision,
                            mode="stationary",
                            fallback_hold_s=cast_hold,
                            target_quality=target_quality,
                            fish_detector=_detect_stationary_fish,
                            tracker=adaptive_tracker,
                            abort_check=stop_ctrl.make_duration_abort_check(),
                        )
                        if aim_res.status == "stopped" or runtime.stopped:
                            return False
                        if aim_res.status == "cancelled" and aim_res.cancel_reason == "duration_reached":
                            stop_reason = stop_ctrl.duration_reason_label()
                            runtime.log(f"已满足自定义停止条件（{stop_reason}），已取消本次抛竿并安全收尾。")
                            break
                        if used_coastal_detector and aim_res.status != "stamina":
                            adapt_note = adaptive_tracker.record_aim_outcome(
                                aim_res,
                                now=task_time.monotonic(),
                            )
                            if adapt_note:
                                runtime.log(adapt_note, detail=True)
                        if aim_res.status == "hit_cast":
                            hit_casts += 1
                        elif aim_res.status == "fallback_cast":
                            fallback_casts += 1
                        if aim_res.status == "stamina":
                            cont, ate_ok, exhausted_recoveries = self._try_fallback_eat(
                                runtime,
                                food_vision,
                                aim_res.frame,
                                auto_eat=auto_eat,
                                exhausted_recoveries=exhausted_recoveries,
                                reason="检测到角色没有力气无法继续抛竿",
                                fishing_vision=vision,
                                adapter=adapter,
                                dialogue_detector=detector,
                            )
                            if not cont:
                                break
                            if ate_ok:
                                eats += 1
                                runtime.log(f"抛竿时检测到「没有力气」提示，已按 Z 补充食物（累计 {eats} 次）。", detail=True)
                            continue
                        cast_aim_res = aim_res
                        cast_pre_frame = pre_frame
                        cast_water_type = (
                            "bazaar_canal"
                            if (used_bazaar_detector and not used_coastal_detector)
                            else "freshwater_or_coast"
                        )
                        if aim_res.rejected_sources:
                            rejected_candidates += len(aim_res.rejected_sources)
                        if aim_res.target_is_gold:
                            gold_casts += 1
                            gold_meta = {
                                "frame_kind": "pre_aim",
                                "water_type": cast_water_type,
                                "source": aim_res.target_source,
                                "is_gold": True,
                            }
                            if aim_res.target_box is not None:
                                gold_meta["box"] = [int(v) for v in aim_res.target_box]
                            if aim_res.target_conf is not None:
                                gold_meta["ai_conf"] = round(float(aim_res.target_conf), 3)
                            sampler.submit(pre_frame, "gold_fish", meta=gold_meta, priority=True)
                    else:
                        adapter.check()
                        _set_left_hold(adapter, True)
                        try:
                            adapter.wait(cast_hold, restore=False)
                        finally:
                            _set_left_hold(adapter, False)

                    # Wait briefly for cast animation to hide the Tab tool badge.
                    cast_confirm_deadline = task_time.monotonic() + 2.2
                    cast_confirmed = not vision.tool_tab_ready
                    exhausted_toast = False
                    check_frame = pre_frame
                    while task_time.monotonic() < cast_confirm_deadline and not runtime.stopped:
                        runtime.sleep(0.12)
                        check_frame = runtime.capture()
                        if vision.tool_tab_ready and not vision.is_tool_visible(check_frame):
                            # On 0 hunger, Tab briefly hides during the exhausted shake while a center toast pops up.
                            if runtime.find_text(NO_STAMINA_KEYWORDS, roi=CENTER_TOAST_ROI, frame=check_frame, ignore_case=True) is not None:
                                exhausted_toast = True
                            else:
                                cast_confirmed = True
                            break

                    if runtime.stopped:
                        return False

                    if not exhausted_toast and not cast_confirmed:
                        check_frame = runtime.capture()
                        if runtime.find_text(NO_STAMINA_KEYWORDS, roi=CENTER_TOAST_ROI, frame=check_frame, ignore_case=True) is not None:
                            exhausted_toast = True

                    if exhausted_toast:
                        cont, ate_ok, exhausted_recoveries = self._try_fallback_eat(
                            runtime,
                            food_vision,
                            check_frame,
                            auto_eat=auto_eat,
                            exhausted_recoveries=exhausted_recoveries,
                            reason="检测到角色没有力气无法继续抛竿",
                            fishing_vision=vision,
                            adapter=adapter,
                            dialogue_detector=detector,
                        )
                        if not cont:
                            break
                        if ate_ok:
                            eats += 1
                            runtime.log(f"抛竿时检测到「没有力气」提示，已按 Z 补充食物（累计 {eats} 次）。", detail=True)
                        continue

                    if not cast_confirmed:
                        if runtime.find_text(REJECT_CAST_KEYWORDS, roi=CENTER_TOAST_ROI, frame=check_frame, ignore_case=True) is not None:
                            runtime.log("当前位置离水面太远或无法抛竿，请靠近水边面向水面后再试。")
                            break
                        _flush_cast_samples("cast_unconfirmed")
                        casts += 1
                        cast_cancels += 1
                        runtime.log(f"第 {idx} 竿未确认进入钓鱼状态，重试抛竿。", detail=True)
                        runtime.sleep(0.6)
                        continue

                    casts += 1

                # ── Stage 2: Wait for golden hook bite icon ─────────────────────────
                bite_deadline = task_time.monotonic() + bite_timeout
                bite_start = task_time.monotonic()
                bite_hit: BiteHit | None = None
                early_dialogue = False
                cast_cancelled = False
                cancelled_by_stamina = False
                duration_expired_waiting = False
                tab_return_streak = 0
                occluded_hud_streak = 0
                last_popup_check_at = bite_start
                last_net_check_at = bite_start
                bite_net_status = ""
                frame = pre_frame

                while task_time.monotonic() < bite_deadline and not runtime.stopped:
                    if stop_ctrl.is_duration_reached():
                        duration_expired_waiting = True
                        break
                    frame = runtime.capture()
                    now_b = task_time.monotonic()

                    if (now_b - last_net_check_at) >= 1.0:
                        last_net_check_at = now_b
                        bite_net = network_guard.check_and_recover(
                            runtime,
                            frame,
                            fishing_vision=vision,
                            adapter=adapter,
                            require_visual_hint=True,
                            dismiss_overlay_fn=lambda img: bool(dismiss_fishing_blocking_popup(runtime, img)[0]),
                        )
                        if bite_net.fatal:
                            network_error_reason = bite_net.message
                            stop_reason = bite_net.message
                            bite_net_status = "failed"
                            break
                        if bite_net.status == "stopped":
                            bite_net_status = "stopped"
                            break
                        if bite_net.recovered:
                            bite_net_status = "recovered"
                            break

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
                            cleared, after_pop = dismiss_fishing_blocking_popup(runtime, frame)
                            if cleared:
                                tab_return_streak = 0
                                occluded_hud_streak = 0
                                if after_pop is not None:
                                    frame = after_pop
                                continue

                    # If Tab stays visible after cast settled, line was retracted/cancelled.
                    if vision.tool_tab_ready and (now_b - bite_start) >= 1.8:
                        if vision.is_tool_visible(frame):
                            tab_return_streak += 1
                            if tab_return_streak >= 3:
                                tab_net = network_guard.check_and_recover(
                                    runtime,
                                    frame,
                                    fishing_vision=vision,
                                    adapter=adapter,
                                    require_visual_hint=True,
                                    dismiss_overlay_fn=lambda img: bool(dismiss_fishing_blocking_popup(runtime, img)[0]),
                                )
                                if tab_net.fatal:
                                    network_error_reason = tab_net.message
                                    stop_reason = tab_net.message
                                    bite_net_status = "failed"
                                    break
                                if tab_net.status == "stopped":
                                    bite_net_status = "stopped"
                                    break
                                if tab_net.recovered:
                                    bite_net_status = "recovered"
                                    break
                                if (
                                    getattr(vision, "rod_action_ready", False)
                                    and callable(getattr(vision, "is_fishing_rod_equipped", None))
                                    and not vision.is_fishing_rod_equipped(frame)
                                ):
                                    cleared_tab, _ = dismiss_fishing_blocking_popup(runtime, frame)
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

                    runtime.sleep(0.06)

                if runtime.stopped or bite_net_status == "stopped":
                    return False

                if bite_net_status == "failed":
                    break

                if bite_net_status == "recovered":
                    if vision.tool_tab_ready:
                        if not ensure_fishing_rod_equipped(runtime, adapter, vision):
                            return False
                    continue

                if cast_cancelled:
                    if duration_expired_waiting or stop_ctrl.is_duration_reached():
                        stop_reason = stop_ctrl.duration_reason_label()
                        runtime.log(f"已满足自定义停止条件（{stop_reason}），定点自动钓鱼安全收尾。")
                        break
                    if cancelled_by_stamina:
                        casts = max(0, casts - 1)
                        cont, ate_ok, exhausted_recoveries = self._try_fallback_eat(
                            runtime,
                            food_vision,
                            frame,
                            auto_eat=auto_eat,
                            exhausted_recoveries=exhausted_recoveries,
                            reason="检测到角色没有力气无法抛竿",
                            fishing_vision=vision,
                            adapter=adapter,
                            dialogue_detector=detector,
                        )
                        if not cont:
                            break
                        if ate_ok:
                            eats += 1
                            runtime.log(f"检测到零体力空挥中断，已按 Z 补充食物（累计 {eats} 次）。", detail=True)
                        continue
                    _flush_cast_samples("cast_cancelled")
                    cast_cancels += 1
                    runtime.log(f"第 {idx} 竿状态回到主界面，准备下一竿。", detail=True)
                    runtime.sleep(0.5)
                    continue

                if duration_expired_waiting or (bite_hit is None and not early_dialogue and stop_ctrl.is_duration_reached()):
                    stop_reason = stop_ctrl.duration_reason_label()
                    runtime.log(f"已满足自定义停止条件（{stop_reason}），正在收竿并安全收尾。")
                    retract_cast_and_wait(runtime, adapter, vision)
                    break

                if bite_hit is None and not early_dialogue:
                    exhausted_recoveries = 0
                    bite_timeouts += 1
                    _flush_cast_samples("bite_timeout")
                    runtime.log(f"第 {idx} 竿等待 {bite_timeout:.0f}s 未检测到咬钩图标，收竿重抛。", detail=True)
                    runtime.diagnostic("fishing_bite_timeout", f"第 {idx} 竿等待咬钩超时")
                    retract_cast_and_wait(runtime, adapter, vision)
                    continue

                exhausted_recoveries = 0

                # ── Stage 3: Initial lift hold + red-line pulsed tapping + round region lock ─
                reel_outcome = "new_catch" if early_dialogue else "timeout"
                red_pauses = 0
                dialogue_catch_frame = frame if early_dialogue else None
                toast_catch_frames: tuple = ()
                reel_toast_detected = False
                if bite_hit is not None:
                    runtime.log(
                        f"第 {idx} 竿检测到咬钩图标（scale={bite_hit.scale:.2f}, cc={bite_hit.cc_score:.2f}, sq={bite_hit.sq_score:.2f}），按住左键收线。",
                        detail=True,
                    )
                    def _check_spot_reel_network(img):
                        nonlocal network_error_reason, stop_reason
                        reel_net = network_guard.check_and_recover(
                            runtime,
                            img,
                            fishing_vision=vision,
                            adapter=adapter,
                            require_visual_hint=True,
                            dismiss_overlay_fn=lambda f: bool(dismiss_fishing_blocking_popup(runtime, f)[0]),
                        )
                        if reel_net.fatal:
                            network_error_reason = reel_net.message
                            stop_reason = reel_net.message
                            return "failed"
                        if reel_net.recovered:
                            return "recovered"
                        if reel_net.status == "stopped":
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
                        detect_reticle=(
                            (lambda img: detect_runtime_reticle(coastal_vision, runtime, img))
                            if coastal_vision.reticle_ready
                            else None
                        ),
                        reel_timeout=reel_timeout,
                        allow_background=not adapter.capture_requires_foreground,
                        dismiss_blocking_popup=lambda img: bool(
                            dismiss_fishing_blocking_popup(runtime, img)[0]
                        ),
                        check_network_disconnect=_check_spot_reel_network,
                    )
                    reel_outcome = reel_result.outcome
                    red_pauses = reel_result.red_events
                    if reel_result.dialogue_frame is not None:
                        dialogue_catch_frame = reel_result.dialogue_frame
                    toast_catch_frames = reel_result.catch_toast_frames
                    reel_toast_detected = bool(getattr(reel_result, "toast_detected", False))

                if runtime.stopped or reel_outcome == "stopped":
                    stop_reason = "手动停止"
                    return False
                if reel_outcome == "network_failed":
                    break
                if reel_outcome == "network_recovered":
                    if vision.tool_tab_ready:
                        if not ensure_fishing_rod_equipped(runtime, adapter, vision):
                            return False
                    continue

                cast_is_gold = bool(cast_aim_res is not None and getattr(cast_aim_res, "target_is_gold", False))
                catch_rarity, catch_badge_bgr = inspect_catch_toast_rarity(toast_catch_frames)
                caught_name: str | None = None

                # ── Stage 4: Settle / dismiss new-catch dialogue & record harvest ──
                if reel_outcome == "new_catch":
                    catches += 1
                    new_catches += 1
                    if cast_is_gold:
                        gold_catches += 1
                    catch_info = finish_catch_dialogue(
                        runtime,
                        vision,
                        detector.detect,
                        dialogue_frame=dialogue_catch_frame,
                        toast_frames=toast_catch_frames,
                        harvest_counts=harvest_counts if record_harvest else None,
                    )
                    if runtime.stopped:
                        stop_reason = "手动停止"
                        return False
                    caught_name, caught_radiant = catch_info.name, catch_info.is_radiant
                    name_tag = f"「{caught_name}」" if caught_name else ""
                    radiant_tag = "【焕彩】" if caught_radiant else ""
                    runtime.log(
                        f"第 {idx} 竿触发新图鉴/渔获气泡{name_tag}{radiant_tag}（红线控线 {red_pauses} 次），自动关闭气泡。",
                        detail=True,
                    )
                    _flush_cast_samples(
                        "caught",
                        catch_name=caught_name,
                        catch_rarity=catch_rarity,
                        catch_badge_bgr=catch_badge_bgr,
                    )
                    stats_tracker.record_catch(
                        caught_name,
                        is_gold=cast_is_gold,
                        rarity=catch_rarity,
                        is_radiant=caught_radiant,
                        is_new=True,
                        red_pauses=red_pauses,
                        casts=casts,
                        eats=eats,
                        timeouts=bite_timeouts + reel_failures,
                    )
                elif reel_outcome == "caught":
                    if is_line_snap_after_reel(runtime, toast_detected=reel_toast_detected):
                        _flush_cast_samples("snapped")
                        reel_failures += 1
                        runtime.log(f"第 {idx} 竿检测到断线/脱钩提示，不计入钓获条数。", detail=True)
                    else:
                        catches += 1
                        if cast_is_gold:
                            gold_catches += 1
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
                        _flush_cast_samples(
                            "caught",
                            catch_name=caught_name,
                            catch_rarity=catch_rarity,
                            catch_badge_bgr=catch_badge_bgr,
                        )
                        name_tag = f"（{caught_name}）" if caught_name else ""
                        radiant_tag = "【焕彩】" if caught_radiant else ""
                        runtime.log(f"第 {idx} 竿成功收竿{name_tag}{radiant_tag}（红线控线 {red_pauses} 次）。", detail=True)
                        stats_tracker.record_catch(
                            caught_name,
                            is_gold=cast_is_gold,
                            rarity=catch_rarity,
                            is_radiant=caught_radiant,
                            is_new=False,
                            red_pauses=red_pauses,
                            casts=casts,
                            eats=eats,
                            timeouts=bite_timeouts + reel_failures,
                        )
                elif reel_outcome == "focus_lost":
                    _flush_cast_samples(reel_outcome)
                    reel_failures += 1
                    runtime.log(f"第 {idx} 竿收线期间游戏窗口不可捕获或已最小化，已安全松开左键。", detail=True)
                else:
                    _flush_cast_samples(reel_outcome)
                    reel_failures += 1
                    runtime.log(f"第 {idx} 竿收线超过 {reel_timeout:.0f}s，已安全松开左键。", detail=True)
                    runtime.diagnostic("fishing_reel_timeout", f"第 {idx} 竿收线超时（红线控线 {red_pauses} 次）")

                reached_reason = stop_ctrl.check(catches)
                if reached_reason is not None:
                    stop_reason = reached_reason
                    runtime.log(f"已满足自定义停止条件（{reached_reason}），定点自动钓鱼安全收尾。")
                    break

                runtime.sleep(0.55 if (reel_outcome == "caught" and record_harvest) else 0.65)
                if (
                    reel_outcome == "caught"
                    and auto_claim_footprints
                    and footprints_vision is not None
                    and not runtime.stopped
                ):
                    maybe_claim_hud_footprints(
                        runtime,
                        runtime.capture(),
                        footprints_vision,
                        footprints_state,
                        adapter=adapter,
                        now_fn=task_time.monotonic,
                    )
        finally:
            adapter.release()
            stats_tracker.finish(
                status=(
                    "stopped"
                    if (runtime.stopped or stop_reason == "手动停止")
                    else ("interrupted" if network_error_reason else "completed")
                ),
                stop_reason=network_error_reason or stop_reason or ("手动停止" if runtime.stopped else ""),
                casts=casts,
                catches=catches,
                gold_catches=gold_catches,
                eats=eats,
                timeouts=bite_timeouts + reel_failures,
                fish=harvest_counts,
                meta={
                    "auto_aim": aim_enabled,
                    "target_quality": target_quality,
                    "gold_casts": gold_casts,
                    **stop_ctrl.stats_meta(),
                },
            )
            from telemetry import record_task_metrics

            record_task_metrics(
                mode="spot",
                casts=casts,
                catches=catches,
                eats=eats,
                auto_aim=aim_enabled,
                target_quality=target_quality,
                hit_casts=hit_casts,
                fallback_casts=fallback_casts,
                gold_casts=gold_casts,
                rejected_candidates=rejected_candidates,
                cast_cancels=cast_cancels,
                bite_timeouts=bite_timeouts,
                reel_failures=reel_failures,
            )
            if runtime.stopped and casts > 0:
                runtime.log(_summary("已停止"), after_stop=True)

        if network_error_reason:
            return False

        runtime.log(_summary("结束"))
        return True

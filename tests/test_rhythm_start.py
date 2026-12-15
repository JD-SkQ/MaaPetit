"""Offline checks for the optional rhythm audio entry caption."""
from __future__ import annotations

from pathlib import Path
from shutil import copytree, ignore_patterns
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from maapetit.agent import rhythm_vision as rv
from maapetit.agent.game_view import DisplayProfile, require_game_frame
from maapetit.agent.img_types import Frame


_IMAGE_ROOT = rv.RESOURCE / "image" / "rhythm"


def _stage(caption: str = "start", *, background: tuple[int, int, int] = (220, 137, 180)) -> Frame:
    template = rv._load_rgba_template(_IMAGE_ROOT / f"banner_{caption}.png")
    assert template is not None
    bgr, mask = template
    h, w = bgr.shape[:2]
    x = (1280 - w) // 2
    frame = np.full((720, 1280, 3), background, dtype=np.uint8)
    np.copyto(frame[183:183 + h, x:x + w], bgr, where=mask > 0)
    return frame


class TestRhythmStart(unittest.TestCase):
    def test_opening_caption_across_display_profiles(self) -> None:
        reference = _stage()
        scale = 1.0
        vision = rv.RhythmVision(vertical_scale_fn=lambda: scale)
        self.assertTrue(vision.detect_start(reference))
        self.assertIsNone(vision.detect_banner(reference))
        for anchor_y in (0, 180, 360):
            with self.subTest(anchor_y=anchor_y):
                native = cv2.warpAffine(
                    reference,
                    np.array([[2, 0, 0], [0, 2, anchor_y * 160 / 720]], np.float32),
                    (2560, 1600),
                    borderMode=cv2.BORDER_REPLICATE,
                )
                viewport = require_game_frame(native, DisplayProfile.FULLSCREEN)
                scale = viewport.vertical_scale
                self.assertTrue(vision.detect_start(viewport.normalize(native)))
        scale = 1.0
        self.assertTrue(vision.detect_start(reference))

    def test_rejects_unrelated_screens_and_other_phases(self) -> None:
        vision = rv.RhythmVision()
        frame = _stage()
        self.assertFalse(vision.detect_start(frame[:360]))
        self.assertFalse(vision.detect_start(np.roll(frame, 150, axis=0)))
        self.assertFalse(vision.detect_start(_stage(background=(130, 130, 130))))
        for phase in ("LISTEN", "PLAY"):
            with self.subTest(phase=phase):
                stage = _stage(phase.lower())
                self.assertEqual(vision.detect_banner(stage), rv.BannerHit(phase))
                self.assertFalse(vision.detect_start(stage))

    def test_unavailable_start_image_does_not_break_visual_mode(self) -> None:
        start, listen = _stage(), _stage("listen")
        with TemporaryDirectory() as directory:
            root = Path(directory) / "rhythm"
            copytree(_IMAGE_ROOT, root, ignore=ignore_patterns("banner_start.png"))
            for empty_file in (False, True):
                if empty_file:
                    (root / "banner_start.png").touch()
                with self.subTest(empty_file=empty_file), patch.object(
                    rv, "_load_rgba_template", wraps=rv._load_rgba_template,
                ) as load:
                    vision = rv.RhythmVision(root)
                    self.assertTrue(vision.ready)
                    self.assertEqual(vision.detect_banner(listen), rv.BannerHit("LISTEN"))
                    self.assertNotIn(root / "banner_start.png", [call.args[0] for call in load.call_args_list])
                    load.reset_mock()
                    self.assertFalse(vision.detect_start(start))
                    self.assertFalse(vision.detect_start(start))
                    load.assert_called_once_with(root / "banner_start.png")
                    self.assertTrue(vision.ready)
                    self.assertEqual(vision.detect_banner(listen), rv.BannerHit("LISTEN"))

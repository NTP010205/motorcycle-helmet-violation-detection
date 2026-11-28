"""UI media contract tests; no model, OpenCV installation or backend patching."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.app import media


class FakeCV2:
    CAP_PROP_FPS = 5
    CAP_PROP_FRAME_COUNT = 7


class FakeCapture:
    """A deterministic decoder stand-in for UI iteration and cleanup only."""

    def __init__(self, frames=(), *, fps=29.97, total=None, opened=True):
        self.frames = list(frames)
        self.fps = fps
        self.total = len(self.frames) if total is None else total
        self.opened = opened
        self.read_count = 0
        self.release_count = 0

    def isOpened(self):
        return self.opened

    def get(self, prop):
        return self.fps if prop == FakeCV2.CAP_PROP_FPS else self.total

    def read(self):
        index = self.read_count
        self.read_count += 1
        if index >= len(self.frames):
            return False, None
        return True, self.frames[index]

    def release(self):
        self.release_count += 1


class ImageInputTests(unittest.TestCase):
    def test_png_is_bgr_original_resolution_without_changing_source(self):
        rgb = np.zeros((7, 11, 3), dtype=np.uint8)
        rgb[2, 4] = [239, 83, 17]
        original = rgb.copy()
        stream = BytesIO()
        Image.fromarray(rgb).save(stream, format="PNG")
        source_bytes = stream.getvalue()
        decoded = media.decode_image(source_bytes)
        self.assertEqual(decoded.shape, (7, 11, 3))
        self.assertEqual(decoded.dtype, np.uint8)
        self.assertTrue(decoded.flags.c_contiguous)
        np.testing.assert_array_equal(decoded[2, 4], [17, 83, 239])
        np.testing.assert_array_equal(rgb, original)
        self.assertEqual(source_bytes, stream.getvalue())

    def test_empty_and_corrupt_files_have_readable_errors(self):
        for content in (b"", b"not an image", b"\x89PNG\r\n\x1a\ntruncated"):
            with self.subTest(content=content), self.assertRaises(media.MediaError):
                media.decode_image(content)

    def test_file_content_is_validated_not_only_extension(self):
        stream = BytesIO()
        Image.new("RGB", (2, 2)).save(stream, format="GIF")
        with self.assertRaisesRegex(media.MediaError, "JPG"):
            media.decode_image(stream.getvalue())

    def test_png_export_keeps_pixels_and_input(self):
        source = Image.new("RGB", (9, 5), (31, 92, 183))
        original = source.tobytes()
        with Image.open(BytesIO(media.png_bytes(source))) as restored:
            self.assertEqual(restored.size, source.size)
            self.assertEqual(restored.getpixel((3, 2)), (31, 92, 183))
        self.assertEqual(source.tobytes(), original)


class MaskInputTests(unittest.TestCase):
    def test_blank_lines_and_original_pixel_bounds(self):
        self.assertEqual(media.parse_masks(" \n", 100, 80), [])
        self.assertEqual(
            media.parse_masks("0, 0, 100, 80\n\n10,20,30,40", 100, 80),
            [(0, 0, 100, 80), (10, 20, 30, 40)],
        )

    def test_invalid_masks_are_not_silently_clipped(self):
        invalid = ["1,2,3", "1,2,3,4,5", "a,2,3,4", "1.5,2,3,4",
                   "-1,2,3,4", "1,2,101,4", "1,2,3,81", "3,2,3,4", "1,4,3,2"]
        for text in invalid:
            with self.subTest(text=text), self.assertRaises(media.MediaError):
                media.parse_masks(text, 100, 80)


class VideoInputTests(unittest.TestCase):
    def setUp(self):
        self.frames = [np.full((4, 6, 3), i, dtype=np.uint8) for i in range(7)]
        self.path = Path("ui_outputs/not-opened-by-fake.mp4")

    def capture_patch(self, capture):
        # This is the UI-owned acquisition seam, never a backend API.
        return patch.object(media, "_open_capture", return_value=(capture, FakeCV2))

    def test_stride_retains_original_one_based_indices_and_actual_fps(self):
        capture = FakeCapture(self.frames, fps=29.97)
        originals = [frame.copy() for frame in self.frames]
        with self.capture_patch(capture):
            items = list(media.iter_video(self.path, stride=3, max_frames=20))
        self.assertEqual([item[0] for item in items], [1, 4, 7])
        self.assertEqual([item[1] for item in items], [29.97] * 3)
        self.assertAlmostEqual((items[1][0] - 1) / items[1][1], 3 / 29.97)
        self.assertIs(items[1][2], self.frames[3])
        for frame, original in zip(self.frames, originals):
            np.testing.assert_array_equal(frame, original)
        self.assertEqual(capture.release_count, 1)

    def test_preview_uses_decoded_dimensions_and_fps(self):
        capture = FakeCapture(self.frames, fps=23.976)
        with self.capture_patch(capture):
            info = media.video_info(self.path)
        self.assertEqual((info["width"], info["height"]), (6, 4))
        self.assertEqual(info["fps"], 23.976)
        self.assertEqual(info["total"], 7)
        self.assertIs(info["first"], self.frames[0])
        self.assertEqual(capture.release_count, 1)

    def test_unknown_or_invalid_fps_rejects_and_releases(self):
        for fps in (0.0, -1.0, float("nan"), float("inf")):
            capture = FakeCapture(self.frames, fps=fps)
            with self.subTest(fps=fps), self.capture_patch(capture):
                with self.assertRaisesRegex(media.MediaError, "FPS"):
                    list(media.iter_video(self.path))
            self.assertEqual(capture.release_count, 1)

    def test_unopenable_and_empty_video_release_capture(self):
        for capture in (FakeCapture(opened=False), FakeCapture()):
            with self.subTest(opened=capture.opened), self.capture_patch(capture):
                with self.assertRaises(media.MediaError):
                    media.video_info(self.path)
            self.assertEqual(capture.release_count, 1)

    def test_empty_video_iteration_is_an_error(self):
        capture = FakeCapture()
        with self.capture_patch(capture), self.assertRaises(media.MediaError):
            list(media.iter_video(self.path))
        self.assertEqual(capture.release_count, 1)

    def test_decode_stopping_before_reported_end_is_not_success(self):
        capture = FakeCapture(self.frames[:2], total=7)
        with self.capture_patch(capture), self.assertRaisesRegex(media.MediaError, "2/7"):
            list(media.iter_video(self.path, max_frames=20))
        self.assertEqual(capture.release_count, 1)

    def test_limit_stops_at_requested_count_and_releases(self):
        capture = FakeCapture(self.frames)
        with self.capture_patch(capture):
            items = list(media.iter_video(self.path, stride=2, max_frames=2))
        self.assertEqual([item[0] for item in items], [1, 3])
        self.assertEqual(capture.read_count, 3)
        self.assertEqual(capture.release_count, 1)

    def test_explicit_generator_close_releases_after_interruption(self):
        capture = FakeCapture(self.frames)
        with self.capture_patch(capture):
            frames = media.iter_video(self.path)
            next(frames)
            frames.close()
        self.assertEqual(capture.release_count, 1)

    def test_capture_context_releases_when_consumer_raises(self):
        capture = FakeCapture(self.frames)
        with self.capture_patch(capture), self.assertRaisesRegex(RuntimeError, "UI failure"):
            with media.video_capture(self.path):
                raise RuntimeError("UI failure")
        self.assertEqual(capture.release_count, 1)

    def test_unknown_total_still_decodes_to_end_without_fabrication(self):
        capture = FakeCapture(self.frames[:2], total=float("nan"))
        with self.capture_patch(capture):
            items = list(media.iter_video(self.path))
        self.assertEqual([item[0] for item in items], [1, 2])
        self.assertEqual(capture.release_count, 1)

    def test_invalid_iteration_options_do_not_open_capture(self):
        capture = FakeCapture(self.frames)
        for stride, limit in ((0, 2), (-1, 2), (1, 0)):
            with self.subTest(stride=stride, limit=limit), self.capture_patch(capture) as open_capture:
                with self.assertRaises(media.MediaError):
                    list(media.iter_video(self.path, stride=stride, max_frames=limit))
                open_capture.assert_not_called()


if __name__ == "__main__":
    unittest.main()

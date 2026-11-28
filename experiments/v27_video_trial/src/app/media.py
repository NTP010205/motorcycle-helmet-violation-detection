"""UI media lifecycle. Images sent to the backend keep their original resolution."""
from __future__ import annotations

from contextlib import contextmanager
from io import BytesIO
import math
from pathlib import Path
import tempfile
import warnings

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = ROOT / "ui_outputs"
SAMPLE_ROOT = ROOT / "dataset/detection/images/test"
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000


class MediaError(ValueError):
    """Readable upload/decoding error, safe to display in the UI."""


def samples() -> list[Path]:
    return sorted(p for p in SAMPLE_ROOT.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})


def new_session_directory() -> tempfile.TemporaryDirectory:
    directory = OUTPUT_ROOT / "sessions"
    directory.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(prefix="ui-", dir=directory)


def decode_image(data: bytes) -> np.ndarray:
    if not data:
        raise MediaError("Tệp ảnh rỗng. Hãy chọn một ảnh JPG hoặc PNG khác.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise MediaError("Tệp vượt giới hạn 200 MB của giao diện.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as image:
                if image.format not in {"JPEG", "PNG"}:
                    raise MediaError("Nội dung tệp phải là ảnh JPG hoặc PNG.")
                if image.width * image.height > MAX_IMAGE_PIXELS:
                    raise MediaError("Ảnh vượt giới hạn 40 triệu điểm ảnh của giao diện.")
                image.load()
                rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
                return np.ascontiguousarray(rgb[:, :, ::-1])
    except MediaError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as exc:
        raise MediaError("Không đọc được ảnh. Tệp có thể hỏng hoặc không đúng định dạng JPG/PNG.") from exc


def save_frame(frame: np.ndarray, path: Path) -> None:
    Image.fromarray(np.ascontiguousarray(frame[:, :, ::-1])).save(path, format="PNG")


def load_frame(path: Path) -> np.ndarray:
    return decode_image(path.read_bytes())


def _open_capture(path: Path):
    try:
        import cv2
    except ImportError as exc:
        raise MediaError("Chưa có OpenCV để đọc video. Cần môi trường backend do TV1–TV3 bàn giao.") from exc
    return cv2.VideoCapture(str(path)), cv2


@contextmanager
def video_capture(path: Path):
    cap, cv2 = _open_capture(path)
    try:
        if not cap.isOpened():
            raise MediaError("Không mở được video MP4. Hãy kiểm tra tệp hoặc codec video.")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            raise MediaError("Video không có FPS hợp lệ. Cần chuyển đổi tệp có FPS xác định trước khi phân tích.")
        total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        total = int(total) if math.isfinite(total) and total > 0 else None
        yield cap, fps, total
    finally:
        cap.release()


def video_info(path: Path) -> dict:
    with video_capture(path) as (cap, fps, total):
        ok, first = cap.read()
        if not ok or first is None or first.size == 0:
            raise MediaError("Video không có khung hình đọc được.")
        return {"fps": fps, "total": total, "width": first.shape[1],
                "height": first.shape[0], "first": first}


def iter_video(path: Path, stride: int = 1, max_frames: int = 120):
    """Yield (original one-based index, actual FPS, BGR image). No inference here."""
    if stride < 1 or max_frames < 1:
        raise MediaError("Bước lấy khung và số khung tối đa phải lớn hơn 0.")
    with video_capture(path) as (cap, fps, total):
        original_index = processed = 0
        while processed < max_frames:
            ok, frame = cap.read()
            if not ok:
                if original_index == 0:
                    raise MediaError("Video không có khung hình đọc được.")
                if total and original_index < total:
                    raise MediaError(f"Video dừng đọc ở khung {original_index}/{total}. Kết quả chưa hoàn tất.")
                break
            original_index += 1
            if (original_index - 1) % stride:
                continue
            processed += 1
            yield original_index, fps, frame


def parse_masks(text: str, width: int, height: int) -> list[tuple[int, int, int, int]]:
    masks = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            values = tuple(int(value.strip()) for value in line.split(","))
        except ValueError as exc:
            raise MediaError(f"Vùng che dòng {number}: dùng bốn số nguyên x1,y1,x2,y2.") from exc
        if len(values) != 4:
            raise MediaError(f"Vùng che dòng {number}: cần đúng bốn tọa độ x1,y1,x2,y2.")
        x1, y1, x2, y2 = values
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise MediaError(f"Vùng che dòng {number} phải nằm trong ảnh {width} × {height} px.")
        masks.append(values)
    return masks


def png_bytes(image: Image.Image) -> bytes:
    stream = BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()

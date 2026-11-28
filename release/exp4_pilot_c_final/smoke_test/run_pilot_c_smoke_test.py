"""Isolated integration smoke test for EXP4 Pilot C using a copy of the V29 demo registry.

Does NOT modify V25 defaults, RUN_DEMO.ps1, dataset files, or original checkpoints.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import yaml


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    here = Path(__file__).resolve().parent
    cfg = yaml.safe_load((here / "pilot_c_smoke_config.yaml").read_text(encoding="utf-8"))
    repo_root = here.parents[2]

    weights_path = (repo_root / cfg["weights_path"]).resolve()
    sample_image = (repo_root / cfg["sample_image"]).resolve()
    sample_video = (repo_root / cfg["sample_video"]).resolve()
    output_dir = (repo_root / cfg["output_dir"]).resolve()

    # Keep temporary smoke-test run artifacts separate from release/ and production defaults.
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(output_dir / "ultralytics_cfg"))

    # Verify V25 & default demo immutability before test
    protected_paths = [
        repo_root / "RUN_DEMO.ps1",
        repo_root / "experiments/v29_video_ab_demo/app.py",
        repo_root / "experiments/v29_video_ab_demo/runtime.py",
        repo_root / "experiments/v29_video_ab_demo/engine.py",
        repo_root / "experiments/v29_video_ab_demo/image_demo.py",
        repo_root / "configs/detector.yaml",
        repo_root / "runs/v25_yolov8m_trial/train/weights/best.pt",
    ]
    hashes_before = {p.relative_to(repo_root).as_posix(): sha256_file(p) for p in protected_paths}

    # Verify Pilot C weights SHA-256
    actual_sha = sha256_file(weights_path)
    assert actual_sha == cfg["expected_sha256"], f"SHA mismatch: {actual_sha}"

    # Bind Pilot C into process-local copy of V29 demo runtime (leave V25 default untouched)
    sys.path.insert(0, str(repo_root / "experiments/v29_video_ab_demo"))
    sys.path.insert(0, str(repo_root / "experiments/v27_video_trial/vendor"))
    import runtime
    from engine import process_video
    from image_demo import detect_image
    from src.detector.detect import FIVE_CLASS_NAMES

    assert runtime.DEFAULT_MODEL == "V25", "Default demo model must remain V25"
    model_key = cfg["model_key"]
    runtime.MODEL_PATHS[model_key] = weights_path
    runtime.MODEL_HASHES[model_key] = actual_sha
    runtime.backend.RUNTIME_ROOT = output_dir / "backend_runtime"

    # 1. Verify exact 5-class order on loaded YOLO model & TV1 constant
    from ultralytics import YOLO

    yolo_model = YOLO(str(weights_path))
    model_classes = [yolo_model.names[i] for i in range(5)]
    expected_classes = list(cfg["class_names"])
    assert model_classes == expected_classes, f"Class order mismatch: {model_classes}"
    assert [FIVE_CLASS_NAMES[i] for i in range(5)] == expected_classes

    # 2. Image smoke test through isolated copy of demo image_demo.detect_image
    import torch

    img_bytes = sample_image.read_bytes()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    img_res = detect_image(img_bytes, model_key, cfg["inference"]["device"])
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    # Warm second pass to measure steady-state inference without load overhead
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t2 = time.perf_counter()
    img_res_warm = detect_image(img_bytes, model_key, cfg["inference"]["device"])
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t3 = time.perf_counter()
    (output_dir / "smoke_image_result.png").write_bytes(img_res_warm["png"])

    # 3. Video clip smoke test through isolated copy of demo engine.process_video
    video_out = output_dir / "video_run"
    vid_report = process_video(
        sample_video,
        video_out,
        models=(model_key,),
        device=cfg["inference"]["device"],
        stride=int(cfg["video_stride"]),
        limit=int(cfg["video_limit_frames"]),
    )
    vid_stats = vid_report["models"][model_key]
    all_mp4_verified = len(vid_report["videos"]) == 3 and all(
        v["frames"] == int(cfg["video_limit_frames"]) and v["timestamps_verified"] and v["geometry_verified"]
        for v in vid_report["videos"]
    )
    assert all_mp4_verified, "MP4 output verification failed"

    # Verify V25 & default demo immutability after test
    hashes_after = {p.relative_to(repo_root).as_posix(): sha256_file(p) for p in protected_paths}
    assert hashes_before == hashes_after, "Protected V25/demo file modified!"
    assert runtime.DEFAULT_MODEL == "V25"

    raw_fps = vid_report["frames_analyzed"] / max(1e-9, vid_stats["raw_seconds"])
    result = {
        "status": "PASS",
        "model_key": model_key,
        "weights_relpath": "weights/best.pt",
        "weights_sha256": actual_sha,
        "sha256_verified": True,
        "class_names_verified": model_classes,
        "device": "cuda:0" if torch.cuda.is_available() else "cpu",
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "image_smoke": {
            "sample_image": sample_image.name,
            "cold_ms_including_load": round((t1 - t0) * 1000, 2),
            "warm_ms": round((t3 - t2) * 1000, 2),
            "warm_fps": round(1.0 / max(1e-9, t3 - t2), 2),
            "detections_total": len(img_res_warm["detections"]),
            "counts_by_class": img_res_warm["counts"],
            "invalid_geometry_count": len(img_res_warm["invalid_geometry"]),
        },
        "video_smoke": {
            "source_clip": sample_video.name,
            "frames_decoded": vid_report["frames_decoded"],
            "frames_analyzed": vid_report["frames_analyzed"],
            "mp4_outputs_verified": all_mp4_verified,
            "raw_detector_fps": round(raw_fps, 2),
            "pipeline_fps_no_encode": round(vid_stats["pipeline_fps"], 2),
            "end_to_end_fps_with_encode": round(vid_report["end_to_end_fps"], 2),
            "processing_seconds": round(vid_report["processing_seconds"], 2),
            "raw_detections": vid_stats["raw_detections"],
        },
        "v25_default_demo_unchanged": True,
        "protected_hashes_verified": hashes_after,
        "test_used": False,
        "test_status": "FINAL_TEST_PENDING",
    }
    (here / "SMOKE_TEST_RESULT.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

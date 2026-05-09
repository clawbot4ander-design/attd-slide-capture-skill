#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Capture ATTD Vimeo PowerPoint slides from the left 16:9 slide pane.

This is intentionally different from capturing the whole Vimeo recording.
Most ATTD 2026 recordings are 16:9 composites: slides on the left and the
speaker camera on the right.  The desired output is only the left slide pane,
with full-screen slide segments accepted when the recording itself switches to
full-screen slides.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np


DEFAULT_MANIFEST = Path(
    "/Users/ander/Documents/hermes-agent/ATTD2026/attd2026_audio_captions_vimeo/manifest.json"
)
DEFAULT_OUTPUT_ROOT = Path(
    "/Users/ander/documents/hermes-agent/attd2026/video2summary/attd2026_slide_captures_by_topic"
)


@dataclass
class Session:
    session_id: str
    title: str
    category: str
    vimeo_id: str


@dataclass
class CropBox:
    x: int
    y: int
    w: int
    h: int
    source: str
    score: float = 0.0

    def as_tuple(self) -> Tuple[int, int, int, int]:
        return self.x, self.y, self.w, self.h


@dataclass
class SlideRecord:
    index: int
    timestamp: float
    filename: str
    context_filename: str
    phash: str
    crop: CropBox
    reason: str


def slugify(text: str, max_len: int = 140) -> str:
    text = re.sub(r"[^\w\s.-]+", "", text, flags=re.UNICODE)
    text = re.sub(r"\s+", "-", text.strip())
    return text[:max_len].strip("-") or "untitled"


def hms(seconds: float) -> str:
    total = int(round(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h:02d}-{m:02d}-{s:02d}"
    return f"{m:02d}-{s:02d}"


def display_hms(seconds: float) -> str:
    return hms(seconds).replace("-", ":")


def phash_bgr(img: np.ndarray, size: int = 8) -> str:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(np.float32(small))
    low = dct[:size, :size]
    avg = np.mean(low[1:, 1:])
    bits = (low > avg).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return f"{value:0{size * size // 4}x}"


def hash_similarity(h1: str, h2: str) -> float:
    a = int(h1, 16)
    b = int(h2, 16)
    dist = bin(a ^ b).count("1")
    return 1.0 - dist / (len(h1) * 4)


def frame_score(img: np.ndarray) -> float:
    """Score slide-like content: edges and horizontal/vertical layout lines."""
    if img.size == 0:
        return 0.0
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (426, 240), interpolation=cv2.INTER_AREA)
    edges = cv2.Canny(gray, 50, 150)
    edge_density = float(np.mean(edges > 0))
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=45,
        minLineLength=28,
        maxLineGap=8,
    )
    hv = 0
    if lines is not None:
        for line in lines[:300]:
            x1, y1, x2, y2 = line[0]
            angle = abs(math.degrees(math.atan2(y2 - y1, x2 - x1)))
            if angle < 10 or angle > 170 or 80 < angle < 100:
                hv += 1
    contrast = float(np.std(gray)) / 64.0
    return edge_density * 8.0 + min(hv, 80) / 80.0 + min(contrast, 1.0)


def is_likely_slide_crop(img: np.ndarray) -> bool:
    """Reject speaker/stage-only panes while keeping real slide pages.

    The ATTD slide pane can be green, white, or mixed, but it usually has a
    meaningful amount of bright background plus layout/text edges. Dark stage
    camera shots tend to fail the brightness requirement even if podium lines
    create some edges.
    """
    if img.size == 0:
        return False
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean = float(np.mean(gray))
    bright_ratio = float(np.mean(gray > 145))
    mid_ratio = float(np.mean(gray > 80))
    score = frame_score(img)
    if mean < 45 and bright_ratio < 0.08:
        return False
    if mid_ratio < 0.22 and bright_ratio < 0.12:
        return False
    return score >= 0.55


def ratio_fallback_box(width: int, height: int) -> CropBox:
    """ATTD default left slide pane, scaled from confirmed 1280x720/1920x1080 frames."""
    w = round(width * 0.668)
    h = round(w * 9 / 16)
    x = round(width * 0.012)
    y = round(height * 0.114)
    if y + h > height:
        h = height - y
        w = round(h * 16 / 9)
    return CropBox(x=x, y=y, w=w, h=h, source="attd-left-16x9-fallback")


def detect_left_slide_box(frame: np.ndarray) -> CropBox:
    """Find the slightly-left 16:9 slide pane while excluding the speaker area."""
    height, width = frame.shape[:2]
    fallback = ratio_fallback_box(width, height)
    candidates: List[CropBox] = []

    # Search close to the known ATTD layout. This deliberately never enters the
    # right speaker camera region.
    for wr in np.linspace(0.62, 0.70, 9):
        w = int(round(width * wr))
        h = int(round(w * 9 / 16))
        if h >= height:
            continue
        for xr in np.linspace(0.000, 0.035, 8):
            x = int(round(width * xr))
            if x + w > width * 0.735:
                continue
            for yr in np.linspace(0.080, 0.145, 10):
                y = int(round(height * yr))
                if y + h > height:
                    continue
                crop = frame[y : y + h, x : x + w]
                score = frame_score(crop)
                # Favor the visually confirmed ATTD pane location so small
                # content changes do not jitter the crop from slide to slide.
                dx = abs(x - fallback.x) / max(width, 1)
                dy = abs(y - fallback.y) / max(height, 1)
                dw = abs(w - fallback.w) / max(width, 1)
                score -= (dx + dy + dw) * 2.5
                candidates.append(CropBox(x, y, w, h, "attd-left-16x9-detected", score))

    if not candidates:
        return fallback
    best = max(candidates, key=lambda c: c.score)
    # Avoid unstable overfitting when the candidate only barely beats fallback.
    fallback.score = frame_score(frame[fallback.y : fallback.y + fallback.h, fallback.x : fallback.x + fallback.w])
    if best.score < fallback.score + 0.05:
        return fallback
    return best


def calibrate_crop(cap: cv2.VideoCapture, sample_seconds: Sequence[float]) -> CropBox:
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    boxes: List[CropBox] = []
    for sec in sample_seconds:
        idx = int(sec * fps)
        if idx < 0 or idx >= total_frames:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        boxes.append(detect_left_slide_box(frame))
    if not boxes:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return ratio_fallback_box(width, height)

    def med(vals: Iterable[int]) -> int:
        return int(round(float(np.median(list(vals)))))

    return CropBox(
        x=med(b.x for b in boxes),
        y=med(b.y for b in boxes),
        w=med(b.w for b in boxes),
        h=med(b.h for b in boxes),
        source="attd-left-16x9-median",
        score=float(np.mean([b.score for b in boxes])),
    )


def is_fullscreen_slide(frame: np.ndarray) -> bool:
    """Allow frames where slides genuinely occupy the whole 16:9 video."""
    height, width = frame.shape[:2]
    left = ratio_fallback_box(width, height)
    right = frame[:, int(width * 0.72) :]
    # Speaker-camera regions tend to have faces/body texture and lower layout
    # structure. A full-screen slide usually has comparable structure across
    # the frame and no strong right-side person panel.
    whole_score = frame_score(frame)
    right_score = frame_score(right)
    left_score = frame_score(frame[left.y : left.y + left.h, left.x : left.x + left.w])
    return whole_score > 1.2 and right_score > left_score * 0.75


def crop_frame(
    frame: np.ndarray,
    slide_box: CropBox,
    allow_fullscreen: bool = False,
) -> Tuple[np.ndarray, CropBox, str]:
    if allow_fullscreen and is_fullscreen_slide(frame):
        h, w = frame.shape[:2]
        box = CropBox(0, 0, w, h, "fullscreen-16x9-slide")
        return frame, box, "fullscreen slide"
    x, y, w, h = slide_box.as_tuple()
    return frame[y : y + h, x : x + w], slide_box, "left slide pane"


def vimeo_hls_url(vimeo_id: str) -> str:
    with urllib.request.urlopen(f"https://player.vimeo.com/video/{vimeo_id}/config", timeout=30) as r:
        config = json.load(r)
    hls = config["request"]["files"]["hls"]
    cdn = hls["default_cdn"]
    return hls["cdns"][cdn].get("avc_url") or hls["cdns"][cdn]["url"]


def download_video(vimeo_id: str, out_path: Path, force: bool = False) -> Path:
    if out_path.exists() and out_path.stat().st_size > 1_000_000 and not force:
        return out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    hls = vimeo_hls_url(vimeo_id)
    tmp = out_path.with_suffix(".part.mp4")
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "warning",
        "-y",
        "-i",
        hls,
        "-map",
        "0:v:0",
        "-map",
        "0:a:0?",
        "-c",
        "copy",
        "-bsf:a",
        "aac_adtstoasc",
        str(tmp),
    ]
    subprocess.run(cmd, check=True)
    tmp.replace(out_path)
    return out_path


def extract_hls_sample_frames(
    hls_url: str,
    frame_dir: Path,
    step_seconds: float,
    force: bool = False,
) -> Tuple[float, int]:
    """Extract sampled frames from HLS without saving the full video."""
    frame_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(frame_dir.glob("frame_*.jpg"))
    sampled_fps = 1.0 / max(step_seconds, 0.1)
    if existing and not force:
        return sampled_fps, len(existing)

    for old in existing:
        old.unlink()

    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "warning",
        "-y",
        "-i",
        hls_url,
        "-map",
        "0:v:0",
        "-an",
        "-vf",
        f"fps={sampled_fps:.6f}",
        "-q:v",
        "2",
        str(frame_dir / "frame_%06d.jpg"),
    ]
    subprocess.run(cmd, check=True)
    return sampled_fps, len(list(frame_dir.glob("frame_*.jpg")))


def extract_hls_left_observation_frames(
    hls_url: str,
    frame_dir: Path,
    observation_fps: float,
    force: bool = False,
) -> Tuple[float, int]:
    """Extract a low-rate sequence of left slide-pane frames for change logic."""
    frame_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(frame_dir.glob("obs_*.jpg"))
    if existing and not force:
        return observation_fps, len(existing)
    for old in existing:
        old.unlink()
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "warning",
        "-y",
        "-i",
        hls_url,
        "-map",
        "0:v:0",
        "-an",
        "-vf",
        f"{ffmpeg_left_crop_filter()},fps={observation_fps:.6f}",
        "-q:v",
        "3",
        str(frame_dir / "obs_%06d.jpg"),
    ]
    subprocess.run(cmd, check=True)
    return observation_fps, len(list(frame_dir.glob("obs_*.jpg")))


def ffmpeg_left_crop_filter() -> str:
    """Crop expression for the stable ATTD left slide pane.

    Uses even dimensions for ffmpeg compatibility. This excludes the speaker
    camera region by design.
    """
    return (
        "crop="
        "w=trunc(iw*0.668/2)*2:"
        "h=trunc(iw*0.668*9/16/2)*2:"
        "x=trunc(iw*0.012/2)*2:"
        "y=trunc(ih*0.114/2)*2"
    )


def change_metrics(img1: np.ndarray, img2: np.ndarray) -> Tuple[float, float, float]:
    """Return mean difference, changed-pixel ratio, and pHash similarity."""
    small1 = cv2.resize(img1, (320, 180), interpolation=cv2.INTER_AREA)
    small2 = cv2.resize(img2, (320, 180), interpolation=cv2.INTER_AREA)
    gray1 = cv2.cvtColor(small1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(small2, cv2.COLOR_BGR2GRAY)
    diff = cv2.absdiff(gray1, gray2)
    mean_diff = float(np.mean(diff)) / 255.0
    changed_ratio = float(np.mean(diff > 18))
    hsim = hash_similarity(phash_bgr(small1), phash_bgr(small2))
    return mean_diff, changed_ratio, hsim


def capture_slides_from_stable_observations(
    frame_dir: Path,
    out_dir: Path,
    source_uri: str,
    observation_fps: float,
    stable_seconds: float = 1.0,
    mean_diff_threshold: float = 0.010,
    changed_ratio_threshold: float = 0.006,
    change_hash_threshold: float = 0.965,
    duplicate_threshold: float = 0.985,
    jpeg_quality: int = 95,
) -> List[SlideRecord]:
    """Save slides only after a detected transition settles.

    The observation cadence is not the capture rule; it is just how often we
    look. Capture happens when the left slide pane changes and then remains
    stable long enough to represent the new PowerPoint state.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    slide_dir = out_dir / "slides_left_16x9"
    slide_dir.mkdir(exist_ok=True)

    paths = sorted(frame_dir.glob("obs_*.jpg"))
    if not paths:
        raise RuntimeError(f"No observation frames found in {frame_dir}")

    first = cv2.imread(str(paths[0]))
    if first is None:
        raise RuntimeError(f"Cannot read observation frame: {paths[0]}")
    height, width = first.shape[:2]
    crop_box = CropBox(0, 0, width, height, "ffmpeg-left-stable-change-crop")

    records: List[SlideRecord] = []
    saved_hashes: List[str] = []
    last_saved_hash: Optional[str] = None
    prev = first
    transition_seen = True
    last_change_idx = 0
    stable_needed = max(1, int(round(stable_seconds * observation_fps)))

    def save_frame(frame: np.ndarray, sample_idx: int, reason: str) -> None:
        nonlocal last_saved_hash
        if not is_likely_slide_crop(frame):
            return
        h = phash_bgr(frame)
        if last_saved_hash is not None and hash_similarity(h, last_saved_hash) >= duplicate_threshold:
            return
        if any(hash_similarity(h, old) >= duplicate_threshold for old in saved_hashes[-40:]):
            return
        timestamp = sample_idx / observation_fps
        index = len(records) + 1
        stamp = hms(timestamp)
        slide_name = f"slide_{index:03d}_{stamp}_h{h[:8]}.jpg"
        cv2.imwrite(str(slide_dir / slide_name), frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        records.append(
            SlideRecord(
                index=index,
                timestamp=timestamp,
                filename=str(Path("slides_left_16x9") / slide_name),
                context_filename="",
                phash=h,
                crop=crop_box,
                reason=reason,
            )
        )
        last_saved_hash = h
        saved_hashes.append(h)

    # Keep the opening slide state.
    save_frame(first, 0, "initial stable left slide pane")

    for sample_idx, path in enumerate(paths[1:], 1):
        frame = cv2.imread(str(path))
        if frame is None:
            continue
        mean_diff, changed_ratio, hsim = change_metrics(prev, frame)
        changed = (
            mean_diff >= mean_diff_threshold
            or changed_ratio >= changed_ratio_threshold
            or hsim <= change_hash_threshold
        )
        if changed:
            transition_seen = True
            last_change_idx = sample_idx
        elif transition_seen and (sample_idx - last_change_idx) >= stable_needed:
            save_frame(frame, sample_idx, "stable after left-pane transition")
            transition_seen = False
        prev = frame

    # If the video ends shortly after a transition, keep the last observed state.
    if transition_seen and len(paths) > 1:
        tail = cv2.imread(str(paths[-1]))
        if tail is not None:
            save_frame(tail, len(paths) - 1, "tail stable/last observed left slide pane")

    duration = len(paths) / observation_fps if observation_fps else 0.0
    write_indexes(out_dir, source_uri, records, crop_box, duration, observation_fps, len(paths))
    return records


def extract_hls_scene_frames(
    hls_url: str,
    scene_dir: Path,
    scene_threshold: float,
    force: bool = False,
) -> List[float]:
    """Extract only frames where the left slide pane changes.

    Returns pts_time values parsed from ffmpeg showinfo. The full video is not
    saved; only selected cropped slide-pane JPEGs are written.
    """
    scene_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(scene_dir.glob("scene_*.jpg"))
    time_path = scene_dir / "scene_times.json"
    if existing and time_path.exists() and not force:
        return json.loads(time_path.read_text(encoding="utf-8"))

    for old in existing:
        old.unlink()

    vf = (
        f"{ffmpeg_left_crop_filter()},"
        f"select='eq(n\\,0)+gt(scene\\,{scene_threshold})',"
        "showinfo"
    )
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "info",
        "-y",
        "-i",
        hls_url,
        "-map",
        "0:v:0",
        "-an",
        "-vf",
        vf,
        "-vsync",
        "vfr",
        "-q:v",
        "2",
        str(scene_dir / "scene_%06d.jpg"),
    ]
    proc = subprocess.run(cmd, check=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    pts_times: List[float] = []
    for line in proc.stderr.splitlines():
        m = re.search(r"pts_time:([0-9.]+)", line)
        if m:
            pts_times.append(float(m.group(1)))
    image_count = len(list(scene_dir.glob("scene_*.jpg")))
    if len(pts_times) != image_count:
        pts_times = [float(i) for i in range(image_count)]
    time_path.write_text(json.dumps(pts_times, indent=2), encoding="utf-8")
    return pts_times


def calibrate_crop_from_images(paths: Sequence[Path]) -> CropBox:
    boxes: List[CropBox] = []
    if not paths:
        raise RuntimeError("No sampled frames available for crop calibration")
    sample_indices = sorted(set([0, len(paths) // 8, len(paths) // 4, len(paths) // 2, (len(paths) * 3) // 4]))
    for idx in sample_indices:
        if idx >= len(paths):
            continue
        frame = cv2.imread(str(paths[idx]))
        if frame is None:
            continue
        boxes.append(detect_left_slide_box(frame))
    if not boxes:
        frame = cv2.imread(str(paths[0]))
        if frame is None:
            raise RuntimeError("Cannot read sampled frames for crop calibration")
        height, width = frame.shape[:2]
        return ratio_fallback_box(width, height)

    def med(vals: Iterable[int]) -> int:
        return int(round(float(np.median(list(vals)))))

    return CropBox(
        x=med(b.x for b in boxes),
        y=med(b.y for b in boxes),
        w=med(b.w for b in boxes),
        h=med(b.h for b in boxes),
        source="attd-left-16x9-sampled-median",
        score=float(np.mean([b.score for b in boxes])),
    )


def capture_slides_from_scene_frames(
    scene_dir: Path,
    out_dir: Path,
    source_uri: str,
    scene_times: Sequence[float],
    similarity_threshold: float = 0.965,
    jpeg_quality: int = 95,
) -> List[SlideRecord]:
    """Deduplicate ffmpeg scene-change crops and write final slide captures."""
    out_dir.mkdir(parents=True, exist_ok=True)
    slide_dir = out_dir / "slides_left_16x9"
    slide_dir.mkdir(exist_ok=True)

    paths = sorted(scene_dir.glob("scene_*.jpg"))
    if not paths:
        raise RuntimeError(f"No scene frames found in {scene_dir}")

    records: List[SlideRecord] = []
    last_hash: Optional[str] = None
    seen_hashes: List[str] = []
    first = cv2.imread(str(paths[0]))
    if first is None:
        raise RuntimeError(f"Cannot read scene frame: {paths[0]}")
    height, width = first.shape[:2]
    crop_box = CropBox(0, 0, width, height, "ffmpeg-left-scene-crop")

    for i, path in enumerate(paths):
        frame = cv2.imread(str(path))
        if frame is None:
            continue
        if not is_likely_slide_crop(frame):
            continue
        h = phash_bgr(frame)
        if last_hash is not None and hash_similarity(h, last_hash) >= similarity_threshold:
            continue
        if any(hash_similarity(h, old) >= 0.985 for old in seen_hashes[-30:]):
            continue

        timestamp = scene_times[i] if i < len(scene_times) else float(i)
        index = len(records) + 1
        stamp = hms(timestamp)
        slide_name = f"slide_{index:03d}_{stamp}_h{h[:8]}.jpg"
        cv2.imwrite(str(slide_dir / slide_name), frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        records.append(
            SlideRecord(
                index=index,
                timestamp=timestamp,
                filename=str(Path("slides_left_16x9") / slide_name),
                context_filename="",
                phash=h,
                crop=crop_box,
                reason="left slide pane scene change",
            )
        )
        last_hash = h
        seen_hashes.append(h)

    duration = max(scene_times) if scene_times else 0.0
    write_indexes(out_dir, source_uri, records, crop_box, duration, 0.0, len(paths))
    return records


def capture_slides_from_sampled_frames(
    frame_dir: Path,
    out_dir: Path,
    source_uri: str,
    sampled_fps: float,
    min_interval_seconds: float = 2.0,
    similarity_threshold: float = 0.965,
    jpeg_quality: int = 95,
    allow_fullscreen: bool = False,
) -> List[SlideRecord]:
    out_dir.mkdir(parents=True, exist_ok=True)
    slide_dir = out_dir / "slides_left_16x9"
    context_dir = out_dir / "context_full_frame"
    slide_dir.mkdir(exist_ok=True)
    context_dir.mkdir(exist_ok=True)

    paths = sorted(frame_dir.glob("frame_*.jpg"))
    if not paths:
        raise RuntimeError(f"No sampled frames found in {frame_dir}")

    slide_box = calibrate_crop_from_images(paths)
    records: List[SlideRecord] = []
    last_hash: Optional[str] = None
    last_saved_t = -9999.0

    for sample_idx, path in enumerate(paths):
        frame = cv2.imread(str(path))
        if frame is None:
            continue
        timestamp = sample_idx / sampled_fps
        crop, crop_box, reason = crop_frame(frame, slide_box, allow_fullscreen=allow_fullscreen)
        if crop.size == 0 or not is_likely_slide_crop(crop):
            continue

        h = phash_bgr(crop)
        is_new = last_hash is None or hash_similarity(h, last_hash) < similarity_threshold
        if not is_new or timestamp - last_saved_t < min_interval_seconds:
            continue

        index = len(records) + 1
        stamp = hms(timestamp)
        slide_name = f"slide_{index:03d}_{stamp}_h{h[:8]}.jpg"
        context_name = f"context_{index:03d}_{stamp}.jpg"
        cv2.imwrite(str(slide_dir / slide_name), crop, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        cv2.imwrite(str(context_dir / context_name), frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
        records.append(
            SlideRecord(
                index=index,
                timestamp=timestamp,
                filename=str(Path("slides_left_16x9") / slide_name),
                context_filename=str(Path("context_full_frame") / context_name),
                phash=h,
                crop=crop_box,
                reason=reason,
            )
        )
        last_hash = h
        last_saved_t = timestamp

    duration = len(paths) / sampled_fps if sampled_fps else 0.0
    write_indexes(out_dir, source_uri, records, slide_box, duration, sampled_fps, len(paths))
    return records


def capture_slides(
    video_path: Path | str,
    out_dir: Path,
    step_seconds: float = 1.0,
    min_interval_seconds: float = 2.0,
    similarity_threshold: float = 0.965,
    jpeg_quality: int = 95,
    allow_fullscreen: bool = False,
    sample_seconds: Sequence[float] = (60, 120, 300, 600, 1200, 1800),
) -> List[SlideRecord]:
    out_dir.mkdir(parents=True, exist_ok=True)
    slide_dir = out_dir / "slides_left_16x9"
    context_dir = out_dir / "context_full_frame"
    slide_dir.mkdir(exist_ok=True)
    context_dir.mkdir(exist_ok=True)

    source_uri = str(video_path)
    cap = cv2.VideoCapture(source_uri)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {source_uri}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps else 0.0
    slide_box = calibrate_crop(cap, sample_seconds)

    records: List[SlideRecord] = []
    last_hash: Optional[str] = None
    last_saved_t = -9999.0
    frame_step = max(1, int(round(step_seconds * fps)))
    min_interval = max(0.0, min_interval_seconds)

    # Reopen after calibration. For HLS/network sources, sequential reads are
    # dramatically faster and more reliable than seeking once per sampled frame.
    cap.release()
    cap = cv2.VideoCapture(source_uri)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot reopen video after calibration: {source_uri}")

    next_process_frame = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        if frame_idx < next_process_frame:
            continue
        while next_process_frame <= frame_idx:
            next_process_frame += frame_step

        timestamp = frame_idx / fps
        crop, crop_box, reason = crop_frame(frame, slide_box, allow_fullscreen=allow_fullscreen)
        if crop.size == 0 or not is_likely_slide_crop(crop):
            continue

        h = phash_bgr(crop)
        is_new = last_hash is None or hash_similarity(h, last_hash) < similarity_threshold
        if not is_new:
            continue
        if timestamp - last_saved_t < min_interval:
            continue

        index = len(records) + 1
        stamp = hms(timestamp)
        slide_name = f"slide_{index:03d}_{stamp}_h{h[:8]}.jpg"
        context_name = f"context_{index:03d}_{stamp}.jpg"
        cv2.imwrite(str(slide_dir / slide_name), crop, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        cv2.imwrite(str(context_dir / context_name), frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
        records.append(
            SlideRecord(
                index=index,
                timestamp=timestamp,
                filename=str(Path("slides_left_16x9") / slide_name),
                context_filename=str(Path("context_full_frame") / context_name),
                phash=h,
                crop=crop_box,
                reason=reason,
            )
        )
        last_hash = h
        last_saved_t = timestamp

    cap.release()
    write_indexes(out_dir, source_uri, records, slide_box, duration, fps, total_frames)
    return records


def write_indexes(
    out_dir: Path,
    video_path: str,
    records: Sequence[SlideRecord],
    slide_box: CropBox,
    duration: float,
    fps: float,
    total_frames: int,
) -> None:
    metadata = {
        "video_path": str(video_path),
        "duration": duration,
        "fps": fps,
        "total_frames": total_frames,
        "calibrated_left_16x9_crop": asdict(slide_box),
        "slide_count": len(records),
        "slides": [
            {
                **asdict(r),
                "time": display_hms(r.timestamp),
                "crop": asdict(r.crop),
            }
            for r in records
        ],
    }
    (out_dir / "slides_left_16x9_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        "# ATTD Left 16:9 Slide Captures",
        "",
        f"- Source video: `{video_path}`",
        f"- Calibrated crop: `x={slide_box.x} y={slide_box.y} w={slide_box.w} h={slide_box.h}` ({slide_box.source})",
        f"- Captured slides: {len(records)}",
        "",
        "| # | Time | Slide | Context | Crop |",
        "|---:|---|---|---|---|",
    ]
    for r in records:
        c = r.crop
        lines.append(
            f"| {r.index} | {display_hms(r.timestamp)} | {r.filename} | "
            f"{r.context_filename} | {r.reason}; x={c.x} y={c.y} w={c.w} h={c.h} |"
        )
    (out_dir / "slides_left_16x9_index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_sessions(manifest: Path) -> List[Session]:
    data = json.loads(manifest.read_text(encoding="utf-8"))
    sessions: List[Session] = []
    for item in data:
        sessions.append(
            Session(
                session_id=str(item.get("sessionId") or item.get("session_id") or ""),
                title=item.get("title") or item.get("videoTitle") or "",
                category=item.get("category") or "Other",
                vimeo_id=str(item.get("vimeoId") or item.get("vimeo_id") or ""),
            )
        )
    return [s for s in sessions if s.vimeo_id]


def select_sessions(args: argparse.Namespace) -> List[Session]:
    sessions = load_sessions(args.manifest)
    if args.vimeo_id:
        wanted = set(args.vimeo_id)
        sessions = [s for s in sessions if s.vimeo_id in wanted]
        for vid in wanted - {s.vimeo_id for s in sessions}:
            sessions.append(Session(session_id="", title=f"Vimeo {vid}", category="Manual", vimeo_id=vid))
    if args.session_id:
        wanted_sessions = {str(x) for x in args.session_id}
        sessions = [s for s in sessions if s.session_id in wanted_sessions]
    if args.limit:
        sessions = sessions[: args.limit]
    return sessions


def session_output_dir(root: Path, session: Session) -> Path:
    prefix = f"{int(session.session_id):03d}_" if session.session_id.isdigit() else ""
    return root / slugify(session.category) / f"{prefix}{slugify(session.title)}__vimeo_{session.vimeo_id}"


def run_session(session: Session, args: argparse.Namespace) -> None:
    out_dir = session_output_dir(args.output_root, session)
    video_path = out_dir / f"source_vimeo_{session.vimeo_id}.mp4"
    print(f"\n=== {session.session_id or '?'} {session.title} ({session.vimeo_id}) ===", flush=True)
    if args.direct_hls:
        video_source = vimeo_hls_url(session.vimeo_id)
        if args.hls_mode == "stable":
            print("Using HLS stable transition detection (no full video download)", flush=True)
            frame_dir = out_dir / "_hls_observation_frames"
            observation_fps, frame_count = extract_hls_left_observation_frames(
                video_source,
                frame_dir,
                observation_fps=args.observation_fps,
                force=args.force_frames,
            )
            print(f"Observation frames: {frame_count} at {observation_fps:.3f} fps", flush=True)
            records = capture_slides_from_stable_observations(
                frame_dir=frame_dir,
                out_dir=out_dir,
                source_uri=video_source,
                observation_fps=observation_fps,
                stable_seconds=args.stable_seconds,
                mean_diff_threshold=args.mean_diff_threshold,
                changed_ratio_threshold=args.changed_ratio_threshold,
                change_hash_threshold=args.change_hash_threshold,
                duplicate_threshold=args.duplicate_threshold,
                jpeg_quality=args.jpeg_quality,
            )
        elif args.hls_mode == "scene":
            print("Using HLS left-pane scene detection (no full video download)", flush=True)
            frame_dir = out_dir / "_hls_scene_frames"
            scene_times = extract_hls_scene_frames(
                video_source,
                frame_dir,
                scene_threshold=args.scene_threshold,
                force=args.force_frames,
            )
            print(f"Scene candidates: {len(list(frame_dir.glob('scene_*.jpg')))}", flush=True)
            records = capture_slides_from_scene_frames(
                scene_dir=frame_dir,
                out_dir=out_dir,
                source_uri=video_source,
                scene_times=scene_times,
                similarity_threshold=args.similarity_threshold,
                jpeg_quality=args.jpeg_quality,
            )
        else:
            print("Using HLS sampled frames (no full video download)", flush=True)
            frame_dir = out_dir / "_hls_sampled_frames"
            sampled_fps, frame_count = extract_hls_sample_frames(
                video_source,
                frame_dir,
                step_seconds=args.step_seconds,
                force=args.force_frames,
            )
            print(f"Sampled {frame_count} frames at {sampled_fps:.3f} fps", flush=True)
            records = capture_slides_from_sampled_frames(
                frame_dir=frame_dir,
                out_dir=out_dir,
                source_uri=video_source,
                sampled_fps=sampled_fps,
                min_interval_seconds=args.min_interval_seconds,
                similarity_threshold=args.similarity_threshold,
                jpeg_quality=args.jpeg_quality,
                allow_fullscreen=args.allow_fullscreen,
            )
        if args.clean_frames:
            shutil.rmtree(frame_dir, ignore_errors=True)
        print(f"Captured {len(records)} left-pane slides -> {out_dir}", flush=True)
        return
    elif not args.skip_download:
        print(f"Downloading/using video: {video_path}", flush=True)
        download_video(session.vimeo_id, video_path, force=args.force_download)
        video_source = video_path
    elif not video_path.exists():
        raise FileNotFoundError(f"--skip-download was used but video is missing: {video_path}")
    else:
        video_source = video_path

    records = capture_slides(
        video_path=video_source,
        out_dir=out_dir,
        step_seconds=args.step_seconds,
        min_interval_seconds=args.min_interval_seconds,
        similarity_threshold=args.similarity_threshold,
        jpeg_quality=args.jpeg_quality,
        allow_fullscreen=args.allow_fullscreen,
    )
    print(f"Captured {len(records)} left-pane slides -> {out_dir}", flush=True)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    p.add_argument("--vimeo-id", action="append", help="Process a single Vimeo id; may repeat.")
    p.add_argument("--session-id", action="append", help="Process one manifest session id; may repeat.")
    p.add_argument("--limit", type=int, help="Process only the first N selected sessions.")
    p.add_argument("--skip-download", action="store_true")
    p.add_argument("--force-download", action="store_true")
    p.add_argument(
        "--direct-hls",
        action="store_true",
        help="Do not download the full video; sample frames from the current Vimeo HLS stream and capture slides from those frames.",
    )
    p.add_argument("--hls-mode", choices=("stable", "scene", "sample"), default="stable")
    p.add_argument("--observation-fps", type=float, default=1.0)
    p.add_argument("--stable-seconds", type=float, default=1.0)
    p.add_argument("--mean-diff-threshold", type=float, default=0.010)
    p.add_argument("--changed-ratio-threshold", type=float, default=0.006)
    p.add_argument("--change-hash-threshold", type=float, default=0.965)
    p.add_argument("--duplicate-threshold", type=float, default=0.985)
    p.add_argument("--scene-threshold", type=float, default=0.006)
    p.add_argument("--force-frames", action="store_true", help="Re-extract sampled HLS frames even if they already exist.")
    p.add_argument("--clean-frames", action="store_true", help="Delete sampled HLS frames after slide capture.")
    p.add_argument("--step-seconds", type=float, default=1.0)
    p.add_argument("--min-interval-seconds", type=float, default=2.0)
    p.add_argument("--similarity-threshold", type=float, default=0.965)
    p.add_argument("--jpeg-quality", type=int, default=95)
    p.add_argument(
        "--allow-fullscreen",
        action="store_true",
        help="Allow whole-frame captures for true full-screen slide segments. Default keeps only the left slide pane to avoid speaker faces.",
    )
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    sessions = select_sessions(args)
    if not sessions:
        print("No sessions selected.", file=sys.stderr)
        return 2
    args.output_root.mkdir(parents=True, exist_ok=True)
    started = time.time()
    errors = []
    for session in sessions:
        try:
            run_session(session, args)
        except Exception as exc:
            print(f"ERROR {session.vimeo_id}: {exc}", file=sys.stderr, flush=True)
            errors.append({"session": asdict(session), "error": str(exc)})
    if errors:
        (args.output_root / "errors.json").write_text(
            json.dumps(errors, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    elapsed = time.time() - started
    print(f"\nDone in {elapsed / 60:.1f} min; errors={len(errors)}", flush=True)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())

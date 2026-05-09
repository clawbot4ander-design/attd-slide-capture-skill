#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Prune highly similar ATTD slide captures to the best 2-3 per sequence.

The capture stage should bias toward not missing slide transitions. This
post-processing stage handles the opposite concern: repeated captures of the
same PowerPoint state or very similar animation states.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np


IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


@dataclass
class SlideFeature:
    path: Path
    index: int
    timestamp: float
    phash: str
    sharpness: float
    content_score: float
    gray_small: np.ndarray


def parse_time(path: Path) -> float:
    name = path.name
    m = re.search(r"_(\d{2})-(\d{2})-(\d{2})_", name)
    if m:
        return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
    m = re.search(r"_(\d{2})-(\d{2})_", name)
    if m:
        return int(m.group(1)) * 60 + int(m.group(2))
    return float("nan")


def hms(seconds: float) -> str:
    if math.isnan(seconds):
        return ""
    total = int(round(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def phash(img: np.ndarray, size: int = 8) -> str:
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
    return 1.0 - bin(int(h1, 16) ^ int(h2, 16)).count("1") / (len(h1) * 4)


def pixel_similarity(a: np.ndarray, b: np.ndarray) -> float:
    diff = a.astype(np.float32) - b.astype(np.float32)
    mse = float(np.mean(diff * diff))
    return 1.0 - min(mse / (255.0 * 255.0), 1.0)


def content_score(img: np.ndarray) -> float:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (426, 240), interpolation=cv2.INTER_AREA)
    edges = cv2.Canny(small, 50, 150)
    edge_density = float(np.mean(edges > 0))
    contrast = float(np.std(small)) / 64.0
    bright = float(np.mean(small > 145))
    return edge_density * 8.0 + min(contrast, 1.0) + min(bright, 0.8)


def looks_like_non_slide_stage(img: np.ndarray) -> bool:
    """Conservative reject for dark stage/panel camera shots.

    This is intentionally applied only in the final pruned copy. The capture
    stage can keep borderline frames; this stage keeps them out of the deck.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean = float(np.mean(gray))
    bright = float(np.mean(gray > 145))
    mid = float(np.mean(gray > 80))
    # Most true slide pages are white/bright or at least have a substantial
    # bright text/graphic area. Stage shots in this corpus are dark, with just
    # small podium signage producing bright pixels.
    return mean < 85 and bright < 0.20 and mid < 0.38


def load_feature(path: Path, index: int) -> Optional[SlideFeature]:
    img = cv2.imread(str(path))
    if img is None:
        return None
    if looks_like_non_slide_stage(img):
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray_small = cv2.resize(gray, (192, 108), interpolation=cv2.INTER_AREA)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return SlideFeature(
        path=path,
        index=index,
        timestamp=parse_time(path),
        phash=phash(img),
        sharpness=sharpness,
        content_score=content_score(img),
        gray_small=gray_small,
    )


def are_similar(a: SlideFeature, b: SlideFeature, phash_threshold: float, pixel_threshold: float) -> bool:
    hsim = hash_similarity(a.phash, b.phash)
    psim = pixel_similarity(a.gray_small, b.gray_small)
    return hsim >= phash_threshold or psim >= pixel_threshold


def group_consecutive(features: Sequence[SlideFeature], phash_threshold: float, pixel_threshold: float) -> List[List[SlideFeature]]:
    groups: List[List[SlideFeature]] = []
    current: List[SlideFeature] = []
    for feat in features:
        if not current:
            current = [feat]
            continue
        # Compare to the last item and the first item of the run. This keeps a
        # slow animation together without accidentally merging a whole session.
        if are_similar(current[-1], feat, phash_threshold, pixel_threshold) or are_similar(
            current[0], feat, phash_threshold, pixel_threshold
        ):
            current.append(feat)
        else:
            groups.append(current)
            current = [feat]
    if current:
        groups.append(current)
    return groups


def quality(feat: SlideFeature) -> float:
    return math.log1p(feat.sharpness) + feat.content_score


def select_from_group(group: Sequence[SlideFeature], max_keep: int) -> List[SlideFeature]:
    if len(group) <= max_keep:
        return list(group)
    # Always consider the sharpest/most content-rich frame first, then add
    # frames that are most visually different from what we already kept.
    candidates = sorted(group, key=quality, reverse=True)
    kept = [candidates[0]]
    while len(kept) < max_keep and len(kept) < len(group):
        best = None
        best_score = -1.0
        for cand in candidates:
            if cand in kept:
                continue
            diversity = min(1.0 - pixel_similarity(cand.gray_small, k.gray_small) for k in kept)
            score = quality(cand) + diversity * 2.0
            if score > best_score:
                best_score = score
                best = cand
        if best is None:
            break
        kept.append(best)
    return sorted(kept, key=lambda f: f.index)


def resolve_slide_dir(path: Path) -> Path:
    if path.name == "slides_left_16x9":
        return path
    candidate = path / "slides_left_16x9"
    if candidate.is_dir():
        return candidate
    raise FileNotFoundError(f"Cannot find slides_left_16x9 under {path}")


def make_contact_sheet(image_paths: Sequence[Path], out_path: Path, max_images: int = 60) -> None:
    if not image_paths:
        return
    n = min(max_images, len(image_paths))
    idxs = [round(i * (len(image_paths) - 1) / (n - 1)) for i in range(n)] if n > 1 else [0]
    thumbs = []
    for idx in idxs:
        img = cv2.imread(str(image_paths[idx]))
        if img is None:
            continue
        thumb = cv2.resize(img, (240, 135), interpolation=cv2.INTER_AREA)
        cv2.putText(thumb, str(idx + 1), (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2, cv2.LINE_AA)
        thumbs.append(thumb)
    cols = 5
    rows = math.ceil(len(thumbs) / cols)
    sheet = 255 * np.ones((rows * 135, cols * 240, 3), dtype="uint8")
    for i, thumb in enumerate(thumbs):
        y = (i // cols) * 135
        x = (i % cols) * 240
        sheet[y : y + 135, x : x + 240] = thumb
    cv2.imwrite(str(out_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])


def prune(
    session_or_slide_dir: Path,
    max_keep: int,
    phash_threshold: float,
    pixel_threshold: float,
    output_name: str,
) -> Path:
    slide_dir = resolve_slide_dir(session_or_slide_dir)
    session_dir = slide_dir.parent
    out_dir = session_dir / output_name
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    paths = sorted([p for p in slide_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS])
    features = [f for i, p in enumerate(paths, 1) if (f := load_feature(p, i)) is not None]
    groups = group_consecutive(features, phash_threshold, pixel_threshold)

    kept: List[SlideFeature] = []
    report_groups = []
    for group_idx, group in enumerate(groups, 1):
        selected = select_from_group(group, max_keep)
        kept.extend(selected)
        report_groups.append(
            {
                "group": group_idx,
                "input_count": len(group),
                "kept_count": len(selected),
                "start_index": group[0].index,
                "end_index": group[-1].index,
                "start_time": hms(group[0].timestamp),
                "end_time": hms(group[-1].timestamp),
                "kept": [s.path.name for s in selected],
            }
        )

    for new_idx, feat in enumerate(kept, 1):
        new_name = re.sub(r"^slide_\d+", f"slide_{new_idx:03d}", feat.path.name)
        shutil.copy2(feat.path, out_dir / new_name)

    report = {
        "source": str(slide_dir),
        "output": str(out_dir),
        "raw_input_count": len(paths),
        "rejected_non_slide_count": len(paths) - len(features),
        "input_count": len(features),
        "kept_count": len(kept),
        "removed_count": len(features) - len(kept),
        "max_keep_per_similar_group": max_keep,
        "phash_threshold": phash_threshold,
        "pixel_threshold": pixel_threshold,
        "groups": report_groups,
    }
    (session_dir / f"{output_name}_prune_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    make_contact_sheet([out_dir / p.name for p in sorted(out_dir.iterdir()) if p.suffix.lower() in IMAGE_EXTS], session_dir / f"{output_name}_contact_sheet.jpg")
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "raw_input_count",
                    "rejected_non_slide_count",
                    "input_count",
                    "kept_count",
                    "removed_count",
                    "output",
                )
            },
            indent=2,
        )
    )
    return out_dir


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path, help="Session folder or slides_left_16x9 folder")
    p.add_argument("--max-keep", type=int, default=3)
    p.add_argument("--phash-threshold", type=float, default=0.92)
    p.add_argument("--pixel-threshold", type=float, default=0.985)
    p.add_argument("--output-name", default="slides_left_16x9_pruned")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    prune(args.path, args.max_keep, args.phash_threshold, args.pixel_threshold, args.output_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Collect ATTD Vimeo player/config/HLS URLs for batch processing.

This is the programmatic equivalent of using a browser sniffer such as
cat-catch: enumerate known ATTD sessions, ask Vimeo's player config for the
current signed media URLs, and write a manifest plus ready-to-run ffmpeg
commands.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shlex
import sys
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence


DEFAULT_MANIFEST = Path(
    "/Users/ander/Documents/hermes-agent/ATTD2026/attd2026_audio_captions_vimeo/manifest.json"
)
DEFAULT_OUTPUT = Path(
    "/Users/ander/documents/hermes-agent/attd2026/video2summary/attd2026_vimeo_media_urls"
)


def slugify(text: str, max_len: int = 140) -> str:
    text = re.sub(r"[^\w\s.-]+", "", text, flags=re.UNICODE)
    text = re.sub(r"\s+", "-", text.strip())
    return text[:max_len].strip("-") or "untitled"


def load_sessions(path: Path) -> List[Dict[str, str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for item in data:
        vid = str(item.get("vimeoId") or item.get("vimeo_id") or "")
        if not vid:
            continue
        rows.append(
            {
                "sessionId": str(item.get("sessionId") or item.get("session_id") or ""),
                "category": item.get("category") or "Other",
                "title": item.get("title") or item.get("videoTitle") or f"Vimeo {vid}",
                "vimeoId": vid,
            }
        )
    return rows


def fetch_config(vimeo_id: str) -> Dict:
    url = f"https://player.vimeo.com/video/{vimeo_id}/config"
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.load(r)


def pick_cdn_url(files: Dict, kind: str) -> str:
    group = files.get(kind) or {}
    cdn = group.get("default_cdn")
    cdns = group.get("cdns") or {}
    if cdn and cdn in cdns:
        return cdns[cdn].get("avc_url") or cdns[cdn].get("url") or ""
    for info in cdns.values():
        url = info.get("avc_url") or info.get("url")
        if url:
            return url
    return ""


def stream_qualities(files: Dict) -> str:
    streams = files.get("dash", {}).get("streams_avc") or files.get("dash", {}).get("streams") or []
    qualities = []
    for s in streams:
        q = s.get("quality")
        fps = s.get("fps")
        if q:
            qualities.append(f"{q}@{fps:g}fps" if isinstance(fps, (int, float)) else q)
    def key(q: str) -> int:
        m = re.search(r"(\d+)p", q)
        return int(m.group(1)) if m else 0
    return ",".join(sorted(set(qualities), key=key, reverse=True))


def collect(rows: Sequence[Dict[str, str]], limit: Optional[int] = None) -> List[Dict[str, str]]:
    results = []
    selected = rows[:limit] if limit else rows
    for i, row in enumerate(selected, 1):
        vid = row["vimeoId"]
        print(f"[{i}/{len(selected)}] {vid} {row['title']}", flush=True)
        cfg = fetch_config(vid)
        files = cfg["request"]["files"]
        hls_url = pick_cdn_url(files, "hls")
        dash_url = pick_cdn_url(files, "dash")
        result = {
            **row,
            "playerUrl": f"https://player.vimeo.com/video/{vid}",
            "configUrl": f"https://player.vimeo.com/video/{vid}/config",
            "hlsUrl": hls_url,
            "dashUrl": dash_url,
            "qualities": stream_qualities(files),
        }
        results.append(result)
    return results


def output_video_path(root: Path, row: Dict[str, str]) -> Path:
    prefix = f"{int(row['sessionId']):03d}_" if row.get("sessionId", "").isdigit() else ""
    folder = root / "videos" / slugify(row["category"])
    return folder / f"{prefix}{slugify(row['title'])}__vimeo_{row['vimeoId']}.mp4"


def ffmpeg_command(row: Dict[str, str], out_path: Path) -> str:
    # 0:v:0 is the highest-quality video rendition in Vimeo's HLS playlist for
    # these ATTD streams; keep audio optional.
    args = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "warning",
        "-y",
        "-i",
        row["hlsUrl"],
        "-map",
        "0:v:0",
        "-map",
        "0:a:0?",
        "-c",
        "copy",
        "-bsf:a",
        "aac_adtstoasc",
        str(out_path),
    ]
    return " ".join(shlex.quote(a) for a in args)


def write_outputs(rows: Sequence[Dict[str, str]], out_root: Path) -> None:
    out_root.mkdir(parents=True, exist_ok=True)
    json_path = out_root / "vimeo_media_urls.json"
    csv_path = out_root / "vimeo_media_urls.csv"
    sh_path = out_root / "download_1080p_ffmpeg.sh"

    json_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "sessionId",
            "category",
            "title",
            "vimeoId",
            "playerUrl",
            "configUrl",
            "qualities",
            "hlsUrl",
            "dashUrl",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})

    commands = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f"cd {shlex.quote(str(out_root))}",
        "",
    ]
    for row in rows:
        out_path = output_video_path(out_root, row)
        commands.append(f"mkdir -p {shlex.quote(str(out_path.parent))}")
        commands.append(ffmpeg_command(row, out_path))
        commands.append("")
    sh_path.write_text("\n".join(commands), encoding="utf-8")
    sh_path.chmod(0o755)
    print(f"Wrote {json_path}")
    print(f"Wrote {csv_path}")
    print(f"Wrote {sh_path}")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--limit", type=int)
    p.add_argument("--vimeo-id", action="append")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    rows = load_sessions(args.manifest)
    if args.vimeo_id:
        wanted = set(args.vimeo_id)
        rows = [r for r in rows if r["vimeoId"] in wanted]
    if not rows:
        print("No Vimeo sessions selected.", file=sys.stderr)
        return 2
    results = collect(rows, limit=args.limit)
    write_outputs(results, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

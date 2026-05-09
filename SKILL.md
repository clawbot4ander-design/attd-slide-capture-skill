---
name: attd-slide-capture
description: Capture presentation slides from ATTD/conference VOD pages and Vimeo/HLS streams without downloading full videos. Use when Codex needs to collect Vimeo/HLS media URLs, locate the fixed left 16:9 PowerPoint slide pane, extract slide frames on transitions rather than fixed time intervals, avoid speaker/person crops, organize captures by topic/session, or prune near-duplicate slide images to the best 2-3 frames per similar slide state.
---

# ATTD Slide Capture

## Core Idea

Use the recording as an HLS frame source, not as a file that must always be downloaded. For ATTD-style composite videos, crop the stable left 16:9 slide pane, observe it at low FPS, detect visual changes, wait for the new frame to stabilize, then save one high-quality slide crop. Bias capture toward recall first, then prune highly similar captures afterward.

## Workflow

1. Collect media URLs with `scripts/attd_collect_vimeo_urls.py` when starting a batch or when old HLS URLs may have expired.
2. Capture slides with `scripts/attd_vimeo_slide_capture.py --direct-hls --hls-mode stable`.
3. Inspect the generated contact sheet and metadata for the first few sessions before scaling up.
4. Prune near duplicates with `scripts/attd_prune_similar_slides.py --max-keep 3`.
5. Keep original `slides_left_16x9` folders for audit; use `slides_left_16x9_pruned` for summaries, decks, or downstream review.

## Preferred Capture Settings

Use stable HLS mode unless there is a specific reason to experiment:

```bash
python scripts/attd_vimeo_slide_capture.py \
  --direct-hls \
  --hls-mode stable \
  --limit 10 \
  --observation-fps 1 \
  --stable-seconds 1 \
  --clean-frames
```

The stable mode uses ffmpeg to crop only the ATTD left slide pane and emit observation frames, then Python detects transition/stability. This is better than fixed time slicing because it avoids repeated copies of the same slide, and better than raw scene thresholding because it avoids thousands of transition/noise frames.

## Crop Rule

For the common ATTD 2026 layout, use only the slightly-left 16:9 pane, not the whole green frame and not the speaker camera area. The known stable crop is:

```text
x = 0.012 * input_width
w = 0.668 * input_width
y = 0.114 * input_height
h = w * 9 / 16
```

The capture script converts this to even ffmpeg crop dimensions. Full-screen slide segments can still be accepted if the recording itself switches to full-screen slides, but do not intentionally include speaker faces, stage shots, or discussion panels.

## Duplicate Philosophy

Do not try to solve every duplicate during capture. Capture should avoid missing slide transitions. Pruning should then group consecutive visually similar frames and keep the best 2-3 per group, using sharpness/content scoring plus diversity.

Run pruning on a session folder:

```bash
python scripts/attd_prune_similar_slides.py /path/to/session-folder \
  --max-keep 3 \
  --phash-threshold 0.92 \
  --pixel-threshold 0.985
```

The pruner writes:

- `slides_left_16x9_pruned/`
- `slides_left_16x9_pruned_prune_report.json`
- `slides_left_16x9_pruned_contact_sheet.jpg`

Review `raw_input_count`, `rejected_non_slide_count`, `input_count`, `kept_count`, and `removed_count`. A good run has no group keeping more than `max_keep`, and the contact sheet should mostly show slide crops rather than people or stage images.

## Batch Guidance

Regenerate Vimeo/HLS URL tables before a long batch because signed HLS URLs expire:

```bash
python scripts/attd_collect_vimeo_urls.py
```

Then run a small batch first:

```bash
python scripts/attd_vimeo_slide_capture.py \
  --direct-hls \
  --hls-mode stable \
  --limit 10 \
  --output-root /path/to/attd2026_slide_captures_stable_hls_test10 \
  --observation-fps 1 \
  --stable-seconds 1 \
  --clean-frames
```

After capture, prune each session folder. If the batch includes opening/closing ceremonies or panel discussions, expect many frames to be rejected as non-slide content.

## Dependencies

Use Python 3 with `opencv-python` and `numpy`. Install ffmpeg separately and ensure `ffmpeg` is on `PATH`. The scripts accept path options, but their defaults are tuned for the local ATTD 2026 workspace.

For deeper parameter notes, read `references/parameters.md` only when thresholds need adjustment.

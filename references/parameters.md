# ATTD Slide Capture Parameters

## URL Collection

`attd_collect_vimeo_urls.py` reads an ATTD manifest containing Vimeo IDs, fetches Vimeo player config JSON, and writes `vimeo_media_urls.json`, `vimeo_media_urls.csv`, and a helper ffmpeg download script. HLS URLs are signed and temporary; regenerate them before a fresh capture batch.

## Stable HLS Capture

Use `--direct-hls --hls-mode stable` as the default. This mode extracts low-rate observation frames from the left slide pane and saves only after a visual change has settled.

Recommended defaults:

```text
--observation-fps 1
--stable-seconds 1
--mean-diff-threshold 0.010
--changed-ratio-threshold 0.006
--change-hash-threshold 0.965
--duplicate-threshold 0.985
```

Raise thresholds if there are too many tiny animation captures. Lower thresholds if slide changes are missed. Prefer changing one value at a time and checking the contact sheet before running the whole corpus.

## Pruning

Use `attd_prune_similar_slides.py` after capture. Its job is to reduce repeated animation states and remove obvious non-slide dark stage/person frames from the final deck-ready output.

Recommended defaults:

```text
--max-keep 3
--phash-threshold 0.92
--pixel-threshold 0.985
```

If near-identical duplicates remain, lower `--pixel-threshold` slightly, for example `0.980`. If distinct animation steps disappear, raise `--phash-threshold` or `--pixel-threshold`.

## QA Signals

Good output usually has:

- A pruned contact sheet dominated by actual slide crops.
- `groups_over_3 = 0` when checking the report.
- Some `rejected_non_slide_count` for sessions with stage/opening/discussion segments.
- Originals preserved in `slides_left_16x9` for later audit.

Example report check:

```bash
jq '{
  raw_input_count,
  rejected_non_slide_count,
  input_count,
  kept_count,
  removed_count,
  groups_over_3: [.groups[] | select(.kept_count > 3)] | length
}' /path/to/slides_left_16x9_pruned_prune_report.json
```

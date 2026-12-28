"""Experiment B judge_capture.v1 rows -> ms-swift SFT JSONL with READY / NOT_READY distance-bin labels.

Usage: PYTHONPATH=src python -m frontier_disassembly.b_to_vlm_dataset [--root data/b_raw] [--out DIR] [--dry-run] [--limit N]

Rows: data/b_raw/<config_id>/<run_dir>/<component>/episode_*/records.jsonl, live rows whose two native images exist.
Images: both 1280x720 natives by absolute path, never copied or resized; order is BASE first, WRIST second.
Label from geometry.error_mm_tool (tool frame, x = finger axis) and the component's success region in the config:
  READY when inside the region (each bound widened by --region-tol-mm, default 0.5 mm, for measurement noise:
  cpu_fan and ram have z = [0, 0]); else "NOT_READY <bin> <dir>[ up]" with bin by the 3-D norm
  (<10mm, 10-20mm, 20-40mm, >40mm), dir = sign of the larger of |x|, |y| (+x/-x/+y/-y), " up" when z > 5 mm.
Split: --val-configs (default config_002) -> val.jsonl, others -> train.jsonl; infer_val.jsonl is val.jsonl's user
turns only, line for line. report.json holds per split x component x label counts and skip reasons.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from . import experiment_b as B

DEFAULT_CONFIG = "configs/experiment_b.example.json"
DEFAULT_NAME = "judge_bins_v1"
BINS = ((10.0, "<10mm"), (20.0, "10-20mm"), (40.0, "20-40mm"))
FAR_BIN = ">40mm"
UP_MM = 5.0
REGION_TOL_MM = 0.5
IMAGE_ORDER = ("base_native", "wrist_native")
PROMPT = "<image><image>Component: {component}. Is the gripper ready to grasp it? If not, how far and in which direction (tool frame: x = finger axis)?"


def region_bounds(cfg: dict[str, Any], component: str) -> dict[str, tuple[float, float]]:
    """The component's success region in the tool frame, via experiment_b.component_geometry / geometry_bounds_mm."""
    geom, problems = B.component_geometry(cfg, component)
    if problems:
        raise SystemExit(f"config region for {component} unusable: {problems}")
    return B.geometry_bounds_mm(geom)


def label(err: dict[str, float], bounds: dict[str, tuple[float, float]], tol_mm: float) -> str:
    if all(bounds[a][0] - tol_mm <= err[a] <= bounds[a][1] + tol_mm for a in B.AXES):
        return "READY"
    dist = math.sqrt(sum(err[a] ** 2 for a in B.AXES))
    bin_ = next((name for edge, name in BINS if dist < edge), FAR_BIN)
    axis = "x" if abs(err["x"]) >= abs(err["y"]) else "y"
    text = f"NOT_READY {bin_} {'+' if err[axis] >= 0 else '-'}{axis}"
    return text + " up" if err["z"] > UP_MM else text


def build_row(rec: dict[str, Any], episode: Path, config_id: str, bounds: dict[str, tuple[float, float]], tol_mm: float) -> tuple[dict[str, Any] | None, str | None]:
    """One ms-swift row, or the skip reason."""
    if rec.get("provenance", {}).get("world_mode") != "live":
        return None, "not_live"
    err = rec.get("geometry", {}).get("error_mm_tool")
    if not err:
        return None, "missing_geometry"
    images = [(episode / rec["images"][view]["path"]).resolve() for view in IMAGE_ORDER]
    if not all(p.is_file() for p in images):
        return None, "missing_image"
    comp = rec["component"]
    return {
        "messages": [{"role": "user", "content": PROMPT.format(component=comp)}, {"role": "assistant", "content": label(err, bounds, tol_mm)}],
        "images": [str(p) for p in images],
        "meta": {
            "component": comp, "config_id": config_id, "board_id": rec["board_id"], "phase": rec["phase"], "settled": rec["settled"],
            "moving": rec["moving"], "distance_mm": round(math.sqrt(sum(err[a] ** 2 for a in B.AXES)), 1), "error_mm_tool": err,
            "sample_id": rec["sample_id"], "timestamp": rec["timestamp"],
        },
    }, None


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="b_to_vlm_dataset", description=__doc__.splitlines()[0])
    p.add_argument("--root", default="data/b_raw", help="B output root")
    p.add_argument("--config", default=DEFAULT_CONFIG, help="experiment B config holding the success regions")
    p.add_argument("--out", default=None, help=f"output dir (default data/b_vlm/{DEFAULT_NAME})")
    p.add_argument("--val-configs", default="config_002", help="comma-separated config ids for val.jsonl")
    p.add_argument("--region-tol-mm", type=float, default=REGION_TOL_MM, help="widen each region bound by this much (measurement noise)")
    p.add_argument("--dry-run", action="store_true", help="write only report.json")
    p.add_argument("--limit", type=int, default=None, help="stop after N rows (smoke runs)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = B.load_config(args.config)
    bounds = {c: region_bounds(cfg, c) for c in cfg["components"]}
    val_configs = args.val_configs.split(",")
    out = Path(args.out or f"data/b_vlm/{DEFAULT_NAME}")
    out.mkdir(parents=True, exist_ok=True)

    rows: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    counts: dict[str, dict[str, Counter]] = {"train": defaultdict(Counter), "val": defaultdict(Counter)}
    skipped: Counter = Counter()
    skipped_by_run: dict[str, Counter] = defaultdict(Counter)
    root = Path(args.root)
    done = False
    for path in sorted(root.glob("*/*/*/episode_*/records.jsonl")):
        config_id, run_dir = path.relative_to(root).parts[:2]
        split = "val" if config_id in val_configs else "train"
        for line in path.read_text().splitlines():
            rec = json.loads(line)
            row, reason = build_row(rec, path.parent, config_id, bounds[rec["component"]], args.region_tol_mm)
            if reason:
                skipped[reason] += 1
                skipped_by_run[f"{config_id}/{run_dir}"][reason] += 1
                continue
            rows[split].append(row)
            counts[split][row["meta"]["component"]][row["messages"][1]["content"]] += 1
            done = args.limit is not None and len(rows["train"]) + len(rows["val"]) >= args.limit
            if done:
                break
        if done:
            break

    if not args.dry_run:
        for split, name in (("train", "train.jsonl"), ("val", "val.jsonl")):
            (out / name).write_text("".join(json.dumps(r) + "\n" for r in rows[split]))
        infer = [{"messages": [r["messages"][0]], "images": r["images"]} for r in rows["val"]]
        (out / "infer_val.jsonl").write_text("".join(json.dumps(r) + "\n" for r in infer))
    report = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dry_run": args.dry_run,
        "root": str(root),
        "out": str(out),
        "config": args.config,
        "regions_mm": {c: {a: list(b[a]) for a in B.AXES} for c, b in bounds.items()},
        "region_tol_mm": args.region_tol_mm,
        "val_configs": val_configs,
        "limit": args.limit,
        "image_order": list(IMAGE_ORDER),
        "label_rule": "READY inside region (+tol); else NOT_READY <bin by 3-D norm: <10mm|10-20mm|20-40mm|>40mm> <+x|-x|+y|-y by larger of |x|,|y|>[ up if z > 5 mm]",
        "rows": {"train": len(rows["train"]), "val": len(rows["val"]), "total": len(rows["train"]) + len(rows["val"])},
        "counts": {s: {c: dict(sorted(n.items())) for c, n in sorted(counts[s].items())} for s in ("train", "val")},
        "skipped": dict(skipped),
        "skipped_by_run": {k: dict(v) for k, v in sorted(skipped_by_run.items())},
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("out", "dry_run", "rows", "skipped")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

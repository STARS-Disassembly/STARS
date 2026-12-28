"""Config-based static near-handoff capture (experiment B, automatic motion).

Public CLI (``capture`` subcommands; v1 ``plan`` / ``run --session`` unchanged)::

    python -m frontier_disassembly.capture config-plan --cell CELL --collection COL --component ram --reference G.json --out rows.json
    python -m frontier_disassembly.capture config-run  --cell CELL --collection COL --component ram --reference G.json --run-root R (--sim | --live --confirm-hardware)

Operator organisation: source board -> config (``cell.source_config_id``) ->
component -> sampled static states. There is NO train/calibration/test choice:
records are written ``split: "unassigned"`` and are grouped offline by whole
config (``python -m frontier_disassembly.split_assign``). The CSV
``planned_session`` column is kept only as ``historical_planned_session``.

Frames. The x/y/z of the sampling are ROBOT-BASE EEF translation axes. Requested
offsets (``collection.components.<c>.base_sampling``) are applied in base
coordinates at G and are NOT rotated by the orientation of G; the measured
error is stored per base axis (``geometry.frame == "robot_base"``) and scored
against ``cell.components.<c>.base_region``. Unbound quantities are masked or
refused, never defaulted. The legacy v1 goal-frame component axes
(``axis_map`` / ``region`` / ``plan_binding``) are optional here: they only add
clearly named ``legacy_goal_frame`` fields when they happen to be bound.

Automatic motion is gated on separately named, separately bound frames:
``path_constraints.escape_direction``, ``approach_direction``,
``transfer_clearance_m`` and ``low_zone.height_axis`` / ``height_mm`` /
``lateral_limits``. A row whose endpoint cannot be assessed is
``endpoint_envelope_unassessed`` and is not executed (this is not a safety
verdict); a row that is low and laterally outside the bound free half-widths is
``low_lateral_endpoint_interference_risk`` and is not executed (lifting first
does not make that final descent safe). A row whose target cannot be bound
(unbound scale, unbound rotation policy) is ``target_binding_unbound``. Only
collinear escape/approach/height (descend along -escape) is supported by this
automatic primitive; anything else is refused, not improvised.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from . import __version__ as PACKAGE_VERSION
from .capture import (
    LABEL_POSE_SOURCE,
    Reference,
    build_capture_record,
    canonical_hash,
    completed_pose_ids,
    execute_linear_legs,
    file_hash,
    load_collection_config,
    load_plan_rows,
    load_reference,
    make_runtime,
    new_run_id,
    save_observation_images,
)
from .cell import CellConfig, CellFault, MotionOwnership, OperatorInput, TerminalOperator, UnboundConfigError, build_live_clients, is_unbound, load_cell_config, write_json
from .geometry import (
    BASE_FRAME,
    COMPONENTS,
    BaseRegionSpec,
    BaseSampling,
    ComponentAxisMap,
    GeometryError,
    RegionSpec,
    assess_static_endpoint,
    base_frame_error,
    bind_base_target,
    pose_discrepancy,
    pose_error,
    resolve_direction,
    waypoints_lift_lateral_descend,
)

CONFIG_ROWS_SCHEMA = "config_static_rows.v2"
CONFIG_RUN_SCHEMA = "judge_capture_config_run.v2"
COLLINEAR = 0.999


# ---------------------------------------------------------------------------
# Purpose-specific validation (not the v1 full-component contract)
# ---------------------------------------------------------------------------


def config_problems(cell: CellConfig, component: str, *, motion: bool = True) -> list[str]:
    """Everything B needs, and nothing more.

    * the shared cell contract (ids, ports, cameras, HOME, TCP transform,
      workspace, motion limits) via ``cell.problems([])``;
    * ``source_config_id`` and the declared target instance;
    * for ``motion=True`` the gripper capture preset;
    * the crop only if (partly) bound, and then it must be valid;
    * ``base_region`` only if present, and then it must be well formed.

    Legacy v1 ``axis_map`` / ``region`` are NOT required. Physical path bindings
    are checked by :func:`route_constraints` / :func:`assess_rows`, which report
    them as missing rather than failing validation.
    """
    p = list(cell.problems([], require_transform=True))
    if cell.source_config_id is None:
        p.append("cell.source_config_id unbound (source board placement/configuration)")
    comps = cell.raw.get("components") or {}
    if component not in COMPONENTS:
        p.append(f"unknown component {component!r}")
        return p
    if component not in comps:
        p.append(f"components.{component} missing")
        return p
    r = comps[component]
    prefix = f"components.{component}"
    if is_unbound(r.get("target_instance_id")):
        p.append(f"{prefix}.target_instance_id unbound")
    if motion:
        grip = r.get("gripper") or {}
        g = grip.get("capture_raw")
        if is_unbound(g) or isinstance(g, bool) or not (isinstance(g, (int, float)) and 0 <= g <= 255):
            p.append(f"{prefix}.gripper.capture_raw unbound or outside 0..255")
        s = grip.get("speed", 255)
        if isinstance(s, bool) or not (isinstance(s, (int, float)) and 0 <= s <= 255):
            p.append(f"{prefix}.gripper.speed outside 0..255")
    crop = r.get("crop") or {}
    center, side = crop.get("center_px"), crop.get("side_px")
    if not (is_unbound(center) and is_unbound(side)):
        if is_unbound(center) or not (isinstance(center, list) and len(center) == 2):
            p.append(f"{prefix}.crop.center_px unbound or not [x, y]")
        if is_unbound(side) or not (isinstance(side, (int, float)) and side >= 256):
            p.append(f"{prefix}.crop.side_px unbound or < 256 (no upscaled detail allowed)")
    if r.get("base_region") is not None:
        try:
            BaseRegionSpec.from_dict(r["base_region"])
        except GeometryError as exc:
            p.append(f"{prefix}.base_region: {exc}")
    return p


def check_reference(cell: CellConfig, reference: Reference, component: str) -> None:
    """The reference must belong to THIS source config, instance and TCP transform."""
    p = []
    if cell.source_config_id is None:
        p.append("cell.source_config_id unbound (source board placement/configuration)")
    if reference.board_id != cell.board_id:
        p.append(f"reference board {reference.board_id!r} != cell {cell.board_id!r}")
    if reference.raw.get("source_config_id") != cell.source_config_id:
        p.append(f"reference source_config_id {reference.raw.get('source_config_id')!r} != cell {cell.source_config_id!r}: a new config needs its own G")
    if reference.target_instance_id != cell.component(component).target_instance_id:
        p.append("reference target_instance_id != cell target_instance_id")
    if reference.transform_id != cell.tcp_transform().transform_id:
        p.append("reference transform != cell transform (reuse the accepted TCP metadata)")
    if p:
        raise UnboundConfigError(p)


# ---------------------------------------------------------------------------
# Route and row assessment
# ---------------------------------------------------------------------------


def _clearance_m(pc: dict[str, Any]) -> float | None:
    v = pc.get("transfer_clearance_m")
    if is_unbound(v) or isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) or v <= 0:
        return None
    return float(v)


def route_constraints(pc: dict[str, Any], reference: Reference) -> dict[str, Any]:
    """Escape / approach / height / clearance bindings for the lift-lateral-descend primitive."""
    g = reference.command_pose6
    e, we = resolve_direction(pc.get("escape_direction"), g)
    a, wa = resolve_direction(pc.get("approach_direction"), g)
    h, wh = resolve_direction((pc.get("low_zone") or {}).get("height_axis"), g)
    clearance = _clearance_m(pc)
    missing = []
    if e is None:
        missing.append(f"path_constraints.escape_direction ({we})")
    if a is None:
        missing.append(f"path_constraints.approach_direction ({wa})")
    if h is None:
        missing.append(f"path_constraints.low_zone.height_axis ({wh})")
    if clearance is None:
        missing.append("path_constraints.transfer_clearance_m (unbound)")
    unsupported = []
    if e is not None and a is not None and float(a @ e) > -COLLINEAR:
        unsupported.append("approach_direction is not the reverse of escape_direction; the automatic lift-lateral-descend primitive is not valid for this geometry")
    if e is not None and h is not None and float(h @ e) < COLLINEAR:
        unsupported.append("low_zone.height_axis is not along escape_direction; transfer-height check would be meaningless")
    return {"ready": not missing and not unsupported, "missing": missing, "unsupported": unsupported, "escape_base": None if e is None else e.tolist(), "clearance_m": clearance}


def load_sampling(collection: Any, component: str) -> BaseSampling:
    try:
        return BaseSampling.from_dict(component, collection.component_raw(component).get("base_sampling"))
    except GeometryError as exc:
        raise UnboundConfigError([f"collection.components.{component}.base_sampling: {exc}"]) from exc


def assess_rows(cell: CellConfig, collection: Any, component: str, reference: Reference, plan_csv: str) -> dict[str, Any]:
    profile = cell.component(component)
    sampling = load_sampling(collection, component)
    rows = load_plan_rows(plan_csv, component)
    if not rows:
        raise UnboundConfigError([f"no plan rows for {component!r} in {plan_csv}"])
    pc = profile.path_constraints
    route = route_constraints(pc, reference)
    out = []
    for r in rows:
        t = bind_base_target(r, sampling, reference.command_pose6, cell.workspace())
        if t.ok:
            assessment = assess_static_endpoint(t.target_pose6, reference.command_pose6, pc)
        elif t.only_unbound:
            assessment = {"status": "target_binding_unbound", "violations": list(t.violations)}
        else:
            assessment = {"status": "binding_violation", "violations": list(t.violations)}
        executable = bool(t.ok and assessment["status"] == "within_bound_envelope" and route["ready"])
        out.append({
            "plan_pose_id": t.plan_pose_id,
            "historical_planned_session": r.planned_session,
            "offsets_base_mm": t.offsets_base_mm,
            "offsets_frame": BASE_FRAME,
            "rotation_deg": t.rotation_deg,
            "target_pose6": t.target_pose6,
            "endpoint": assessment,
            "executable": executable,
        })
    counts: dict[str, int] = {}
    for row in out:
        counts[row["endpoint"]["status"]] = counts.get(row["endpoint"]["status"], 0) + 1
    return {
        "schema_version": CONFIG_ROWS_SCHEMA,
        "frame": BASE_FRAME,
        "component": component,
        "board_id": cell.board_id,
        "source_config_id": cell.source_config_id,
        "reference_id": reference.reference_id,
        "reference_hash": reference.hash(),
        "plan_csv": str(plan_csv),
        "plan_csv_sha256": file_hash(Path(plan_csv)),
        "base_sampling": sampling.to_dict(),
        "base_sampling_hash": canonical_hash(sampling.to_dict()),
        "path_constraints": pc,
        "path_constraints_hash": canonical_hash(pc),
        "route": route,
        "clearance_m": route["clearance_m"],
        "counts": {"candidates": len(out), "executable": sum(1 for x in out if x["executable"]), "by_endpoint_status": counts},
        "note": "Counts are candidate-plan statistics only, not observed collisions. Unassessed / unbound means a binding is missing, not that a row is unsafe. Classes come from measured capture, not from these intended offsets.",
        "rows": out,
    }


def candidate_order(rows: Sequence[dict[str, Any]], seed: int) -> list[str]:
    ids = sorted(r["plan_pose_id"] for r in rows if r["executable"])
    random.Random(int(seed)).shuffle(ids)
    return ids


# ---------------------------------------------------------------------------
# Base-frame geometry block and target consistency
# ---------------------------------------------------------------------------


def region_for(profile: Any) -> BaseRegionSpec:
    """The component's base_region; an absent block means everything is unbound (masked)."""
    raw = profile.raw.get("base_region")
    if raw is None:
        return BaseRegionSpec()
    return BaseRegionSpec.from_dict(raw)


def geometry_block_base(obs: Any, reference: Reference | None, region: BaseRegionSpec, profile: Any | None = None) -> tuple[dict[str, Any] | None, str | None]:
    """Base-frame geometry from the fixed-FK label poses (measured joints vs taught joints)."""
    if reference is None:
        return None, "reference_unbound"
    if obs.tcp_pose_fk is None:
        return None, "no_fixed_tcp_transform_for_fk_label"
    try:
        geo = base_frame_error(obs.tcp_pose_fk, reference.tcp_pose6, region)
    except GeometryError as exc:
        return None, f"geometry_error:{exc}"
    geo["label_pose_source"] = LABEL_POSE_SOURCE
    legacy = geo["legacy_goal_frame"]
    legacy["component_axes"] = "unbound"
    if profile is not None:
        try:
            amap = ComponentAxisMap.from_dict(profile.raw.get("axis_map") or {})
            reg = RegionSpec.from_dict(profile.raw.get("region") or {})
            v1 = pose_error(obs.tcp_pose_fk, reference.tcp_pose6, amap, reg).to_dict()
            legacy.update({"component_axes": "bound", "axis_map": v1["axis_map"], "error_component_mm": v1["error_component_mm"], "v1_region": v1["region"], "v1_normalized_error": v1["normalized_error"]})
        except GeometryError:
            pass
    return geo, None


def target_consistency_base(geometry: dict[str, Any] | None, policy: dict[str, Any]) -> tuple[bool | None, str]:
    """Same semantics as v1 (default unassessed), computed from the base-frame readiness."""
    if policy.get("mode", "unassessed") == "declared_instance_within_d_hat" and geometry is not None:
        d = (geometry.get("readiness") or {}).get("d_shape")
        if d is None:
            return None, "unassessed_base_region_unbound"
        max_d = float(policy.get("max_d_hat", 1.0))
        if d <= max_d:
            return True, f"scripted_offset_from_declared_reference_within_d_hat<={max_d}"
        return None, f"scripted_offset_beyond_d_hat>{max_d}_unassessed"
    return None, "unassessed_scripted_offset"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def add_parsers(sub: Any, add_mode_args: Callable[[argparse.ArgumentParser], None]) -> None:
    pl = sub.add_parser("config-plan", help="v2: assess the component's candidate rows for one source config in the robot BASE frame (no motion, no clients)")
    pl.add_argument("--cell", required=True)
    pl.add_argument("--collection", required=True)
    pl.add_argument("--component", required=True, choices=COMPONENTS)
    pl.add_argument("--reference", required=True)
    pl.add_argument("--plan-csv", default=None)
    pl.add_argument("--out", required=True)
    r = sub.add_parser("config-run", help="v2: capture static states for one source config/component (records unassigned; no split choice)")
    r.add_argument("--cell", required=True)
    r.add_argument("--collection", required=True)
    r.add_argument("--component", required=True, choices=COMPONENTS)
    r.add_argument("--reference", required=True)
    r.add_argument("--plan-csv", default=None)
    r.add_argument("--run-root", required=True)
    r.add_argument("--run-id", default=None)
    r.add_argument("--resume", default=None, help="existing config-run dir to resume (same config/component/order)")
    r.add_argument("--max-poses", type=int, default=None, help="commissioning limit for this invocation (not a campaign budget)")
    r.add_argument("--order-seed", type=int, default=None, help="default: derived from source_config_id + component (recorded)")
    add_mode_args(r)


def _load(args: argparse.Namespace) -> tuple[CellConfig, Any, Reference, str]:
    cell = load_cell_config(args.cell)
    problems = config_problems(cell, args.component, motion=(args.cmd == "config-run"))
    if problems:
        raise UnboundConfigError(problems)
    collection = load_collection_config(args.collection)
    reference = load_reference(args.reference, expected_component=args.component)
    check_reference(cell, reference, args.component)
    plan_csv = args.plan_csv or collection.raw.get("plan_csv")
    return cell, collection, reference, str(plan_csv)


def dispatch(args: argparse.Namespace, *, operator: OperatorInput | None = None, clock=time.time, sleep=time.sleep, live_builder=build_live_clients, sim_overrides: dict[str, Any] | None = None) -> int:
    cell, collection, reference, plan_csv = _load(args)
    doc = assess_rows(cell, collection, args.component, reference, plan_csv)
    if args.cmd == "config-plan":
        out = Path(args.out)
        if out.exists():
            raise UnboundConfigError([f"refusing to overwrite {out}"])
        write_json(out, doc)
        print(json.dumps({"out": str(out), "route": doc["route"], **doc["counts"]}, indent=2))
        return 0
    return cmd_config_run(args, cell=cell, collection=collection, reference=reference, rows_doc=doc, operator=operator, clock=clock, sleep=sleep, live_builder=live_builder, sim_overrides=sim_overrides)


def _archive_prior_manifest(run_dir: Path) -> None:
    src = run_dir / "run_manifest.json"
    if src.exists():
        k = 1
        while (run_dir / f"run_manifest.invocation_{k}.json").exists():
            k += 1
        (run_dir / f"run_manifest.invocation_{k}.json").write_text(src.read_text())


def cmd_config_run(args: argparse.Namespace, *, cell: CellConfig, collection: Any, reference: Reference, rows_doc: dict[str, Any], operator: OperatorInput | None, clock, sleep, live_builder, sim_overrides) -> int:
    comp = args.component
    if not rows_doc["route"]["ready"]:
        raise UnboundConfigError(["automatic static motion refused for this component: " + "; ".join(rows_doc["route"]["missing"] + rows_doc["route"]["unsupported"])])
    if rows_doc["counts"]["executable"] == 0:
        raise UnboundConfigError([f"no executable rows: {rows_doc['counts']['by_endpoint_status']}"])
    seed = args.order_seed if args.order_seed is not None else int(hashlib.sha256(f"{cell.source_config_id}:{comp}".encode()).hexdigest()[:8], 16)
    order = candidate_order(rows_doc["rows"], seed)
    by_id = {r["plan_pose_id"]: r for r in rows_doc["rows"]}
    if args.resume:
        run_dir = Path(args.resume)
        prior = json.loads((run_dir / "run_manifest.json").read_text())
        for key, now in (
            ("source_config_id", cell.source_config_id),
            ("component", comp),
            ("reference_hash", reference.hash()),
            ("order_sha256", canonical_hash(order)),
            ("base_sampling_hash", rows_doc["base_sampling_hash"]),
            ("path_constraints_hash", rows_doc["path_constraints_hash"]),
        ):
            if prior.get(key) != now:
                raise UnboundConfigError([f"resume {key} mismatch: run has {prior.get(key)!r}, now {now!r}"])
        run_id = prior["run_id"]
        done = completed_pose_ids(run_dir)
        _archive_prior_manifest(run_dir)
    else:
        run_id = args.run_id or new_run_id(f"cfg_{cell.source_config_id}_{comp}")
        run_dir = Path(args.run_root) / run_id
        if run_dir.exists():
            raise UnboundConfigError([f"run dir exists, refusing overwrite: {run_dir} (use --resume)"])
        run_dir.mkdir(parents=True)
        done = set()
    todo = [pid for pid in order if pid not in done]
    if args.max_poses is not None:
        todo = todo[: max(0, int(args.max_poses))]
    from .cell import Journal

    journal = Journal(run_dir / "journal.jsonl", clock=clock)
    op = operator or TerminalOperator()
    # Components=[]: the shared cell contract only. Purpose-specific B validation
    # (config_problems) already ran in _load; v1 axis_map/region/crop are not required.
    rt = make_runtime(cell, [], sim=args.sim, live=args.live, confirm_hardware=args.confirm_hardware, journal=journal, operator=op, clock=clock, sleep=sleep, sim_overrides=sim_overrides, live_builder=live_builder)
    profile = cell.component(comp)
    region = region_for(profile)
    manifest = {
        "schema_version": CONFIG_RUN_SCHEMA,
        "run_id": run_id,
        "mode": rt.clients.mode,
        "frame": BASE_FRAME,
        "board_id": cell.board_id,
        "source_config_id": cell.source_config_id,
        "component": comp,
        "target_instance_id": profile.target_instance_id,
        "reference_id": reference.reference_id,
        "reference_hash": reference.hash(),
        "split": "unassigned",
        "split_assignment": "offline by whole source config (split_assign); never defaulted to train",
        "order_seed": seed,
        "order_sha256": canonical_hash(order),
        "rows_counts": rows_doc["counts"],
        "route": rows_doc["route"],
        "base_sampling": rows_doc["base_sampling"],
        "base_sampling_hash": rows_doc["base_sampling_hash"],
        "base_region": region.to_dict(),
        "path_constraints_hash": rows_doc["path_constraints_hash"],
        "cell_config_hash": canonical_hash(cell.raw),
        "collection_config_hash": canonical_hash(collection.raw),
        "tcp_transform": rt.transform.to_dict(),
        "requested_this_invocation": len(todo),
        "already_completed": len(done),
        "no_campaign_budget": True,
        "package_version": PACKAGE_VERSION,
    }
    write_json(run_dir / "run_manifest.json", manifest)
    write_json(run_dir / f"rows_{int(time.time())}.json", rows_doc)
    escape = np.asarray(rows_doc["route"]["escape_base"])
    clearance = float(rows_doc["clearance_m"])
    height_mm = float(profile.path_constraints["low_zone"]["height_mm"])
    records_path = run_dir / "records.jsonl"
    ownership = MotionOwnership(journal)
    completed, stop_reason, fault = 0, "plan_exhausted", None
    try:
        if todo and not rt.confirm_motion(f"set gripper {profile.gripper_capture_raw} and capture up to {len(todo)} static states for {comp} on config {cell.source_config_id}"):
            stop_reason, todo = "operator_declined_start", []
        if todo:
            ownership.acquire("script")
            rt.clients.robot.set_gripper_speed(profile.gripper_speed)
            rt.clients.robot.set_gripper(profile.gripper_capture_raw)
            ownership.release("script")
        with op.keys():
            for pid in todo:
                key = op.poll()
                if key in ("s", "q"):
                    stop_reason = "operator_stop" if key == "s" else "hard_abort_operator"
                    if key == "q":
                        from .cell import hard_abort

                        journal.write("hard_abort", **hard_abort(rt.clients.robot).to_dict())
                    break
                row = by_id[pid]
                current = [float(v) for v in np.asarray(rt.clients.robot.get_tcp_pose_raw(), dtype=float).reshape(-1)[:6]]
                g = np.asarray(reference.command_pose6[:3])
                h_cur = float((np.asarray(current[:3]) - g) @ escape) * 1000.0
                h_tgt = float((np.asarray(row["target_pose6"][:3]) - g) @ escape) * 1000.0
                if min(h_cur, h_tgt) + clearance * 1000.0 < height_mm:
                    fault = f"transfer_lateral_leg_inside_low_zone:{pid} (min height {min(h_cur, h_tgt):.1f}mm + clearance {clearance*1000:.1f}mm < {height_mm}mm)"
                    stop_reason = "fault"
                    break
                legs = waypoints_lift_lateral_descend(current, row["target_pose6"], escape, clearance)
                res = execute_linear_legs(rt, ownership, legs, tag=f"static_transfer:{pid}")
                if not res["ok"]:
                    stop_reason = "hard_abort_operator" if res["hard_abort"] else ("operator_stop" if res["operator_stop"] else "fault")
                    fault = res["fault"] if stop_reason == "fault" else None
                    break
                obs = rt.observe()
                if not obs.fresh:
                    fault, stop_reason = f"stale_observation:{obs.freshness['reasons']}", "fault"
                    break
                sample_id = f"{run_id}__{pid}"
                images = save_observation_images(obs, run_dir, sample_id, profile.crop)
                geometry, reason = geometry_block_base(obs, reference, region, profile)
                tc, tc_source = target_consistency_base(geometry, collection.target_consistency_policy())
                disc_t, disc_r = pose_discrepancy(obs.tcp_pose_fk, obs.tcp_pose_recorded)
                settled = bool(res["receipts"][-1]["settle"]["settled"])
                record = build_capture_record(
                    sample_id=sample_id, parent_id=f"{cell.source_config_id}:{reference.reference_id}", capture_session_id=run_id, split="unassigned",
                    component=comp, board_id=cell.board_id, target_instance_id=profile.target_instance_id, reference_id=reference.reference_id,
                    control_source="scripted_static_offset", phase="static_near_handoff", settled=settled, obs=obs, images=images, reference=reference,
                    geometry=geometry, geometry_reason=reason, target_consistency=tc, target_label_source=tc_source,
                    provenance={
                        "run_id": run_id, "acquisition_run_id": run_id, "source_config_id": cell.source_config_id, "plan_pose_id": pid,
                        "planned_session": None, "historical_planned_session": row["historical_planned_session"], "order_seed": seed,
                        "requested_pose": row["target_pose6"], "requested_pose_frame": "controller_tcp_of_recorded_command_reference",
                        "requested_offsets_base_mm": row["offsets_base_mm"], "requested_offsets_frame": BASE_FRAME,
                        "requested_rotation_deg": row["rotation_deg"], "endpoint_assessment": row["endpoint"],
                        "base_sampling_hash": rows_doc["base_sampling_hash"], "path_constraints_hash": rows_doc["path_constraints_hash"],
                        "label_pose_source": LABEL_POSE_SOURCE, "tcp_pose_raw_live": obs.tcp_pose_raw_live,
                        "fk_vs_recorded": {"translation_m": disc_t, "rotation_rad": disc_r}, "tcp_transform_id": rt.transform.transform_id,
                        "reference_hash": reference.hash(), "cell_config_hash": canonical_hash(cell.raw), "freshness": obs.freshness,
                        "motion_receipts": res["receipts"], "label_from": "measured_settled_state_not_command", "mode": rt.clients.mode,
                        "static_sampling_motion_is_not_bc": True, "package_version": PACKAGE_VERSION,
                    },
                )
                with records_path.open("a") as f:
                    f.write(json.dumps(record) + "\n")
                write_json(run_dir / "manifests" / f"{sample_id}.json", record)
                completed += 1
                journal.write("record_written", plan_pose_id=pid, sample_id=sample_id, settled=settled)
    except CellFault as exc:
        fault, stop_reason = str(exc), "fault"
    finally:
        rt.clients.close()
    summary = {"run_id": run_id, "run_dir": str(run_dir), "source_config_id": cell.source_config_id, "component": comp, "completed_this_invocation": completed, "completed_before": len(done), "stop_reason": stop_reason, "fault": fault, "split": "unassigned", "no_automatic_home": True}
    manifest.update({"ended_at": clock(), "summary": summary})
    write_json(run_dir / "run_manifest.json", manifest)
    print(json.dumps(summary, indent=2))
    return 3 if (fault or stop_reason == "hard_abort_operator") else 0

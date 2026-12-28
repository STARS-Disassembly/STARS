"""Manual raw SOURCE expert-approach recording (human joystick near-start -> handoff pose).

Public CLI (a ``capture`` subcommand)::

    python -m frontier_disassembly.capture expert --cell CELL --component ram \
        --operator-id OP --run-root R [--reference G.json] (--sim | --live --confirm-hardware)

Per demonstration:

1. optional setup (menu Enter): joystick to a near-start; setup motion is
   journaled, NOT recorded as data and never BC;
2. menu ``r``: a genuine settled, fresh PRE-MOTION state (native lossless
   images) is measured and the recorder thread starts BEFORE the joystick is
   enabled, so the first frames are real pre-motion hold;
3. the operator drives to the handoff pose and presses R34
   (``finish_recording``); speed stop/release; the recorder keeps running
   through the post-stop settle, then stops;
4. a settled, fresh POST-STOP state (native lossless images);
5. operator acceptance y / n / ? and notes -> immutable ``expert_review.json``.

Recorder contract: a separate thread owning its OWN read-only observation
connections (obs-port client + wrist/base camera clients) - never the motion
client and never the main thread's obs/camera clients. Every accepted (fresh)
frame keeps lossless native wrist+base PNGs, the producer timestamps and the
observed state exactly as read (including any observed gripper value; nothing
is erased or synthesized). Actual cadence, drops and stale skips are measured
and reported, never assumed; gaps are never filled from commands. STOP is a
semantic annotation (operator R34) in ``segment.json`` only; action-channel
encoding is deferred to conversion.

Manual raw recording validates only physical endpoints, identity (board,
source_config_id, target instance) and the accepted TCP transform. Task-level
bindings used by automatic motion (region, axis map, crop, gripper capture
state, workspace, return tolerance, routes, path constraints, reference) are
NOT required and are never inherited from a generic ``CellConfig.validate``.
"""
from __future__ import annotations

import argparse
import json
import math
import queue
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from . import __version__ as PACKAGE_VERSION
from .capture import (
    Runtime,
    canonical_hash,
    file_hash,
    load_reference,
    new_run_id,
    run_joystick_owner,
    save_observation_images,
    save_png_lossless,
)
from .cell import (
    CellConfig,
    CellFault,
    FakeJoystickOwner,
    HardwareConfirmationRequired,
    Journal,
    MotionOwnership,
    Observer,
    OperatorInput,
    TerminalOperator,
    UnboundConfigError,
    build_live_clients,
    build_live_observer,
    build_sim_clients,
    build_sim_observer,
    fresh_observation,
    hard_abort,
    is_unbound,
    load_cell_config,
    wait_settled,
    write_json,
)
from .geometry import COMPONENTS, pose_discrepancy
from .probe_review import SESSION_OUTCOME_KEYS

EXPERT_SCHEMA = "source_expert_approach.v1"
EXIT_OK, EXIT_REFUSED, EXIT_HALT = 0, 2, 3
GRIPPER_NOTE = "gripper_raw_observed = round(gripper_norm_observed * 255); the donor obs server reports actual_pos/255 (cached up to 0.1 s), so the gripper reading can lag the state timestamp by that cache age"


class ExpertHalt(Exception):
    pass


def expert_problems(cell: CellConfig, component: str, *, live: bool) -> list[str]:
    """Physical endpoint + identity + transform requirements of manual raw recording only."""
    r = cell.raw
    p: list[str] = []
    if r.get("schema_version") != "cell.v1":
        p.append("schema_version must be 'cell.v1'")
    for key in ("cell_id", "board_id", "source_config_id", "donor_root"):
        if is_unbound(r.get(key)):
            p.append(f"{key} unbound" + (" (source board placement/configuration identity)" if key == "source_config_id" else ""))
    robot = r.get("robot") or {}
    for key in ("host", "port", "obs_port"):
        if is_unbound(robot.get(key)):
            p.append(f"robot.{key} unbound")
    cams = r.get("cameras") or {}
    for cam in ("wrist", "base"):
        for key in ("host", "port"):
            if is_unbound((cams.get(cam) or {}).get(key)):
                p.append(f"cameras.{cam}.{key} unbound")
    native = cams.get("native") or {}
    if is_unbound(native.get("width")) or is_unbound(native.get("height")):
        p.append("cameras.native.width/height unbound")
    try:
        cell.tcp_transform()
    except Exception as exc:  # noqa: BLE001
        p.append(f"tcp_transform: {exc} (accepted TCP convention is physical-state metadata; required)")
    comps = r.get("components") or {}
    if component not in COMPONENTS:
        p.append(f"unknown component {component!r}")
    elif component not in comps or is_unbound((comps.get(component) or {}).get("target_instance_id")):
        p.append(f"components.{component}.target_instance_id unbound (one declared target instance per config/component)")
    if live:
        try:
            cell.joystick_paths()
        except UnboundConfigError as exc:
            p.extend(exc.problems)
    else:
        home = r.get("home") or {}
        hj = home.get("joints_rad")
        if is_unbound(hj) or not (isinstance(hj, list) and len(hj) == 6):
            p.append("home.joints_rad unbound (the simulated arm needs a start pose; not used in live mode)")
        if is_unbound(home.get("gripper_pos")):
            p.append("home.gripper_pos unbound (the simulated arm needs a start gripper value; not used in live mode)")
    return p


# ---------------------------------------------------------------------------
# Recorder
# ---------------------------------------------------------------------------


def _dt_stats(ts: list[float]) -> dict[str, Any]:
    if len(ts) < 2:
        return {"n": len(ts), "median_s": None, "p95_s": None, "max_s": None, "achieved_hz": None}
    d = np.diff(np.asarray(ts, dtype=np.float64))
    span = float(ts[-1] - ts[0])
    return {"n": len(ts), "median_s": float(np.median(d)), "p95_s": float(np.percentile(d, 95)), "max_s": float(d.max()), "achieved_hz": (len(ts) - 1) / span if span > 0 else None}


class FrameRecorder:
    """Observation-only recorder thread with its own connections and a bounded writer pool.

    The loop thread is the ONLY user of ``observer`` while recording. Writers only
    see already-captured arrays. Cleanup is bounded: ``stop()`` never joins
    forever (a blocked ZMQ read leaves a daemon thread and a recorded flag).
    """

    def __init__(self, observer: Observer, seg_dir: Path, *, transform: Any, fps: float, max_age_s: float, max_wait_s: float, control_source: str, writer_threads: int = 2, queue_max: int = 24, clock: Callable[[], float] = time.time, join_timeout_s: float = 10.0):
        if observer.owner != "recorder":
            raise ValueError("recorder needs its own Observer connections")
        if not (math.isfinite(fps) and fps > 0):
            raise ValueError("fps must be a positive finite number")
        self.observer = observer
        self.seg_dir = seg_dir
        self.transform = transform
        self.fps = float(fps)
        self.max_age_s = float(max_age_s)
        self.max_wait_s = float(max_wait_s)
        self.control_source = control_source
        self.clock = clock
        self.join_timeout_s = float(join_timeout_s)
        self._q: queue.Queue = queue.Queue(maxsize=int(queue_max))
        self._stop = threading.Event()
        self._writers_finish = threading.Event()
        self._rows: dict[int, dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._partial = None
        self.failed = threading.Event()  # set when the recorder can no longer record (read/write failure)
        self.stale: list[dict[str, Any]] = []
        self.drops: list[dict[str, Any]] = []
        self.errors: list[str] = []
        self.loops = 0
        self.overruns = 0
        self.accepted = 0
        self.recorder_thread_ident: int | None = None
        self._loop_t = threading.Thread(target=self._loop, name="expert-recorder", daemon=True)
        self._writers = [threading.Thread(target=self._writer, name=f"expert-writer-{i}", daemon=True) for i in range(int(writer_threads))]
        self.started_at: float | None = None
        self.stopped_at: float | None = None

    def start(self) -> None:
        self.seg_dir.mkdir(parents=True, exist_ok=True)
        # crash evidence: rows are appended as they are written (unordered); frames.jsonl is the ordered final file
        self._partial = (self.seg_dir / "frames.partial.jsonl").open("w")
        self.started_at = self.clock()
        for w in self._writers:
            w.start()
        self._loop_t.start()

    def _loop(self) -> None:
        self.recorder_thread_ident = threading.get_ident()
        period = 1.0 / self.fps
        last_w = last_b = 0.0
        idx = 0
        while not self._stop.is_set():
            t0 = time.monotonic()
            self.loops += 1
            try:
                obs = fresh_observation(self.observer.obs, self.observer.cameras, last_wrist_ts=last_w, last_base_ts=last_b, max_wait_s=self.max_wait_s, max_age_s=self.max_age_s, clock=self.clock, sleep=time.sleep, robot_for_tcp_raw=None, transform=self.transform)
            except Exception as exc:  # noqa: BLE001 - recorded; recording ends, never papered over
                self.errors.append(f"observe:{type(exc).__name__}:{exc}")
                self.failed.set()
                break
            last_w, last_b = max(last_w, obs.wrist_timestamp), max(last_b, obs.base_timestamp)
            if not obs.fresh:
                self.stale.append({"captured_at": obs.captured_at, "wrist_timestamp": obs.wrist_timestamp, "base_timestamp": obs.base_timestamp, "reasons": obs.freshness["reasons"]})
            else:
                try:
                    self._q.put_nowait((idx, obs))
                    idx += 1
                    self.accepted += 1
                except queue.Full:
                    self.drops.append({"captured_at": obs.captured_at, "wrist_timestamp": obs.wrist_timestamp, "base_timestamp": obs.base_timestamp, "reason": "writer_queue_full"})
            remaining = period - (time.monotonic() - t0)
            if remaining > 0:
                self._stop.wait(remaining)
            else:
                self.overruns += 1

    def _writer(self) -> None:
        while True:
            try:
                idx, obs = self._q.get(timeout=0.1)
            except queue.Empty:
                if self._writers_finish.is_set():
                    return
                continue
            try:
                w = save_png_lossless(obs.wrist_rgb, self.seg_dir / "images" / "native" / f"f{idx:05d}__wrist.png", self.seg_dir, "wrist_native")
                b = save_png_lossless(obs.base_rgb, self.seg_dir / "images" / "native" / f"f{idx:05d}__base.png", self.seg_dir, "base_native")
                row = {
                    "frame_index": idx,
                    "captured_at": obs.captured_at,
                    "wrist_timestamp": obs.wrist_timestamp,
                    "base_timestamp": obs.base_timestamp,
                    "state_timestamp": obs.state_timestamp,
                    "state_timestamp_source": obs.state_timestamp_source,
                    "joint_positions": obs.joint_positions,
                    "gripper_norm_observed": obs.gripper_norm,
                    "gripper_raw_observed": obs.gripper_raw,
                    "tcp_pose_recorded": obs.tcp_pose_recorded,
                    "tcp_pose_fk": obs.tcp_pose_fk,
                    "freshness": obs.freshness,
                    "images": {"wrist_native": w.to_dict(), "base_native": b.to_dict()},
                    "control_source": self.control_source,
                }
                line = json.dumps(row) + "\n"
                with self._lock:
                    self._rows[idx] = row
                    if self._partial is not None:
                        self._partial.write(line)
                        self._partial.flush()
            except Exception as exc:  # noqa: BLE001
                self.errors.append(f"write:{idx}:{type(exc).__name__}:{exc}")
                self.failed.set()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        self._loop_t.join(timeout=self.join_timeout_s)
        loop_alive = self._loop_t.is_alive()
        if loop_alive:
            self.errors.append(f"recorder_thread_did_not_stop_within_{self.join_timeout_s}s (blocked read; daemon thread abandoned)")
        # writers drain whatever the loop already queued, then exit
        self._writers_finish.set()
        deadline = time.monotonic() + self.join_timeout_s
        for w in self._writers:
            w.join(timeout=max(0.0, deadline - time.monotonic()))
        writers_alive = sum(1 for w in self._writers if w.is_alive())
        if writers_alive:
            self.errors.append(f"{writers_alive}_writer_threads_did_not_finish_within_{self.join_timeout_s}s")
        self.stopped_at = self.clock()
        with self._lock:
            rows = [self._rows[k] for k in sorted(self._rows)]
            if self._partial is not None:
                try:
                    self._partial.close()
                except Exception:  # noqa: BLE001
                    pass
                self._partial = None
        with (self.seg_dir / "frames.jsonl").open("w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        wts = [r["wrist_timestamp"] for r in rows]
        bts = [r["base_timestamp"] for r in rows]
        sts = [r["state_timestamp"] for r in rows if r["state_timestamp"] is not None]
        cts = [r["captured_at"] for r in rows]
        wrist = _dt_stats(wts)
        missing_images = sum(1 for r in rows if not (r["images"].get("wrist_native") and r["images"].get("base_native")))
        contiguous = [r["frame_index"] for r in rows] == list(range(len(rows)))
        return {
            "requested_fps": self.fps,
            "loop_iterations": self.loops,
            "loop_iterations_over_period": self.overruns,
            "frames_accepted_for_write": self.accepted,
            "frames_written": len(rows),
            "frames_lost_after_acceptance": self.accepted - len(rows),
            "achieved_fps_producer_time": wrist["achieved_hz"],
            "dt_median_s": wrist["median_s"],
            "dt_p95_s": wrist["p95_s"],
            "dt_max_s": wrist["max_s"],
            "dt_wrist_timestamp": wrist,
            "dt_base_timestamp": _dt_stats(bts),
            "dt_state_timestamp": _dt_stats(sts),
            "dt_captured_at": _dt_stats(cts),
            "dropped_writer_queue_full": len(self.drops),
            "drops": list(self.drops),
            "stale_skipped": len(self.stale),
            "stale": list(self.stale[:50]),
            "stale_listing_truncated": len(self.stale) > 50,
            "errors": list(self.errors),
            "recorder_thread_stopped": not loop_alive,
            "writer_threads_alive_after_stop": writers_alive,
            "native_lossless_every_frame": missing_images == 0 and not self.errors and len(rows) == self.accepted,
            "frame_indices_contiguous": contiguous,
            "recorder_thread_ident": self.recorder_thread_ident,
            "observer_mode": self.observer.mode,
            "observer_owner": self.observer.owner,
            "observer_provenance": dict(self.observer.provenance),
            "timestamps_are_producer_timestamps": True,
            "gaps_filled_from_commands": False,
            "gripper_note": GRIPPER_NOTE,
        }


class _GuardedOperator(OperatorInput):
    """Delegates to the real operator; reports ``q`` once the recorder has failed so a
    demonstration that can no longer be recorded stops the arm instead of continuing unrecorded."""

    def __init__(self, inner: OperatorInput, recorder: FrameRecorder):
        self._inner = inner
        self._recorder = recorder
        self.tripped = False

    def poll(self) -> str | None:
        if self._recorder.failed.is_set():
            self.tripped = True
            return "q"
        return self._inner.poll()

    def confirm(self, prompt: str, expected: str) -> bool:
        return self._inner.confirm(prompt, expected)

    def ask(self, prompt: str) -> str | None:
        return self._inner.ask(prompt)

    def keys(self):
        return self._inner.keys()

    def show(self, text: str) -> None:
        self._inner.show(text)


def _close_bounded(observer: Observer, timeout_s: float) -> dict[str, Any]:
    """Close the recorder's own connections on a daemon thread so a hung ZMQ term cannot hang the session."""
    done = threading.Event()
    err: list[str] = []

    def work() -> None:
        try:
            observer.close()
        except Exception as exc:  # noqa: BLE001
            err.append(repr(exc))
        finally:
            done.set()

    t = threading.Thread(target=work, name="expert-observer-close", daemon=True)
    t.start()
    done.wait(timeout_s)
    return {"observer_close_completed": done.is_set(), "observer_close_errors": err}


def _warm_observer(observer: Observer, *, timeout_s: float, clock: Callable[[], float], sleep: Callable[[float], None]) -> dict[str, Any]:
    """Wait (bounded) until both camera clients hold real frames (the donor client starts with a
    ts=0 dummy) and the obs client answers; done on the calling thread before the recorder thread
    exists, so no socket is ever used by two threads at once."""
    t0 = clock()
    ts = {"wrist": 0.0, "base": 0.0}
    while True:
        for name in ("wrist", "base"):
            ts[name] = float(observer.cameras[name].read()[0])
        if all(v > 0 for v in ts.values()) or clock() - t0 >= timeout_s:
            break
        sleep(0.05)
    ok = all(v > 0 for v in ts.values())
    obs_ok = False
    err = None
    if ok:
        try:
            observer.obs.get_observations()
            obs_ok = True
        except Exception as exc:  # noqa: BLE001
            err = repr(exc)
    return {"cameras_have_real_frames": ok, "obs_answers": obs_ok, "error": err, "waited_s": clock() - t0, "first_timestamps": ts}


# ---------------------------------------------------------------------------
# Expert loop
# ---------------------------------------------------------------------------


def _state_doc(obs: Any, settle: dict[str, Any], images: dict[str, Any], reference: Any, tag: str) -> dict[str, Any]:
    doc = {"tag": tag, "captured_at": obs.captured_at, "joint_positions": obs.joint_positions, "gripper_norm_observed": obs.gripper_norm, "gripper_raw_observed": obs.gripper_raw, "tcp_pose_recorded": obs.tcp_pose_recorded, "tcp_pose_fk": obs.tcp_pose_fk, "wrist_timestamp": obs.wrist_timestamp, "base_timestamp": obs.base_timestamp, "state_timestamp": obs.state_timestamp, "state_timestamp_source": obs.state_timestamp_source, "freshness": obs.freshness, "settle": settle, "images": images, "gripper_note": GRIPPER_NOTE}
    if reference is not None and obs.tcp_pose_fk is not None:
        t, r = pose_discrepancy(obs.tcp_pose_fk, reference.tcp_pose6)
        doc["pose_vs_reference"] = {"reference_id": reference.reference_id, "translation_m": t, "rotation_rad": r, "role": "label/evaluation only; region labels deferred to offline binding"}
    return doc


def _first_motion_index(rows: list[dict[str, Any]], pre_q: list[float], dq: float) -> int | None:
    """POSITION in ``rows`` of the first frame whose joints differ from the pre-motion state by more than ``dq``."""
    q0 = np.asarray(pre_q)[:6]
    for pos, r in enumerate(rows):
        if float(np.max(np.abs(np.asarray(r["joint_positions"])[:6] - q0))) > dq:
            return pos
    return None


def _span(rows: list[dict[str, Any]], a: int, b: int) -> dict[str, Any]:
    """Interval over row positions a..b, reported by the rows' own frame_index values and times."""
    ra, rb = rows[a], rows[b]
    return {"frames": [ra["frame_index"], rb["frame_index"]], "captured_at": [ra["captured_at"], rb["captured_at"]], "wrist_timestamp": [ra["wrist_timestamp"], rb["wrist_timestamp"]]}


def build_phases(rows: list[dict[str, Any]], first: int | None, stop_idx: int | None) -> list[dict[str, Any]]:
    """Phase intervals over the recorded frames (indices into ``rows``, which are contiguous from 0).

    pre-motion hold [0, first-1] -> expert_approach [first, stop_idx] -> post_stop_settle [stop_idx+1, last].
    Without measured motion everything is ``recording_no_measured_motion``; a stop boundary that does not
    follow the first measured motion yields an approach that ends at the last frame, flagged.
    """
    phases: list[dict[str, Any]] = [{"phase": "pre_motion_settled", "state_file": "pre_motion_state.json"}]
    if rows:
        last = len(rows) - 1
        if first is None:
            phases.append({"phase": "recording_no_measured_motion", **_span(rows, 0, last)})
        else:
            if first > 0:
                phases.append({"phase": "recording_pre_motion_hold", **_span(rows, 0, first - 1)})
            if stop_idx is not None and stop_idx >= first:
                phases.append({"phase": "expert_approach", **_span(rows, first, stop_idx)})
                if last > stop_idx:
                    phases.append({"phase": "post_stop_settle", **_span(rows, stop_idx + 1, last)})
            else:
                phases.append({"phase": "expert_approach", **_span(rows, first, last), "flag": "stop_boundary_not_after_first_measured_motion"})
    phases.append({"phase": "post_stop_settled", "state_file": "post_stop_state.json"})
    return phases


def run_expert(rt: Runtime, op: OperatorInput, *, run_dir: Path, run_id: str, component: str, reference: Any, operator_id: str, observer_factory: Callable[[], Observer], joystick_owner_factory: Callable[[Callable[[dict[str, Any]], None] | None], Any], fps: float, writer_threads: int, queue_max: int, observer_warmup_s: float = 5.0, join_timeout_s: float = 10.0) -> list[dict[str, Any]]:
    cell = rt.cell
    motion = cell.motion()
    profile_raw = (cell.raw.get("components") or {}).get(component) or {}
    demos: list[dict[str, Any]] = []
    index_path = run_dir / "segments_index.jsonl"
    counter = 0  # segment directories created (recorded, aborted or cancelled)
    setups = 0
    pending_setup: dict[str, Any] | None = None
    while True:
        ans = op.ask(f"\n[{run_id}] {component} on {cell.board_id}/{cell.source_config_id}  demos={len(demos)}\n  Enter = setup: joystick to a near-start (setup is NOT recorded as data; R34 ends it)\n  r     = RECORD from the current settled pose (the joystick is enabled immediately; R34 ends)\n  quit  = end\n> ")
        if ans is None or ans.strip() == "quit":
            rt.journal.write("expert_quit", reason="operator_quit" if ans is not None else "input_closed")
            return demos
        a = ans.strip()
        if a not in ("", "r"):
            op.show(f"unknown choice {a!r}")
            continue
        if a == "":
            rt.journal.write("setup_begin", phase="setup_not_bc_not_densely_recorded")
            setup_cmds: list[dict[str, Any]] = []
            try:
                with op.keys():
                    setup_receipt = run_joystick_owner(rt, MotionOwnership(rt.journal), joystick_owner_factory(setup_cmds.append))
            except CellFault as exc:
                raise ExpertHalt(f"setup joystick ended without a clean finish: {exc}") from exc
            except KeyboardInterrupt as exc:
                stop = hard_abort(rt.clients.robot)
                rt.journal.write("hard_abort", **stop.to_dict(), during="setup_ctrl_c")
                raise ExpertHalt("setup interrupted (ctrl_c); arm stopped, session halted") from exc
            sdir = run_dir / "setup"
            sdir.mkdir(exist_ok=True)
            cmd_name = f"setup{setups:03d}_commands.jsonl"
            with (sdir / cmd_name).open("w") as f:
                for c in setup_cmds:
                    f.write(json.dumps({**c, "kind": "commanded_not_observed"}) + "\n")
            pending_setup = {"performed": True, "index": setups, "receipt": setup_receipt, "commands_file": f"setup/{cmd_name}", "bc_data": False, "densely_recorded": False}
            setups += 1
            rt.journal.write("setup_end", receipt=setup_receipt)
            continue

        seg_id = f"{run_id}__demo{counter:03d}"
        counter += 1
        seg_dir = run_dir / "segments" / seg_id
        setup_ref = pending_setup
        pending_setup = None
        try:
            observer = observer_factory()
        except Exception as exc:  # noqa: BLE001 - nothing moved yet; refuse this demo, keep the session
            rt.journal.write("demo_refused", segment_id=seg_id, reason="recorder_observer_could_not_be_built", error=f"{type(exc).__name__}: {exc}")
            op.show(f"recorder connections could not be built ({type(exc).__name__}: {exc}); demo not started")
            continue
        warm = _warm_observer(observer, timeout_s=observer_warmup_s, clock=rt.clock, sleep=rt.sleep)
        if not (warm["cameras_have_real_frames"] and warm["obs_answers"]):
            closed = _close_bounded(observer, join_timeout_s)
            rt.journal.write("demo_refused", segment_id=seg_id, reason="recorder_observer_not_ready", warmup=warm, **closed)
            op.show(f"recorder connections are not delivering frames ({warm}); demo not started")
            continue
        pre_settle = wait_settled(rt.clients.obs, motion.settle, clock=rt.clock, sleep=rt.sleep)
        pre_obs = rt.observe()
        if not (pre_settle.settled and pre_obs.fresh):
            closed = _close_bounded(observer, join_timeout_s)
            rt.journal.write("demo_refused", segment_id=seg_id, reason="pre_motion_state_not_settled_or_not_fresh", settled=pre_settle.settled, freshness=pre_obs.freshness, **closed)
            op.show("pre-motion state is not settled/fresh; demo not started")
            continue
        seg_dir.mkdir(parents=True)
        # no crop: derived crops are generated later from the native frames, never required for raw recording
        pre_images = save_observation_images(pre_obs, seg_dir, "pre_motion", None)
        write_json(seg_dir / "pre_motion_state.json", _state_doc(pre_obs, pre_settle.to_dict(), pre_images, reference, "pre_motion_settled"))

        commands: list[dict[str, Any]] = []
        recorder = FrameRecorder(observer, seg_dir, transform=rt.transform, fps=fps, max_age_s=motion.stale_max_age_s, max_wait_s=motion.fresh_obs_max_wait_s, control_source=f"human_joystick:{operator_id}", writer_threads=writer_threads, queue_max=queue_max, clock=rt.clock, join_timeout_s=join_timeout_s)
        t_rec_start = rt.clock()
        rt.journal.write("recording_start", segment_id=seg_id, observer_mode=observer.mode, requested_fps=fps, warmup=warm)
        recorder.start()
        guard = _GuardedOperator(op, recorder)
        saved_op = rt.operator
        rt.operator = guard
        fault = None
        receipt = None
        t_stop_issued = None
        post_settle = None
        try:
            with op.keys():
                receipt = run_joystick_owner(rt, MotionOwnership(rt.journal), joystick_owner_factory(commands.append))
            t_stop_issued = rt.clock()
            rt.journal.write("stop_boundary", segment_id=seg_id, authority="operator_R34_finish_recording", t=t_stop_issued, finish_event_at=(receipt or {}).get("finish_event_at"))
            post_settle = wait_settled(rt.clients.obs, motion.settle, clock=rt.clock, sleep=rt.sleep)
        except CellFault as exc:
            fault = str(exc) + (" [recorder failed: arm stopped]" if guard.tripped else "")
        except KeyboardInterrupt:
            fault = "ctrl_c"
            stop = hard_abort(rt.clients.robot)
            rt.journal.write("hard_abort", **stop.to_dict(), during="recording_ctrl_c")
        finally:
            rt.operator = saved_op
            stats = recorder.stop()
            if stats["recorder_thread_stopped"]:
                closed = _close_bounded(observer, join_timeout_s)
            else:
                # a thread is still blocked inside a socket call: closing from here would race it
                closed = {"observer_close_completed": False, "observer_close_errors": ["skipped: recorder thread still blocked in a read"]}
        stats.update(closed)
        stats["recorder_failure_stopped_arm"] = guard.tripped
        rt.journal.write("recording_stop", segment_id=seg_id, **{k: v for k, v in stats.items() if k not in ("drops", "stale")})
        with (seg_dir / "joystick_commands.jsonl").open("w") as f:
            for c in commands:
                f.write(json.dumps({**c, "kind": "commanded_not_observed"}) + "\n")
        rows = [json.loads(line) for line in (seg_dir / "frames.jsonl").read_text().splitlines() if line.strip()]
        if fault is not None:
            write_json(seg_dir / "segment.json", {"schema_version": EXPERT_SCHEMA, "segment_id": seg_id, "status": "aborted", "fault": fault, "recorder": stats, "setup_motion_before_pre_state": setup_ref, "bc_candidate": False, "split": "unassigned"})
            raise ExpertHalt(f"demonstration {seg_id} aborted ({fault}); arm stopped, session halted, no reset or continuation")
        assert post_settle is not None
        post_obs = rt.observe()
        post_images = save_observation_images(post_obs, seg_dir, "post_stop", None)
        write_json(seg_dir / "post_stop_state.json", _state_doc(post_obs, post_settle.to_dict(), post_images, reference, "post_stop_settled"))
        finish_at = (receipt or {}).get("finish_event_at") or t_stop_issued
        first = _first_motion_index(rows, pre_obs.joint_positions, motion.settle.dq_threshold_rad)
        stop_pos = max([pos for pos, r in enumerate(rows) if r["captured_at"] <= finish_at], default=None)
        stop_idx = None if stop_pos is None else rows[stop_pos]["frame_index"]
        phases = build_phases(rows, first, stop_pos)
        first_dq = None if not rows else float(np.max(np.abs(np.asarray(rows[0]["joint_positions"])[:6] - np.asarray(pre_obs.joint_positions)[:6])))
        op.show(f"recorded {stats['frames_written']} frames (requested {fps} Hz, achieved {stats['achieved_fps_producer_time']}, drops {stats['dropped_writer_queue_full']}, stale {stats['stale_skipped']}, errors {len(stats['errors'])})")
        while True:
            acc = op.ask("Accept as an expert approach demonstration? y / n / ? (uncertain): ")
            if acc is None:
                raise ExpertHalt("input closed before acceptance")
            if acc.strip() in SESSION_OUTCOME_KEYS:
                break
            op.show("answer y, n or ?")
        notes = op.ask("Notes (Enter to skip): ")
        notes = "" if notes is None else notes.strip()
        accepted = SESSION_OUTCOME_KEYS[acc.strip()]
        quality_flags = {
            "pre_motion_settled": bool(pre_settle.settled),
            "pre_motion_fresh": bool(pre_obs.fresh),
            "post_stop_settled": bool(post_settle.settled),
            "post_stop_fresh": bool(post_obs.fresh),
            "native_lossless_every_frame": bool(stats["native_lossless_every_frame"]),
            "frame_indices_contiguous": bool(stats["frame_indices_contiguous"]),
            "at_least_two_frames": stats["frames_written"] >= 2,
            "measured_motion_detected": first is not None,
            "stop_boundary_after_first_motion": bool(first is not None and stop_pos is not None and stop_pos >= first),
            "recorder_thread_stopped": bool(stats["recorder_thread_stopped"]),
            "no_recorder_errors": not stats["errors"],
        }
        quality_ok = all(quality_flags.values())
        segment = {
            "schema_version": EXPERT_SCHEMA,
            "segment_id": seg_id,
            "status": "recorded",
            "run_id": run_id,
            "board_id": cell.board_id,
            "source_config_id": cell.source_config_id,
            "component": component,
            "target_instance_id": profile_raw.get("target_instance_id"),
            "reference_id": None if reference is None else reference.reference_id,
            "reference_hash": None if reference is None else reference.hash(),
            "reference_role": "label_evaluation_only_never_policy_input",
            "tcp_transform": rt.transform.to_dict() if rt.transform is not None else None,
            "translation_frame": "robot_base_eef_xyz (commanded joystick velocities are robot-base Cartesian speedL; observed poses are tcp via the accepted transform)",
            "operator_id": operator_id,
            "teacher": {"kind": "human_operator_joystick", "operator_id": operator_id, "scripted_teacher": False, "learned_teacher": False},
            "control_source": f"human_joystick:{operator_id}",
            "mode": rt.clients.mode,
            "recording_started_at": t_rec_start,
            "setup_motion_before_pre_state": setup_ref,
            "pre_motion_to_first_frame_dq_rad": first_dq,
            "motion_detection_threshold_rad": motion.settle.dq_threshold_rad,
            "phases": phases,
            "stop_boundary": {"authority": "operator_R34_finish_recording", "finish_event_at": (receipt or {}).get("finish_event_at"), "speed_stop_returned_at": t_stop_issued, "frame_index_at_or_before": stop_idx, "encoding": "semantic annotation only; no sentinel written into observations; action-channel STOP encoding deferred to conversion"},
            "observed_gripper_values_preserved_as_read": True,
            "recorder": stats,
            "joystick_receipt": receipt,
            "commands_file": "joystick_commands.jsonl",
            "frames_file": "frames.jsonl",
            "frames_file_sha256": file_hash(seg_dir / "frames.jsonl"),
            "pre_motion_state": "pre_motion_state.json",
            "post_stop_state": "post_stop_state.json",
            "quality_flags": quality_flags,
            "quality_ok": quality_ok,
            "operator_acceptance": accepted,
            "bc_candidate": bool(accepted == "success" and quality_ok),
            "bc_blockers": [k for k, v in quality_flags.items() if not v] + ([] if accepted == "success" else [f"operator_acceptance_{accepted}"]),
            "trained_on": False,
            "training_status": "candidate only; no model trained on this segment; offline grouped assignment and conversion still required",
            "bc_targets_rule": "future BC uses observed successors with real time gaps; commands are never targets",
            "split": "unassigned",
            "package_version": PACKAGE_VERSION,
        }
        write_json(seg_dir / "segment.json", segment)
        with (seg_dir / "expert_review.json").open("x") as f:
            f.write(json.dumps({"schema": "expert_operator_review.v1", "segment_id": seg_id, "operator_id": operator_id, "acceptance": accepted, "notes": notes, "segment_canonical_sha256": canonical_hash(segment), "recorded_at_unix": time.time()}, indent=2) + "\n")
        with index_path.open("a") as f:
            f.write(json.dumps({"segment_id": seg_id, "acceptance": accepted, "bc_candidate": segment["bc_candidate"], "quality_ok": quality_ok, "frames": stats["frames_written"], "source_config_id": cell.source_config_id, "component": component}) + "\n")
        demos.append({"segment_id": seg_id, "acceptance": accepted, "bc_candidate": segment["bc_candidate"], "quality_ok": quality_ok, "frames": stats["frames_written"], "achieved_fps": stats["achieved_fps_producer_time"], "drops": stats["dropped_writer_queue_full"], "stale": stats["stale_skipped"]})


def add_parser(sub: Any, add_mode_args: Callable[[argparse.ArgumentParser], None]) -> None:
    e = sub.add_parser("expert", help="v2 manual raw SOURCE expert-approach recording (human joystick near-start -> handoff, native frames)")
    e.add_argument("--cell", required=True)
    e.add_argument("--component", required=True, choices=COMPONENTS)
    e.add_argument("--operator-id", required=True)
    e.add_argument("--run-root", required=True)
    e.add_argument("--run-id", default=None)
    e.add_argument("--reference", default=None, help="optional G for labels/evaluation only (must match board/config/component/instance/transform)")
    e.add_argument("--fps", type=float, default=10.0, help="requested recorder rate; the achieved cadence is measured and reported")
    e.add_argument("--writer-threads", type=int, default=2)
    e.add_argument("--queue-max", type=int, default=24)
    add_mode_args(e)


def cmd_expert(args: argparse.Namespace, *, operator: OperatorInput | None = None, clock=time.time, sleep=time.sleep, live_builder=build_live_clients, sim_overrides: dict[str, Any] | None = None, joystick_owner_factory: Callable[..., Any] | None = None, observer_builder: Callable[..., Observer] | None = None) -> int:
    cell = load_cell_config(args.cell)
    if args.live and not args.confirm_hardware:
        raise HardwareConfirmationRequired("live expert recording requires --confirm-hardware")
    problems = expert_problems(cell, args.component, live=bool(args.live))
    if not (math.isfinite(args.fps) and args.fps > 0):
        problems.append("--fps must be a positive finite number")
    if args.writer_threads < 1 or args.queue_max < 1:
        problems.append("--writer-threads and --queue-max must be >= 1")
    if problems:
        raise UnboundConfigError(problems)
    reference = None
    if args.reference:
        reference = load_reference(args.reference, expected_component=args.component)
        rp = []
        if reference.board_id != cell.board_id:
            rp.append("reference board_id != cell board_id")
        if reference.raw.get("source_config_id") != cell.source_config_id:
            rp.append(f"reference source_config_id {reference.raw.get('source_config_id')!r} != cell {cell.source_config_id!r}")
        if reference.target_instance_id != str(cell.raw["components"][args.component]["target_instance_id"]):
            rp.append("reference target_instance_id != cell target_instance_id")
        if reference.transform_id != cell.tcp_transform().transform_id:
            rp.append("reference transform != cell transform")
        if rp:
            raise UnboundConfigError(rp)
    op = operator or TerminalOperator()
    if args.live and isinstance(op, TerminalOperator) and not op.is_tty():
        raise UnboundConfigError(["live expert recording requires an interactive TTY on stdin (single-key q)"])
    safe_cfg = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(cell.source_config_id))
    run_id = args.run_id or new_run_id(f"expert_{args.component}_{safe_cfg}")
    run_dir = Path(args.run_root) / run_id
    if run_dir.exists():
        raise UnboundConfigError([f"run dir exists, refusing overwrite: {run_dir}"])
    run_dir.mkdir(parents=True)
    journal = Journal(run_dir / "journal.jsonl", clock=clock)
    pfn = lambda: expert_problems(cell, args.component, live=bool(args.live))  # noqa: E731
    if args.live:
        clients = live_builder(cell, [], confirm_hardware=True, problems_fn=pfn)
    else:
        clients = build_sim_clients(cell, clock=clock, **(sim_overrides or {}))
    rt = Runtime(cell=cell, clients=clients, operator=op, journal=journal, clock=clock, sleep=sleep, live=bool(args.live), transform=cell.tcp_transform())
    journal.write("runtime_ready", mode=clients.mode, components=[args.component], package_version=PACKAGE_VERSION, transform_id=rt.transform.transform_id, validation="expert_problems(physical endpoints, identity, transform)")
    if observer_builder is None:
        observer_builder = (lambda: build_live_observer(cell, confirm_hardware=True, problems_fn=pfn)) if args.live else (lambda: build_sim_observer(cell, clients, clock=clock))
    if joystick_owner_factory is None:
        if args.live:
            from .cell import LiveJoystickOwner

            jp = cell.joystick_paths()
            joystick_owner_factory = lambda log: LiveJoystickOwner(clients.robot, jp["donor_root"], default_button_map=jp["default_button_map"], correction_button_map=jp["correction_button_map"], clock=clock, sleep=sleep, command_log=log)  # noqa: E731
        else:
            joystick_owner_factory = lambda log: FakeJoystickOwner(clients.robot, moves=[([0.0, 0.0, -0.01, 0.0, 0.0, 0.0], 1.0)], command_log=log, tick_sleep=time.sleep, clock=clock)  # noqa: E731
    manifest = {
        "schema_version": "source_expert_run.v1",
        "run_id": run_id,
        "board_id": cell.board_id,
        "source_config_id": cell.source_config_id,
        "component": args.component,
        "target_instance_id": cell.raw["components"][args.component]["target_instance_id"],
        "operator_id": args.operator_id,
        "reference_id": None if reference is None else reference.reference_id,
        "cell_config_hash": canonical_hash(cell.raw),
        "tcp_transform": rt.transform.to_dict(),
        "clients_mode": clients.mode,
        "recorder_profile": {"requested_fps": args.fps, "writer_threads": args.writer_threads, "queue_max": args.queue_max, "image_format": "lossless PNG (compress_level=1) native wrist+base every accepted frame", "cadence_claim": "none; achieved cadence, drops and stale skips are measured per segment", "gripper_note": GRIPPER_NOTE},
        "not_required_for_manual_raw_recording": ["components.*.region", "components.*.axis_map", "components.*.crop", "components.*.gripper.capture_raw", "workspace_bounds", "anchor_return_tolerance", "anchor_reset_route", "path_constraints", "reference"],
        "split": "unassigned",
        "package_version": PACKAGE_VERSION,
    }
    write_json(run_dir / "expert_manifest.json", manifest)
    exit_code = EXIT_OK
    demos: list[dict[str, Any]] = []
    try:
        demos = run_expert(rt, op, run_dir=run_dir, run_id=run_id, component=args.component, reference=reference, operator_id=args.operator_id, observer_factory=observer_builder, joystick_owner_factory=joystick_owner_factory, fps=args.fps, writer_threads=args.writer_threads, queue_max=args.queue_max)
    except ExpertHalt as exc:
        exit_code = EXIT_HALT
        journal.write("expert_halt", reason=str(exc))
        op.show(f"HALTED: {exc}")
    except CellFault as exc:
        exit_code = EXIT_HALT
        journal.write("expert_halt", reason=f"fault:{exc}")
        op.show(f"HALTED: {exc}")
    except KeyboardInterrupt:
        exit_code = EXIT_HALT
        journal.write("expert_halt", reason="ctrl_c", hard_abort=hard_abort(clients.robot).to_dict())
    finally:
        clients.close()
    manifest.update({"exit_code": exit_code, "demos": demos})
    write_json(run_dir / "expert_manifest.json", manifest)
    print(json.dumps({"run_dir": str(run_dir), "exit_code": exit_code, "demos": demos}, indent=2))
    return exit_code

"""Experiment A: thin session adapter over the proven camera-ready evaluator.

Public CLI::

    python -m frontier_disassembly.experiment_a --output-root R --sim
    python -m frontier_disassembly.experiment_a --output-root R --live --confirm-hardware --server-port P

This is NOT a new controller. The controller, policy client, ``s`` stop, native
STOP, gripper cap, result questionnaire/logging and reset primitives are the
SEA-VLA donor's own (``scripts/run_stage_b_rollout_eval.py``, ``src/stage_b_rollout_eval``,
``src/stage_b_pre`` and the collection script's move-home helpers), imported from
the donor root and driven through ``RolloutEvalRunner._run_one_trial``. The donor
tree is only read. This module adds only:

* in-program component selection before any runtime connection;
* after each saved result a menu: Enter = repeat the component from the CURRENT
  session start, ``2`` = reposition the start with the joystick, ``3`` = change
  component keeping the start, ``q`` = quit;
* a session-local start (HOME at first) persisted under the run directory; global
  HOME / button-map / cell files are never written;
* donor authentication from the camera-ready run metadata (no filename guessing);
* fd-level single-byte keys (no ``sys.stdin`` prefetch), measured settling, a
  measured return check using the donor's own already-home tolerances, and halt
  (never reset) on fault / ``q`` / Ctrl+C / unsettled / reset failure.

Resets (nothing invented here): HOME uses the donor's ``_move_home_with_event`` (skip if already
within HOME_JOINT_TOL_RAD/HOME_GRIPPER_TOL, else lift TCP +Z 0.10 m with a slow ``move_linear``,
``move_joints`` to HOME, ``set_gripper``). A joystick start uses the donor's own
``LiveCollector._return_to_corrector_failure_start`` (skip if within 0.05 rad, else the same +Z 0.10 m lift
then ``move_joints`` to the measured start joints, ``set_gripper``): the route is a joint-space move from
the lifted pose, NOT a certified collision-free path. The donor skip ignores the gripper, so the
adapter restores it. Arrival is checked against the donor's own tolerances; failure halts.
Exit codes: 0 normal, 2 refused before motion, 3 halted (arm stopped, no reset).

Package-root rule: the donor's top-level packages are literally named ``src`` and
``scripts`` (SEA-VLA). They are imported from the donor root only; a ``src`` or
``scripts`` already resolved from any other root (for example
collection-runtime) is refused. One process, one root. The joystick used
for repositioning is therefore the donor's own ``JoystickAgent`` with the donor's
correction button map (the same pair its collection script uses).
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import importlib
import json
import os
import select
import socket
import sys
import time
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

SCHEMA = "experiment_a_session.v1"
TRIAL_SCHEMA = "experiment_a_trial.v1"
START_SCHEMA = "experiment_a_start.v1"
EXIT_OK, EXIT_REFUSED, EXIT_HALT = 0, 2, 3

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DONOR_ROOT = Path(os.environ.get("SEA_VLA_ROOT", REPO_ROOT.parent / "SEA-VLA"))  # the robot runtime; also --donor-root
DEFAULT_AUDIT = REPO_ROOT / "configs" / "experiment_a_profile_audit.json"  # not shipped
DEFAULT_PROFILE_RECEIPT = REPO_ROOT / "configs" / "experiment_a_profile_receipt.json"  # not shipped
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "data" / "experiment_a"
PROBE_CONFIG = REPO_ROOT / "configs" / "terminal_heavy.json"
EXPECTED_HOME_SHA = "b24cb53efdb6232dcd715c95c8470b011dc17f36892191353e9e10a52dfea50c"  # SEA-VLA configs/home_position.json
FORBIDDEN_POLICY_PORTS = (8010,)  # an unrelated vanilla-SFT server lives there
# Camera-ready runner profile (eval_session_meta.json "runner" of both audited runs). Pinned; NEVER taken from donor class defaults,
# which differ (gripper cap off/180, binary feedback off, mandatory break 30). The historical trees are only read by --authenticate-profile.
PINNED_PROFILE = {
    "fps": 10, "max_steps": 600, "open_loop_horizon": 10, "image_size": 256, "inference_obs_mode": "and", "inference_obs_max_wait_ms": 50.0,
    "gripper_cap_enabled": True, "gripper_cap_value_norm": 0.6274509803921569, "gripper_cap_components": ["cpu_fan", "ram", "connector", "graphic_card"],
    "mandatory_break_every": 0, "disable_safety": False, "binary_feedback": True,
}
PINNED_MODEL = {"model_type": "openpi", "unnorm_key": "ur5e_vla_planner_10hz", "openpi_base": "droid"}
DEVIATIONS = ["servo_stop_before_every_reset (donor omits it after a timeout stop)", "dispatch_suppressed_after_operator_stop (donor would send one more action)",
              "fd_level_single_byte_keys (donor reads buffered sys.stdin)", "every_start_returned_via__move_home_with_event_retargeted_to_start_joints_and_gripper",
              "A-scoped: SEA-VLA donor JoystickAgent in-process (the collection-runtime's canonical joystick stays for `capture expert`)"]
PROTECTED_ROOTS: tuple[Path, ...] = ()  # further folders no run may be written into; the donor root always is one
HARD_STOP_PHASES = ("trial", "reposition", "reset")  # arm may be moving; "stopped"/"idle" are stationary
START_CLASSES = ("ordinary_home", "joystick_near", "retained_anchor_cross_component")
# Engineering settle defaults carried from configs/cell.example.json (not new physical claims).
SETTLE_DEFAULTS = {"dq_threshold_rad": 0.002, "window_samples": 3, "min_duration_s": 0.1, "timeout_s": 3.0, "poll_s": 0.05}

DONOR_MODULES = {
    "script": "scripts.run_stage_b_rollout_eval",
    "runner": "src.stage_b_rollout_eval.eval_runner",
    "plan": "src.stage_b_rollout_eval.eval_plan",
    "writer": "src.stage_b_rollout_eval.eval_writer",
    "feedback": "src.stage_b_rollout_eval.eval_feedback",
    "inference": "src.stage_b_pre.inference_runner",
    "config": "src.stage_b_pre.config",
    "schemas": "src.stage_b_pre.schemas",
    "teleop": "src.stage_b_pre.teleop_capture",
    "collection": "scripts.run_stage_b_pre_collection",
    "run_inference": "scripts.run_inference",
    "vla": "src.agents.vla_agent",
    "joystick": "src.agents.joystick_agent",
    "safety": "src.agents.safety",
    "resolver": "src.agents.joystick_resolver",
    "robot_node": "src.comms.robot_node",
    "camera_node": "src.comms.camera_node",
}
HASHED_DONOR_FILES = (
    "scripts/run_stage_b_rollout_eval.py", "scripts/run_stage_b_pre_collection.py", "scripts/run_inference.py",
    "src/stage_b_rollout_eval/eval_runner.py", "src/stage_b_rollout_eval/eval_plan.py", "src/stage_b_rollout_eval/eval_writer.py",
    "src/stage_b_rollout_eval/eval_feedback.py", "src/stage_b_pre/inference_runner.py", "src/stage_b_pre/config.py",
    "src/stage_b_pre/teleop_capture.py", "src/agents/vla_agent.py", "src/agents/joystick_agent.py",
    "configs/home_position.json", "configs/button_mapping.json", "configs/button_mapping_stage_b_correction.json", "configs/joystick_mapping.json",
)


def _close_policy(adapter: Any) -> None:
    pol = getattr(adapter, "policy", None)
    for target, name in ((pol, "close"), (getattr(pol, "_ws", None), "close")):  # openpi's WebsocketClientPolicy has no public close
        fn = getattr(target, name, None)
        if callable(fn):
            with contextlib.suppress(Exception):
                fn()
            return


def enter_or_cancel(term: Any, prompt: str) -> bool:
    """No typed words: exactly-empty Enter confirms, "0" cancels (EOF cancels); anything else is denied and re-asked."""
    while True:
        a = term.ask(prompt)
        if a is None or a == "0":
            return False
        if a == "":
            return True
        term.show("invalid choice: press Enter to confirm or 0 to cancel")


def _stop_words(delivered: bool | None) -> str:
    if delivered is None:
        return "arm was stationary, no stop stack used"
    return "stop delivered" if delivered else "NO stop delivered - use the physical e-stop"


class Refused(RuntimeError):
    """Refused before any robot motion (exit 2)."""


class Halt(RuntimeError):
    """Stopped; no reset; operator inspection required (exit 3)."""


class HardAbort(Halt):
    """Operator ``q`` / Ctrl+C: the donor's full stop stack was used."""


# ---------------------------------------------------------------------------
# small durable-file helpers
# ---------------------------------------------------------------------------


def _json_default(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    if dataclasses.is_dataclass(o) and not isinstance(o, type):
        return dataclasses.asdict(o)
    return str(o)


def write_json(path: Path, obj: Any, *, exclusive: bool = False) -> None:
    data = json.dumps(obj, indent=2, default=_json_default) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if exclusive:
        with path.open("x") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        return
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def sha256_file(path: str | os.PathLike[str]) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class Journal:
    def __init__(self, path: Path, clock: Callable[[], float] = time.time):
        self.path = path
        self.clock = clock
        path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, event: str, **payload: Any) -> None:
        row = {"t": self.clock(), "event": event, **payload}
        with self.path.open("a") as f:
            f.write(json.dumps(row, default=_json_default) + "\n")
            f.flush()
            os.fsync(f.fileno())


# ---------------------------------------------------------------------------
# keyboard: one reader, fd-level single bytes
# ---------------------------------------------------------------------------


class TerminalIO:
    """Single keyboard reader on a file descriptor (default stdin).

    ``keys()`` puts a TTY in cbreak mode; ``poll_stop`` reads raw bytes with
    ``os.read`` so no Python buffer can prefetch later input. Every line prompt
    restores the saved mode, flushes pending input and reads byte-wise to the
    newline, so keys typed during motion can never answer a questionnaire or
    menu. Ctrl+C keeps raising KeyboardInterrupt (ISIG stays on). Without a TTY
    no keys are polled (a pipe must not be consumed as stop keys).
    """

    def __init__(self, fd: int | None = None, out: Any | None = None):
        if fd is None:
            try:
                fd = sys.stdin.fileno()
            except (ValueError, OSError):  # no usable stdin (e.g. captured): behaves as a non-TTY
                fd = -1
        self.fd = int(fd)
        self.out = out if out is not None else sys.stdout
        self._in_keys = False
        self.eof = False

    def is_tty(self) -> bool:
        try:
            return os.isatty(self.fd)
        except OSError:
            return False

    def _flush_input(self) -> None:
        if self.is_tty():
            import termios

            termios.tcflush(self.fd, termios.TCIFLUSH)

    @contextlib.contextmanager
    def keys(self):
        if not self.is_tty():
            yield
            return
        import termios
        import tty

        saved = termios.tcgetattr(self.fd)
        termios.tcflush(self.fd, termios.TCIFLUSH)
        tty.setcbreak(self.fd)
        self._in_keys = True
        try:
            yield
        finally:
            self._in_keys = False
            termios.tcsetattr(self.fd, termios.TCSADRAIN, saved)
            termios.tcflush(self.fd, termios.TCIFLUSH)

    def poll_stop(self) -> str | None:
        """Drain pending bytes; ``q`` -> unsafe_abort, ``s`` -> manual_stop, else ignored."""
        if not self._in_keys:
            return None
        found: str | None = None
        while select.select([self.fd], [], [], 0)[0]:
            b = os.read(self.fd, 1)
            if not b:
                self.eof = True
                return "manual_stop"  # operator input gone: fail-safe stop
            ch = b.decode("utf-8", errors="ignore")
            if ch == "q":
                return "unsafe_abort"
            if ch == "s":
                found = "manual_stop"
        return found

    def ask(self, prompt: str) -> str | None:
        self._flush_input()
        self.out.write(prompt)
        self.out.flush()
        buf = bytearray()
        while True:
            b = os.read(self.fd, 1)
            if not b:
                self.eof = True
                return None if not buf else buf.decode("utf-8", errors="replace")
            if b in (b"\n", b"\r"):
                return buf.decode("utf-8", errors="replace")
            buf += b

    def show(self, text: str) -> None:
        self.out.write(text + "\n")
        self.out.flush()


class StopLatch:
    """Latches the first stop key; shared by the runner's stop reader and the dispatch guard."""

    def __init__(self, term: Any):
        self.term = term
        self.value: str | None = None

    def reset(self) -> None:
        self.value = None

    def poll(self) -> str | None:
        if self.value is None:
            self.value = self.term.poll_stop()
        return self.value


# ---------------------------------------------------------------------------
# donor loading (one package root) and authentication
# ---------------------------------------------------------------------------


def joint_execution_label(donor: types.SimpleNamespace, mode: str) -> dict[str, Any]:
    """New-run label for the donor's joint execution, bound to the donor's actual limiter instance.
    A donor that predates modes can only run paper (the camera-ready behaviour)."""
    session_fn = getattr(donor.safety, "session_joint_execution", None)
    if not callable(session_fn):
        if mode != "paper":
            raise Refused(f"the donor at {donor.root} predates joint-execution modes; --joint-execution-mode {mode} is unavailable")
        return {"mode": "paper", "donor_unlabelled_pre_mode": True}
    try:
        return dict(session_fn(mode, donor.safety.SafetyMonitor()))
    except ValueError as exc:
        raise Refused(f"joint execution {mode!r} cannot be labelled for the donor limiter: {exc}") from exc


def _config_mode_kwargs(donor: types.SimpleNamespace, mode: str) -> dict[str, Any]:
    fields = getattr(donor.runner.RolloutEvalConfig, "__dataclass_fields__", {})
    if "joint_execution_mode" in fields:
        return {"joint_execution_mode": mode}
    if mode != "paper":
        raise Refused("the donor RolloutEvalConfig predates joint-execution modes; coordinated is unavailable")
    return {}


def check_resume_joint_execution(provenance_path: Path, label: dict[str, Any]) -> None:
    """--resume: an existing run keeps its joint-execution mode. A run without a label (or without
    provenance) is legacy == paper. Cross-mode or changed-profile resumes are refused before any write."""
    previous = json.loads(provenance_path.read_text()) if provenance_path.is_file() else {}
    prev = previous.get("joint_execution")
    prev_mode = "paper" if prev is None else prev.get("mode")
    if prev_mode != label.get("mode"):
        raise Refused(f"run was recorded with joint execution {prev_mode!r}; refusing to resume it in {label.get('mode')!r} (use a new --run-id)")
    if prev is not None and prev != label:
        raise Refused("run's recorded joint-execution profile differs from the donor's current profile; use a new --run-id")


def guard_package_roots(donor_root: Path) -> None:
    root = donor_root.resolve()
    for pkg in ("src", "scripts"):
        mod = sys.modules.get(pkg)
        if mod is None:
            continue
        paths = [str(Path(p).resolve()) for p in list(getattr(mod, "__path__", []))]
        if paths != [str(root / pkg)]:
            raise Refused(f"python package {pkg!r} is already resolved from {paths}; refusing to mix it with the donor root {root / pkg} (one src root per process)")


def load_donor(donor_root: str | os.PathLike[str]) -> types.SimpleNamespace:
    root = Path(donor_root).resolve()
    if not (root / "scripts" / "run_stage_b_rollout_eval.py").is_file():
        raise Refused(f"donor entry not found: {root / 'scripts' / 'run_stage_b_rollout_eval.py'}")
    guard_package_roots(root)
    sys.dont_write_bytecode = True  # never write __pycache__ into the donor tree
    if not sys.path or sys.path[0] != str(root):
        sys.path.insert(0, str(root))
    importlib.invalidate_caches()
    ns = types.SimpleNamespace(root=root)
    for key, name in DONOR_MODULES.items():
        try:
            mod = importlib.import_module(name)
        except ImportError as exc:
            raise Refused(f"donor module {name} not importable in this interpreter ({exc}); use the tele interpreter") from exc
        origin = Path(getattr(mod, "__file__", "")).resolve()
        if root not in origin.parents:
            raise Refused(f"donor module {name} resolved to {origin}, outside the donor root {root}")
        setattr(ns, key, mod)
    rels = set(HASHED_DONOR_FILES) | {str(Path(getattr(getattr(ns, k), "__file__")).resolve().relative_to(root)) for k in DONOR_MODULES}
    ns.files = {rel: sha256_file(root / rel) for rel in sorted(rels) if (root / rel).is_file()}
    return ns


@dataclass(frozen=True)
class ModelIdentity:
    model_id: str
    checkpoint_path: str
    native_asset: str
    norm_sha256: str
    openpi_config: str
    extra_aliases: tuple = ()  # further norm aliases inside the checkpoint that must hash identically

    @property
    def norm_path(self) -> Path:
        return Path(self.checkpoint_path) / "assets" / self.native_asset / "norm_stats.json"

    def alias_paths(self) -> list[Path]:
        return [self.norm_path] + [Path(self.checkpoint_path) / "assets" / a / "norm_stats.json" for a in self.extra_aliases]

    def expected_server_metadata(self) -> dict[str, Any]:
        return {"model_id": self.model_id, "checkpoint_path": self.checkpoint_path, "norm_sha256": self.norm_sha256, "config": self.openpi_config, "action_horizon": 10, "decoded_action_dim": 7, "action_semantics": "absolute_joint_and_normalized_gripper"}


def default_identity() -> ModelIdentity:
    from . import terminal_heavy_server as T  # stdlib-only module; no GPU/model import

    return ModelIdentity(T.MODEL_ID, str(T.CHECKPOINT), T.NATIVE_ASSET, T.NORM_SHA, T.CONFIG, extra_aliases=("ur5e_10hz_v3",))


def authenticate_donor_entry(donor: types.SimpleNamespace, audit_path: str | os.PathLike[str], identity: ModelIdentity) -> dict[str, Any]:
    """Authenticate the working evaluator entry from the camera-ready run metadata.

    For each audited source run: the recorded ``eval_session_meta.json`` must equal,
    exactly, the metadata the donor script's OWN parser/plan/``_build_session_meta``
    regenerate from the recorded arguments (so unrecorded options sit at the
    donor's current defaults); the model row, native-norm hash, summary counts and
    the prompt of every saved trial (language_instruction == donor TASK_INSTRUCTIONS
    by component NAME) must agree with the audit. Nothing is selected by filename.
    """
    audit = json.loads(Path(audit_path).read_text())
    problems: list[str] = []
    if audit.get("model_id") != identity.model_id:
        problems.append(f"audit model_id {audit.get('model_id')!r} != {identity.model_id!r}")
    if not identity.norm_path.is_file():
        problems.append(f"native norm file absent: {identity.norm_path}")
    elif sha256_file(identity.norm_path) != identity.norm_sha256:
        problems.append("native norm sha256 differs from the authenticated value")
    if audit.get("cap_normalized") != 160.0 / 255.0 or audit.get("cap_integer_value") != 160:
        problems.append("audit gripper cap is not 160/255")
    sources: list[dict[str, Any]] = []
    profile: dict[str, Any] | None = None
    spec_dict: dict[str, Any] | None = None
    tasks = donor.config.TASK_INSTRUCTIONS
    for rec in audit.get("source_records", []):
        run_dir = Path(rec["source"])
        entry: dict[str, Any] = {"run_dir": str(run_dir)}
        try:
            meta_path, models_path = run_dir / "eval_session_meta.json", run_dir / "models.json"
            meta = json.loads(meta_path.read_text())
            models = donor.plan.load_model_registry(models_path)
            argv = ["--run-id", meta["run_id"], "--models-file", str(models_path), "--configs", ",".join(meta["configs"]), "--components", ",".join(meta["components"]),
                    "--trials-per-component", str(meta["trials_per_component"]), "--trial-order", meta.get("trial_order", donor.plan.DEFAULT_TRIAL_ORDER),
                    "--operator", meta["operator"], "--mandatory-break-every", str(meta["runner"]["mandatory_break_every"])]
            if meta["runner"].get("binary_feedback"):
                argv.append("--binary-feedback")
            args = donor.script.parse_args(argv)
            plan = donor.plan.build_eval_plan(run_id=args.run_id, models=models, configs=meta["configs"], components=meta["components"], trials_per_component=args.trials_per_component, trial_order=args.trial_order)
            rebuilt = json.loads(json.dumps(donor.script._build_session_meta(args=args, plan_count=len(plan), summary=donor.plan.plan_summary(plan), models=models)))  # noqa: SLF001
            entry["metadata_reconstructed_by_donor_script"] = rebuilt == meta
            if rebuilt != meta:
                problems.append(f"{run_dir}: recorded metadata differs from the donor script's reconstruction in keys {sorted(k for k in set(rebuilt) | set(meta) if rebuilt.get(k) != meta.get(k))}")
            if rebuilt["runner"] != rec.get("runner_metadata"):
                problems.append(f"{run_dir}: runner profile differs from the audit record")
            row = next((m for m in models if m.model_id == identity.model_id), None)
            if row is None:
                problems.append(f"{run_dir}: model {identity.model_id} absent from models.json")
            else:
                if row.model_type != "openpi" or row.checkpoint_path != identity.checkpoint_path:
                    problems.append(f"{run_dir}: model row is not the authenticated openpi checkpoint")
                if identity.norm_sha256[:8] not in row.notes:
                    problems.append(f"{run_dir}: model notes do not carry the native norm prefix {identity.norm_sha256[:8]}")
                if rebuilt["models"] != [m.to_dict() for m in models]:
                    problems.append(f"{run_dir}: meta model list differs from models.json")
                spec_dict = spec_dict or row.to_dict()
            rows = [json.loads(line) for line in (run_dir / "summary.jsonl").read_text().splitlines() if line.strip()]
            rows = [r for r in rows if r.get("model_id") == identity.model_id]
            counts = {"attempts": len(rows), "operator_approach_successes": sum(1 for r in rows if r.get("operator_label") == "success"),
                      "manual_stop": sum(1 for r in rows if r.get("stop_source") == "manual_stop"), "timeout": sum(1 for r in rows if r.get("stop_source") == "timeout")}
            entry["summary_counts"] = counts
            for k, v in counts.items():
                if v != rec.get(k):
                    problems.append(f"{run_dir}: summary {k}={v} != audit {rec.get(k)}")
            bad_prompt = 0
            for r in rows:
                ep = run_dir / r["model_id"] / r["config_id"] / r["component"] / f"trial_{int(r['trial_index']):03d}" / "episode_meta.json"
                em = json.loads(ep.read_text())
                if em.get("language_instruction") != tasks.get(r["component"]) or em.get("checkpoint_path") != identity.checkpoint_path or em.get("unnorm_key") != (row.unnorm_key if row else None):
                    bad_prompt += 1
            entry["prompt_lookup_mismatches"] = bad_prompt
            if bad_prompt:
                problems.append(f"{run_dir}: {bad_prompt} saved trials differ from the donor prompt registry / checkpoint")
            entry["meta_sha256"], entry["models_sha256"], entry["summary_sha256"] = sha256_file(meta_path), sha256_file(models_path), sha256_file(run_dir / "summary.jsonl")
            profile = profile or rebuilt["runner"]
            if profile != rebuilt["runner"]:
                problems.append(f"{run_dir}: runner profile differs between audited runs")
        except Exception as exc:  # noqa: BLE001
            problems.append(f"{run_dir}: authentication error {exc!r}")
        sources.append(entry)
    if not sources or profile is None or spec_dict is None:
        problems.append("no authenticated source run")
    if problems:
        raise Refused("donor entry NOT authenticated: " + "; ".join(problems))
    return {
        "schema": "experiment_a_donor_authentication.v1", "entry": "scripts/run_stage_b_rollout_eval.py", "donor_root": str(donor.root),
        "audit_path": str(audit_path), "audit_sha256": sha256_file(audit_path), "identity": dataclasses.asdict(identity), "norm_sha256_verified": identity.norm_sha256,
        "model_spec": spec_dict, "runner_profile": profile, "sources": sources, "donor_file_sha256": donor.files,
        "note": "runtime provenance only; not training data; inner-8 stays excluded from the learning pool",
    }


# ---------------------------------------------------------------------------
# measured state, settling, session start
# ---------------------------------------------------------------------------


def read_state(obs_client: Any) -> dict[str, Any]:
    """Strict measured joints + gripper (no permissive fallbacks)."""
    try:
        obs = obs_client.get_observations()
        q = np.asarray(obs["joint_positions"], dtype=float).reshape(-1)[:6]
        g = np.asarray(obs["gripper_position"], dtype=float).reshape(-1)
    except Exception as exc:  # noqa: BLE001
        raise Halt(f"measured state unreadable: {exc!r}") from exc
    if q.size != 6 or not np.all(np.isfinite(q)) or g.size < 1 or not np.isfinite(g[0]):
        raise Halt("measured joints/gripper are missing or non-finite")
    return {"joints": [float(x) for x in q], "gripper_raw": int(round(float(g[0]) * 255.0)), "obs_timestamp": float(obs["obs_timestamp"]) if "obs_timestamp" in obs else None}


def wait_settled(obs_client: Any, cfg: dict[str, Any], *, clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep) -> dict[str, Any]:
    start = clock()
    samples: list[tuple[float, np.ndarray]] = []
    while True:
        t = clock()
        samples.append((t, np.asarray(read_state(obs_client)["joints"])))
        window = [s for s in samples if s[0] >= t - cfg["min_duration_s"]]
        prior = [s for s in samples if s[0] < t - cfg["min_duration_s"]]
        if prior:
            window = [prior[-1]] + window
        if len(window) >= cfg["window_samples"] and window[-1][0] - window[0][0] >= cfg["min_duration_s"]:
            steps = [float(np.linalg.norm(window[i][1] - window[i - 1][1])) for i in range(1, len(window))]
            span = max(float(np.linalg.norm(w[1] - window[0][1])) for w in window)
            if max(steps) < cfg["dq_threshold_rad"] and span < cfg["dq_threshold_rad"]:
                return {"ok": True, "reason": "settled", "samples": len(samples), "elapsed_s": t - start, "window_span_rad": span, "config": dict(cfg)}
        if t - start >= cfg["timeout_s"]:
            return {"ok": False, "reason": "timeout", "samples": len(samples), "elapsed_s": t - start, "config": dict(cfg)}
        sleep(cfg["poll_s"])


@dataclass
class Start:
    start_id: str
    kind: str  # "home" | "joystick"
    joints: list[float]  # reset target (donor HOME values, or the measured joystick pose)
    gripper: int
    created_for_component: str | None
    parent_start_id: str | None
    created_at: float
    source: str
    measured: dict[str, Any] | None = None  # settled measured state after creation (tcp pose included)

    def to_dict(self) -> dict[str, Any]:
        return {"schema": START_SCHEMA, **dataclasses.asdict(self)}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Start":
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    def class_for(self, component: str) -> str:
        if self.kind == "home":
            return "ordinary_home"
        return "joystick_near" if self.created_for_component == component else "retained_anchor_cross_component"


def strict_home(donor_root: Path) -> tuple[list[float], int, str]:
    """HOME from the donor's own file by ABSOLUTE path, read-only. Missing / unreadable / sha-changed -> refused (no silent constants)."""
    path = donor_root / "configs" / "home_position.json"
    try:
        sha = sha256_file(path)
        raw = json.loads(path.read_text())
        joints = [float(x) for x in raw["joints_rad"]]
        grip = int(raw["gripper_pos"])
    except Exception as exc:  # noqa: BLE001
        raise Refused(f"donor HOME unreadable ({path}): {exc!r}; no fallback to constants") from exc
    if sha != EXPECTED_HOME_SHA:
        raise Refused(f"donor HOME sha256 {sha} != expected {EXPECTED_HOME_SHA}; refusing (no fallback)")
    if len(joints) != 6 or not all(np.isfinite(joints)):
        raise Refused(f"donor HOME must hold 6 finite joints: {path}")
    return joints, grip, sha


def verify_norm_aliases(identity: ModelIdentity) -> dict[str, str]:
    out = {}
    for p in identity.alias_paths():
        if not p.is_file():
            raise Refused(f"native norm alias absent: {p}")
        h = sha256_file(p)
        if h != identity.norm_sha256:
            raise Refused(f"norm alias {p} sha256 {h} != {identity.norm_sha256}")
        out[str(p)] = h
    return out


def profile_diff(receipt_profile: dict[str, Any] | None) -> dict[str, Any]:
    """Pinned camera-ready profile vs a receipt's runner profile (keys of the pinned profile only)."""
    if receipt_profile is None:
        return {"compared_to": None, "diff": {}}
    diff = {k: {"pinned": v, "receipt": receipt_profile.get(k)} for k, v in PINNED_PROFILE.items() if receipt_profile.get(k) != v}
    return {"compared_to": "profile receipt", "diff": diff}


def compare_source_baseline(donor: types.SimpleNamespace, baseline: Path) -> dict[str, Any]:
    if not baseline.is_file():
        return {"baseline": str(baseline), "present": False}
    rec = json.loads(baseline.read_text()).get("source_sha256", {})
    same, differs, unhashed = [], [], []
    for path, sha in rec.items():
        try:
            rel = str(Path(path).resolve().relative_to(donor.root))
        except ValueError:
            continue
        if rel in donor.files:
            (same if donor.files[rel] == sha else differs).append(rel)
        else:
            unhashed.append(rel)
    return {"baseline": str(baseline), "present": True, "same": same, "differs": differs, "not_imported_by_adapter": unhashed}


# ---------------------------------------------------------------------------
# simulated (inert) transports for --sim and tests
# ---------------------------------------------------------------------------


class SimRobot:
    def __init__(self, q: Sequence[float], gripper: int = 3, on_call: Callable[[str, dict[str, Any]], None] | None = None):
        self.q = np.asarray(q, dtype=float).copy()
        self.g = int(gripper)
        self.tcp = np.array([-0.14, -0.43, 0.20, 2.84, 0.0, 0.0])
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.on_call = on_call
        self.closed = False
        self.ignore_move_joints = False  # test knob: a reset that does not arrive
        self.drift_after_stop = 0.0  # test knob: an arm that keeps creeping after servo_stop
        self._drifting = False

    def _log(self, name: str, **kw: Any) -> None:
        self.calls.append((name, kw))
        if self.on_call is not None:
            self.on_call(name, kw)

    def count(self, name: str) -> int:
        return sum(1 for n, _ in self.calls if n == name)

    def get_observations(self) -> dict[str, Any]:
        if self._drifting:
            self.q[1] += self.drift_after_stop
        return {"joint_positions": self.q.copy(), "ee_pos_quat": np.array([*self.tcp[:3], 0.0, 0.0, 0.0, 1.0]), "gripper_position": np.array([self.g / 255.0]), "obs_timestamp": time.time()}

    def get_observations_at(self, target_time: float) -> dict[str, Any]:
        return self.get_observations()

    def get_joint_state(self) -> np.ndarray:
        self._log("get_joint_state")
        return np.append(self.q.copy(), self.g / 255.0)

    def get_tcp_pose_raw(self) -> np.ndarray:
        self._log("get_tcp_pose_raw")
        return self.tcp.copy()

    def move_linear(self, pose, speed=0.1, accel=0.5, asynchronous=False) -> None:
        self._log("move_linear", pose=[float(x) for x in pose])
        self.tcp = np.asarray(pose, dtype=float).copy()

    def move_joints(self, joints, speed=0.5, accel=0.3) -> None:
        self._log("move_joints", joints=[float(x) for x in joints])
        if not self.ignore_move_joints:
            self.q = np.asarray(joints, dtype=float)[:6].copy()

    def command_joint_state(self, target) -> None:
        t = np.asarray(target, dtype=float).reshape(-1)
        self._log("command_joint_state")
        self.q = t[:6].copy()
        if t.size > 6:
            self.g = int(round(float(t[6]) * 255.0))

    def command_cartesian_velocity(self, velocity, acceleration=0.5, time_running=0.1, gripper_vel=0.0) -> None:
        self._log("command_cartesian_velocity")
        v = np.asarray(velocity, dtype=float).reshape(-1)
        self.tcp[:3] += v[:3] * float(time_running)
        self.q[0] += float(v[0]) * float(time_running) * 2.0

    def set_gripper(self, pos) -> None:
        self._log("set_gripper", pos=int(pos))
        self.g = int(pos)

    def set_gripper_speed(self, speed) -> None:
        self._log("set_gripper_speed", speed=int(speed))

    def servo_stop(self) -> None:
        self._log("servo_stop")
        self._drifting = self.drift_after_stop != 0.0 and self.count("command_joint_state") > 0  # creep only after a policy trial

    def speed_stop(self) -> None:
        self._log("speed_stop")

    def stop_linear(self) -> None:
        self._log("stop_linear")

    def stop_joints(self) -> None:
        self._log("stop_joints")

    def close(self) -> None:
        self.closed = True


class SimCamera:
    def __init__(self, shade: int = 90):
        self.shade = shade
        self._t = 0.0

    def read(self, img_size=None):
        self._t = max(time.time(), self._t + 1e-3)
        return self._t, np.full((64, 64, 3), self.shade, dtype=np.uint8), np.zeros((64, 64), dtype=np.uint16)

    def close(self) -> None:
        pass


class SimPolicy:
    """Stands in for the donor's WebsocketClientPolicy (answers the donor's real OpenPIAdapter)."""

    def __init__(self, metadata: dict[str, Any], *, native_stop_after: int = 2, stop_run_len: int = 10, fail_at_query: int | None = None, log: list[Any] | None = None):
        self.metadata, self.native_stop_after, self.stop_run_len, self.fail_at_query = dict(metadata), native_stop_after, stop_run_len, fail_at_query
        self.queries = 0
        self.closed = False
        self.log = log if log is not None else []

    def get_server_metadata(self) -> dict[str, Any]:
        return dict(self.metadata)

    def close(self) -> None:
        self.closed = True

    def infer(self, request: dict[str, Any]) -> dict[str, Any]:
        idx = self.queries
        self.queries += 1
        self.log.append({"query": idx, "keys": sorted(request), "prompt": request.get("prompt")})
        if self.fail_at_query is not None and idx >= self.fail_at_query:
            raise RuntimeError("simulated policy fault")
        q = np.asarray(request["observation/state"], dtype=float)[:6]
        chunk = np.zeros((10, 7))
        chunk[:, :6] = q
        chunk[:, 0] += 0.01 * np.arange(1, 11)
        chunk[:, 6] = 0.2
        if self.native_stop_after and idx >= self.native_stop_after:
            chunk[: self.stop_run_len, :6] = q
            chunk[: self.stop_run_len, 6] = 1.0
        return {"actions": chunk}


class SimStopClient:
    """A FRESH robot client used only for the emergency stop stack (the old REQ socket may be broken)."""

    def __init__(self, fail: bool = False):
        self.calls: list[str] = []
        self.fail = fail
        self.closed = False

    def _do(self, name: str) -> None:
        self.calls.append(name)
        if self.fail:
            raise ConnectionError("stop client unreachable")

    def speed_stop(self) -> None:
        self._do("speed_stop")

    def stop_linear(self) -> None:
        self._do("stop_linear")

    def stop_joints(self) -> None:
        self._do("stop_joints")

    def close(self) -> None:
        self.closed = True


class SimJoystick:
    """Fake donor JoystickAgent: a short +x push, then the donor's R34 ``finish_recording``."""

    def __init__(self, polls_before_finish: int = 15, velocity: Sequence[float] = (0.02, 0.0, 0.0, 0.0, 0.0, 0.0), events: Sequence[Any] = (), calibrated: bool = True):
        self.polls, self.limit, self.velocity = 0, polls_before_finish, np.asarray(velocity, dtype=float)
        self.maps: list[str] = []
        self.closed = False
        self.calibration_complete = calibrated  # sim: the donor's 1.5 s axis calibration is instantaneous unless a test says otherwise
        self.events: list[Any] = list(events)  # scripted donor events returned before finish (tests)

    def reload_button_map(self, path: str) -> None:
        self.maps.append(str(path))

    def reset_motion(self) -> None:
        pass

    def _poll_once(self):
        self.polls += 1
        if self.events:
            return self.events.pop(0)
        return ("finish_recording", None) if self.polls > self.limit else None

    def act(self, obs):
        return {"type": "velocity", "velocity": self.velocity if self.polls <= self.limit else np.zeros(6), "acceleration": 0.5, "time": 0.1, "gripper_vel": 0.0}

    def close(self) -> None:
        self.closed = True


# ---------------------------------------------------------------------------
# the session
# ---------------------------------------------------------------------------


@dataclass
class TrialState:
    trial: Any
    component: str
    start: Start
    start_class: str
    stop_source: str | None = None
    settle: dict[str, Any] | None = None
    hard_abort: bool = False
    operator_eof: bool = False
    note_system_generated: bool = False  # the uncertain-label note was supplied by the system, not typed
    native_stop_params: dict[str, Any] | None = None
    policy_identity: dict[str, Any] | None = None
    sidecar_written: bool = False
    reset: dict[str, Any] | None = None


def prompt_component(term: Any, names: Sequence[str], *, current: str | None = None) -> str | None:
    """In-program component menu (names come from the donor registry); ``None`` = quit."""
    while True:
        term.show("Select component:\n" + "\n".join(f"  {i + 1}. {n}" for i, n in enumerate(names)))
        a = term.ask("Component (number or name" + (", Enter = keep " + current if current else "") + ", q = quit): ")
        if a is None or a.strip().lower() in ("q", "quit"):
            return None
        a = a.strip()
        if not a and current:
            return current
        pick = names[int(a) - 1] if a.isdigit() and 1 <= int(a) <= len(names) else a if a in names else None
        if pick:
            return pick
        term.show(f"unknown component {a!r}")


class ExperimentASession:
    def __init__(self, *, donor: types.SimpleNamespace, auth: dict[str, Any], identity: ModelIdentity, term: Any, run_dir: Path, writer: Any, progress: Any, config: Any, spec: Any,
                 robot: Any, obs_client: Any, cameras: dict[str, Any], safety: Any, adapter_factory: Callable[[Any], Any], joystick_factory: Callable[[], Any],
                 references: dict[str, dict[str, Any]], config_id: str, operator: str, settle_cfg: dict[str, Any], clock: Callable[[], float] = time.time,
                 sleep: Callable[[float], None] = time.sleep, runner_sleep: Callable[[float], None] | None = None, live: bool = False, typed_confirmations: bool = False,
                 stop_client_factory: Callable[[], Any] | None = None, joystick_resolver: Callable[[], Any] | None = None, calibration_wait_s: float = 3.5, reposition_timeout_s: float = 300.0, use_current_t3: bool = False):
        self.donor, self.auth, self.identity, self.term = donor, auth, identity, term
        self.use_current_t3 = use_current_t3  # opt-in: use whatever OpenPI policy T3 serves; no terminal-heavy pin
        self.run_dir, self.writer, self.progress, self.config, self.spec = run_dir, writer, progress, config, spec
        self.robot, self.obs_client, self.cameras, self.safety = robot, obs_client, cameras, safety
        self.adapter_factory, self.joystick_factory = adapter_factory, joystick_factory
        self.references, self.config_id, self.operator, self.settle_cfg = references, config_id, operator, settle_cfg
        self.clock, self.sleep, self.runner_sleep = clock, sleep, runner_sleep
        self.live, self.typed_confirmations = live, typed_confirmations
        self.stop_client_factory = stop_client_factory
        self.joystick_resolver = joystick_resolver or (lambda: None)
        self.calibration_wait_s, self.reposition_timeout_s = calibration_wait_s, reposition_timeout_s
        self.agent: Any = None  # donor JoystickAgent, constructed once on the first option 2 and closed at session exit
        self.identity_basis: str | None = None
        self.policy_meta: dict[str, Any] | None = None
        self.first_use_done: set[str] = set()
        self.trial_header = ""
        self.adir = run_dir / "experiment_a"
        self.journal = Journal(self.adir / "journal.jsonl", clock=clock)
        self.latch = StopLatch(term)
        self.component: str | None = None
        self.start: Start | None = None
        self.phase = "idle"
        self.trial_counter = 0
        self.saved_trials: list[str] = []
        self.halt_reason: str | None = None
        self.state: TrialState | None = None
        self.last_agent: Any = None
        c = donor.collection
        self.tol = {"home": float(c.HOME_JOINT_TOL_RAD), "gripper": int(c.HOME_GRIPPER_TOL)}  # imported from the donor, not copied
        self.runner = self._build_runner()

    # -- donor wiring -------------------------------------------------------
    def _shim(self, home_joints: Sequence[float] | None = None, home_gripper: int = 0) -> Any:
        s = types.SimpleNamespace(robot=self.robot, obs_client=self.obs_client, cameras=self.cameras, safety=self.safety, args=argparse.Namespace(model_type=self.spec.model_type),
                                  home_joints=np.asarray(home_joints if home_joints is not None else [], dtype=float), home_gripper=home_gripper)
        coll = self.donor.collection.LiveCollector
        for name in ("_release_servo_mode_for_handoff", "_passive_policy_stop_settle", "_full_stop", "_stop_after_model_rollout"):
            setattr(s, name, types.MethodType(getattr(coll, name), s))
        return s

    def _build_runner(self) -> Any:
        d = self.donor
        hw = d.runner.HardwareHandles(robot=self.robot, obs_client=self.obs_client, cameras=self.cameras, safety_monitor=self.safety, home_joints=None, home_gripper=0)

        def create_adapter(adapter_args: Any) -> Any:
            return self._guarded(self.adapter_factory(adapter_args))

        def agent_factory(adapter: Any, fps: int, prompt: str, component: str, safety_monitor: Any) -> Any:
            self.last_agent = d.vla.VLAAgent(adapter, fps, prompt, task=component, safety_monitor=safety_monitor)
            return self.last_agent

        @contextlib.contextmanager
        def raw_terminal():
            self.latch.reset()
            with self.term.keys():  # the ONLY entry flush (stale input) happens here, before the stop-ready line
                self.term.show(self.trial_header)  # nothing flushes between this print and the rollout's key polling
                yield

        runner = d.runner.RolloutEvalRunner(
            config=self.config, hardware=hw, writer=self.writer, progress=self.progress, build_frame=d.run_inference.build_frame, create_adapter=create_adapter,
            get_obs=d.run_inference.get_obs, vla_agent_factory=agent_factory, stop_after_rollout=self._stop_after_rollout, move_home=self._reset_after_saved_trial,
            prompt_binary_label=self._prompt_label, pre_rollout_gate=lambda **_: None, query_diag_fn=d.collection._build_query_diag_fn_for_test(),  # noqa: SLF001
            raw_terminal=raw_terminal, manual_stop_reader=self.latch.poll, operator=self.operator, clock=self.clock, mandatory_break_every=0, print_fn=self.term.show)
        if self.runner_sleep is not None:
            orig = runner._build_runner  # noqa: SLF001

            def build(model: Any) -> Any:
                r = orig(model)
                r.sleep = self.runner_sleep
                return r

            runner._build_runner = build  # noqa: SLF001
        return runner

    def _adapter_args(self, *, probe: bool = False) -> argparse.Namespace:
        c, m = self.config, self.spec
        return argparse.Namespace(server_host=c.server_host, server_port=m.server_port, model_type=m.model_type, openpi_base=m.openpi_base or c.openpi_base, unnorm_key=m.unnorm_key,
                                  image_size=c.image_size, fps=c.fps, max_steps=c.max_steps, open_loop_horizon=c.open_loop_horizon, inference_obs_mode=c.inference_obs_mode,
                                  inference_obs_max_wait_ms=c.inference_obs_max_wait_ms, probe=probe,
                                  joint_execution_mode=getattr(c, "joint_execution_mode", "paper"))

    def establish_identity(self) -> None:
        """Before ANY motion: port rule, TCP pre-check (the openpi client otherwise retries forever), served identity."""
        host, port = self.spec.server_host, self.spec.server_port
        if port in FORBIDDEN_POLICY_PORTS:
            raise Refused(f"policy port {port} is an unrelated server; refusing")
        if self.live:
            try:
                socket.create_connection((host, port), timeout=3.0).close()
            except OSError as exc:
                raise Refused(f"policy server {host}:{port} is not reachable ({exc!r}); start the terminal-heavy T3 server first") from exc
        adapter = self.adapter_factory(self._adapter_args(probe=True))
        try:
            meta_fn = getattr(getattr(adapter, "policy", None), "get_server_metadata", None)
            if not callable(meta_fn):
                raise Refused("policy client exposes no server metadata; cannot establish the served identity")
            meta = dict(meta_fn() or {})
            from . import probe as P  # read-only use of the project's identity comparison

            cfg = P.load_probe_config(PROBE_CONFIG)
            if self.use_current_t3:
                # Opt-in: no terminal-heavy name/checkpoint/norm comparison and no identity prompt.
                # The actually published metadata (possibly empty) is recorded; nothing is relabelled as terminal-heavy.
                self.identity_basis = "current_t3_published_metadata" if meta else "current_t3_unreported"
            elif any(k in meta for k in P.IDENTITY_FIELDS):
                mism = P.verify_served_identity(meta, cfg)
                if mism:
                    raise Refused("served model identity mismatch: " + "; ".join(mism))
                self.identity_basis = "server_published_identity"
            else:
                if not self.typed_confirmations:
                    raise Refused("server publishes no identity fields; strict (sim) mode refuses")
                if not enter_or_cancel(self.term, "The served metadata carries no identity fields (camera-ready launcher).\n  Enter = T3 banner shows terminal_stop_heavy__cont9999_u10000 and norm OK   0 = cancel : "):
                    raise Refused("served identity not confirmed by the operator")
                self.identity_basis = "launcher_norm_check_plus_operator"
        finally:
            _close_policy(adapter)  # the startup probe's websocket is closed on success AND failure
        self.policy_meta = meta
        self.journal.write("served_identity", basis=self.identity_basis, metadata=meta)

    def _guarded(self, adapter: Any) -> Any:
        meta_fn = getattr(getattr(adapter, "policy", None), "get_server_metadata", None)
        if not callable(meta_fn) or self.identity_basis is None:
            raise Halt("policy server identity was not established; refusing")
        meta = dict(meta_fn() or {})
        from . import probe as P

        if self.identity_basis == "server_published_identity":
            mism = P.verify_served_identity(meta, P.load_probe_config(PROBE_CONFIG))
            if mism:
                raise Halt("policy server identity mismatch: " + "; ".join(mism))
        elif meta != self.policy_meta:
            raise Halt("served metadata changed since the operator-confirmed session start")
        session = self
        ident = {"basis": self.identity_basis, **{k: meta.get(k) for k in P.IDENTITY_FIELDS if k in meta}}

        class Guarded:
            """Donor adapter + a dispatch guard: nothing is sent after an operator stop key."""

            policy_identity = ident

            def apply_action(self, action: Any, obs: Any, robot: Any, safety: Any) -> Any:
                if session.latch.poll() is not None:
                    invalidate = getattr(adapter, "invalidate_reference", None)
                    if callable(invalidate):  # coordinated: no reusable reference survives a suppression
                        invalidate("operator_stop_latched")
                    return {"post_safety_clamp_action": None, "extra": {"dispatch_suppressed": "operator_stop_latched"}}
                return adapter.apply_action(action, obs, robot, safety)

            def __getattr__(self, name: str) -> Any:
                return getattr(adapter, name)

        g = Guarded()
        if self.state is not None:
            self.state.policy_identity = ident
        return g

    # -- trial callbacks ----------------------------------------------------
    def _stop_after_rollout(self, stop_source: str, model: Any) -> None:
        st = self.state
        st.stop_source = stop_source
        shim = self._shim()
        shim._stop_after_model_rollout(stop_source)  # donor stop: passive settle + servoStop, or full stop for q
        if stop_source == "unsafe_abort":
            st.hard_abort = True
            return
        st.settle = wait_settled(self.obs_client, self.settle_cfg, clock=self.clock, sleep=self.sleep)
        st.native_stop_params = dict(getattr(self.last_agent, "_stop_params", {}) or {})
        self.journal.write("stopped", trial=st.trial.eval_trial_id, stop_source=stop_source, settle=st.settle)
        if st.settle["ok"]:
            self.phase = "stopped"  # arm is stationary: Ctrl+C from here halts without the RTDE-killing full stop
            self.term.show(f"[STOP] software stop confirmed (stop_source={stop_source}); arm settled in {st.settle['elapsed_s']:.2f}s.")
        else:
            self.term.show(f"[STOP] stop_source={stop_source} but the arm did NOT settle ({st.settle['reason']}). The result will be saved, then the session halts WITHOUT reset.")

    def _prompt_label(self, *, stop_source: str, operator: str, **_: Any) -> Any:
        fb = self.donor.feedback
        if stop_source == "unsafe_abort":
            return fb.prompt_eval_label(stop_source=stop_source, input_fn=lambda p: self.term.ask(p) or "", operator=operator, print_fn=self.term.show)
        label = None
        while label is None:
            a = self.term.ask("Did the approach succeed?  1 = success   2 = failure   3 = uncertain : ")
            if a is None:
                self.state.operator_eof = True
                self.state.note_system_generated = True
                return fb.EvalFeedback(label=fb.UNCERTAIN_LABEL, note="operator input closed (EOF) before an answer; not an operator judgment (system-generated note)", operator=operator)
            label = {"1": fb.SUCCESS_LABEL, "2": fb.FAILURE_LABEL, "3": fb.UNCERTAIN_LABEL}.get(a)
            if label is None:
                self.term.show("invalid choice: enter 1, 2 or 3")
        note = (self.term.ask("Notes (optional, Enter to skip): ") or "").strip()
        if label == fb.UNCERTAIN_LABEL and not note:  # the donor requires a note for this label; never force typing
            note = "operator chose 3 (uncertain); no free-text note"
            self.state.note_system_generated = True
        return fb.EvalFeedback(label=label, note=note, operator=operator)

    def _reset_after_saved_trial(self) -> None:
        """Called by the donor after save_trial: write the sidecar first, then reset to the CURRENT start."""
        st = self.state
        if st.hard_abort or st.operator_eof or not (st.settle and st.settle["ok"]):
            raise Halt("reset withheld: " + ("hard abort" if st.hard_abort else "operator input closed" if st.operator_eof else "arm not settled after stop"))
        self._write_sidecar(st)
        first_use = None
        if self.start.kind == "joystick" and self.start.start_id not in self.first_use_done:
            if self.typed_confirmations:
                if not enter_or_cancel(self.term, f"First return to the NEW start {self.start.start_id}: the donor lifts TCP +Z 0.10 m, then moves joint-space to the start. Clear the path.\n  Enter = move to the start   0 = cancel (halt) : "):
                    raise Halt(f"first return to {self.start.start_id} declined; arm left stopped (no HOME substitution)")
                first_use = True
            self.first_use_done.add(self.start.start_id)
            self.journal.write("first_use_confirmed", start_id=self.start.start_id, enter_confirmed=first_use)
        self.journal.write("reset_begin", trial=st.trial.eval_trial_id, start_id=self.start.start_id, kind=self.start.kind)
        self.phase = "reset"
        try:
            event = self._move_to_start()
            settle = wait_settled(self.obs_client, self.settle_cfg, clock=self.clock, sleep=self.sleep)
            check = self.verify_at_start(self.start, timeout_s=self.settle_cfg["timeout_s"])
        except Halt:
            self.phase = "idle"
            raise
        except Exception as exc:  # noqa: BLE001
            self.phase = "idle"
            raise Halt(f"reset failed with the arm possibly displaced: {exc!r}") from exc
        # NOTE: no `finally` -- a KeyboardInterrupt must reach the handlers with phase still "reset" so the fresh-client hard stop fires.
        self.phase = "idle"
        st.reset = {"primitive": self._primitive_name(), "event": event, "settle": settle, "return_check": check, "first_use_confirmed": first_use}
        write_json(self.writer.trial_dir(st.trial) / "experiment_a_reset.json", {"schema": TRIAL_SCHEMA, "eval_trial_id": st.trial.eval_trial_id, **st.reset})
        self.journal.write("reset_end", trial=st.trial.eval_trial_id, ok=check["ok"] and settle["ok"], return_check=check)
        if not settle["ok"] or not check["ok"]:
            raise Halt(f"return check failed after reset (settled={settle['ok']}, at_start={check['ok']}); halting, no further motion")

    def _primitive_name(self) -> str:
        return "donor collection._move_home_with_event retargeted to the session start (skip if within HOME_JOINT_TOL_RAD/HOME_GRIPPER_TOL, else lift TCP +Z POST_TRIAL_LIFT_Z_M, move_joints, set_gripper)"

    def _move_to_start(self) -> dict[str, Any] | None:
        s = self.start
        shim = self._shim(s.joints, s.gripper)
        shim._release_servo_mode_for_handoff()  # noqa: SLF001 idempotent; the donor omits it after a timeout stop
        return self.donor.collection._move_home_with_event(shim)  # noqa: SLF001 same primitive for HOME and joystick starts

    # -- start handling -----------------------------------------------------
    def verify_at_start(self, start: Start, *, timeout_s: float) -> dict[str, Any]:
        tol_j = self.tol["home"]  # HOME_JOINT_TOL_RAD for EVERY start (the donor move_home skip uses the same value)
        t0 = self.clock()
        while True:
            m = read_state(self.obs_client)
            err = max(abs(a - b) for a, b in zip(m["joints"], start.joints))
            gerr = abs(m["gripper_raw"] - int(start.gripper))
            ok = err <= tol_j and gerr <= self.tol["gripper"]
            if ok or self.clock() - t0 >= timeout_s:
                return {"ok": ok, "joint_error_max_rad": err, "joint_tolerance_rad": tol_j, "gripper_error": gerr, "gripper_tolerance": self.tol["gripper"], "measured": m,
                        "criterion": "donor already-home tolerances (HOME_JOINT_TOL_RAD, HOME_GRIPPER_TOL) for every start"}
            self.sleep(self.settle_cfg["poll_s"])

    def _measure(self) -> dict[str, Any]:
        m = read_state(self.obs_client)
        try:
            tcp = np.asarray(self.robot.get_tcp_pose_raw(), dtype=float).reshape(-1)[:6]
        except Exception as exc:  # noqa: BLE001
            raise Halt(f"TCP pose unreadable: {exc!r}") from exc
        if tcp.size != 6 or not np.all(np.isfinite(tcp)):
            raise Halt("TCP pose missing or non-finite")
        return {**m, "tcp_pose": [float(x) for x in tcp], "measured_at": self.clock()}

    def _save_start(self, s: Start) -> None:
        write_json(self.adir / "starts" / f"{s.start_id}.json", s.to_dict(), exclusive=True)
        write_json(self.adir / "session_start.json", s.to_dict())
        self.journal.write("session_start_set", start=s.to_dict())

    def initialise_home(self, donor_root: Path) -> None:
        joints, grip, home_sha = strict_home(donor_root)
        s = Start("start_000_home", "home", joints, grip, None, None, self.clock(), f"donor configs/home_position.json sha256={home_sha}")
        self.start = s
        self.phase = "reset"
        try:
            self._move_to_start()
            settle = wait_settled(self.obs_client, self.settle_cfg, clock=self.clock, sleep=self.sleep)
            check = self.verify_at_start(s, timeout_s=self.settle_cfg["timeout_s"])
        except Exception:
            self.phase = "idle"  # KeyboardInterrupt is deliberately not caught: phase stays "reset" for the hard stop
            raise
        self.phase = "idle"
        if not settle["ok"] or not check["ok"]:
            raise Halt(f"initial HOME not reached/settled (settled={settle['ok']}, at_home={check['ok']})")
        s.measured = self._measure()
        self._save_start(s)

    def resume_start(self) -> None:
        p = self.adir / "session_start.json"
        if not p.is_file():
            raise Refused(f"--resume needs {p}")
        s = Start.from_dict(json.loads(p.read_text()))
        check = self.verify_at_start(s, timeout_s=self.settle_cfg["timeout_s"])
        if not check["ok"]:
            raise Refused(f"arm is not at the persisted session start {s.start_id} (joint error {check['joint_error_max_rad']:.4f} rad); not resuming")
        self.start = s
        self.journal.write("session_resumed", start_id=s.start_id)

    def _ensure_agent(self) -> Any | None:
        """Construct the donor JoystickAgent ONCE (first option 2). Refuse (menu continues) if the sticks cannot be resolved or never calibrate."""
        if self.agent is not None:
            return self.agent
        d, root = self.donor, self.donor.root
        try:
            self.joystick_resolver()  # donor resolver (GUID mapping): SystemExit => no silent pygame-index fallback
        except BaseException as exc:  # noqa: BLE001 - SystemExit included on purpose
            if isinstance(exc, KeyboardInterrupt):
                raise
            self.term.show(f"[REPOSITION] refused: the left/right sticks cannot be resolved by GUID ({exc}). The arm stays at {self.start.start_id}.")
            self.journal.write("reposition_refused", reason="guid_resolver", detail=str(exc))
            return None
        self.term.show("[REPOSITION] HANDS OFF THE STICKS: the donor calibrates the axis centres now.")
        agent = self.joystick_factory()
        initial = getattr(agent, "_left_center", None)

        def ready() -> bool:
            flag = getattr(agent, "calibration_complete", None)
            return bool(flag) if flag is not None else getattr(agent, "_left_center", None) is not initial

        ok = False
        for _ in range(max(1, int(self.calibration_wait_s / 0.05))):  # donor _calibrate = 1.0 s sleep + 50 x 0.01 s; the bound adds margin
            if ready():
                ok = True
                break
            self.sleep(0.05)
        if not ok:
            with contextlib.suppress(Exception):
                agent.close()
            self.term.show(f"[REPOSITION] refused: the joystick did not finish calibrating within {self.calibration_wait_s:.1f}s (two sticks needed). The arm stays at {self.start.start_id}.")
            self.journal.write("reposition_refused", reason="calibration_timeout", wait_s=self.calibration_wait_s)
            return None
        mod = Path(getattr(d.joystick, "__file__", "")).resolve()
        maps = {"default": root / "configs" / "button_mapping.json", "correction": root / "configs" / "button_mapping_stage_b_correction.json", "guid_mapping": root / "configs" / "joystick_mapping.json"}
        self.journal.write("joystick_provenance", module=str(mod), module_sha256=sha256_file(mod) if mod.is_file() else None,
                           **{f"{k}_path": str(v) for k, v in maps.items()}, **{f"{k}_sha256": sha256_file(v) if v.is_file() else None for k, v in maps.items()})
        self.agent = agent
        return agent

    def reposition(self) -> bool:
        """Option 2. True = a new start was recorded; False = refused with the arm untouched."""
        agent = self._ensure_agent()
        if agent is None:
            return False
        d, root = self.donor, self.donor.root
        self.phase = "reposition"
        self.journal.write("reposition_begin", from_start=self.start.start_id, component=self.component)
        self.term.show("[REPOSITION] joystick active (donor correction map). Move the arm; R34 finishes; q = emergency abort.")
        self._shim()._release_servo_mode_for_handoff()  # noqa: SLF001 servoJ -> speedL handoff, as the donor's human segments do
        maps = {"default": str(root / "configs" / "button_mapping.json"), "correction": str(root / "configs" / "button_mapping_stage_b_correction.json")}
        controller = d.teleop.TeleopCaptureController(agent, self.robot)
        thread = d.teleop.TeleopThread(controller)
        started = hard = False
        try:
            agent.reload_button_map(maps["correction"])
            agent.reset_motion()
            with contextlib.suppress(Exception):
                self.robot.set_gripper_speed(int(d.collection.TELEOP_GRIPPER_SPEED))  # as the donor human segments do
            thread.start()
            started = True
            controller.set_active(True)
            deadline = self.clock() + self.reposition_timeout_s
            with self.term.keys():
                while True:
                    if not thread.is_alive():
                        raise Halt(f"teleop thread died: {thread.last_error!r}")
                    if self.term.poll_stop() == "unsafe_abort":
                        raise HardAbort("operator q during joystick repositioning")
                    if self.clock() > deadline:
                        raise HardAbort(f"R34 not pressed within {self.reposition_timeout_s:.0f}s; stopping")
                    event = agent._poll_once()  # noqa: SLF001 - donor API, as its own collection loop
                    if event and event[0] == "finish_recording":
                        break
                    if event and event[0] in ("interrupt", "home_and_save"):
                        raise Halt(f"joystick repositioning aborted by operator event {event[0]}; arm stopped, start unchanged")
                    time.sleep(0.01)
        except HardAbort:
            hard = True
            raise
        finally:
            thread.stop()
            if started:
                thread.join(timeout=2.0)
            with contextlib.suppress(Exception):
                controller.set_active(False)  # donor: speed_stop
            with contextlib.suppress(Exception):
                self.sleep(0.05)
            with contextlib.suppress(Exception):
                agent.reload_button_map(maps["default"])  # the agent persists: restore the default map
            if hard:
                self._hard_stop("q / timeout during joystick repositioning")
        self.journal.write("joystick_released", maps=maps)
        settle = wait_settled(self.obs_client, self.settle_cfg, clock=self.clock, sleep=self.sleep)
        if not settle["ok"]:
            raise Halt("arm did not settle after joystick repositioning; no start recorded")
        m = self._measure()
        n = int(self.start.start_id.split("_")[1]) + 1
        s = Start(f"start_{n:03d}_joystick", "joystick", list(m["joints"]), int(m["gripper_raw"]), self.component, self.start.start_id, self.clock(), "joystick_reposition", measured={**m, "settle": settle})
        self._save_start(s)
        self.start = s
        self.phase = "idle"
        self.term.show(f"[REPOSITION] new session start {s.start_id} recorded from the fresh settled measurement.")
        return True

    # -- results ------------------------------------------------------------
    def _reference_binding(self, component: str) -> dict[str, Any]:
        ref = self.references.get(component)
        if ref is None:
            return {"bound": False, "geometry": "unknown", "target_instance_attribution": "unknown", "used_by_policy": False}
        return {"bound": True, "component": component, "used_by_policy": False, **{k: ref.get(k) for k in ("path", "sha256", "reference_id", "target_instance_id", "board_id")}}

    def _write_sidecar(self, st: TrialState) -> None:
        if st.sidecar_written:
            return
        tdir = self.writer.trial_dir(st.trial)
        row = {
            "schema": TRIAL_SCHEMA, "eval_trial_id": st.trial.eval_trial_id, "run_id": st.trial.run_id, "component": st.component, "config_id": st.trial.config_id,
            "prompt": self.donor.config.TASK_INSTRUCTIONS[st.component], "stop_source": st.stop_source, "settle": st.settle, "native_stop_params": st.native_stop_params,
            "policy_server_identity": st.policy_identity, "start": st.start.to_dict(), "start_class": st.start_class, "start_class_note":
            "a retained session start from another component is labelled retained_anchor_cross_component, never that component's qualified near-start",
            "evaluator_reference": self._reference_binding(st.component), "runner_profile": self.config.to_dict(),
            "operator_input_closed": st.operator_eof, "note_system_generated": st.note_system_generated, "hard_abort": st.hard_abort, "written_before_reset": st.reset is None,
            "provenance_sha256": hashlib.sha256(json.dumps(self.auth, sort_keys=True, default=str).encode()).hexdigest(), "identity_basis": self.identity_basis,
            "not_autonomous_system_success": True, "geometry_and_instance_attribution": "unknown unless evaluator_reference.bound",
        }
        write_json(tdir / "experiment_a_trial.json", row)
        st.sidecar_written = True

    def _next_trial(self) -> Any:
        d = self.donor
        comp = self.component
        base = self.writer.model_dir(self.spec.model_id) / self.config_id / comp
        idx = 0
        while (base / f"trial_{idx:03d}").exists():
            idx += 1
        spec = d.plan.EvalTrialSpec(run_id=self.writer.run_id, model_id=self.spec.model_id, config_id=self.config_id, component=comp, trial_index=idx,
                                    component_index=d.config.COMPONENT_SEQUENCE.index(comp), global_index=self.trial_counter)
        self.trial_counter += 1
        return spec

    def run_trial(self) -> str:
        check = self.verify_at_start(self.start, timeout_s=1.0)
        if not check["ok"]:
            raise Halt(f"arm is not at the session start {self.start.start_id} (joint error {check['joint_error_max_rad']:.4f} rad); trial refused, no motion")
        trial = self._next_trial()
        if self.writer.trial_dir(trial).exists():
            raise Halt(f"trial directory already exists, refusing before any motion: {self.writer.trial_dir(trial)}")
        st = self.state = TrialState(trial=trial, component=self.component, start=self.start, start_class=self.start.class_for(self.component))
        # Printed by raw_terminal() AFTER the keys() entry flush/cbreak: a key typed after the "stop-ready" line is always read.
        self.trial_header = (f"\n=== TRIAL {trial.eval_trial_id}\n    component={self.component}  start={self.start.start_id} ({st.start_class})\n    prompt: {self.donor.config.TASK_INSTRUCTIONS[self.component]}\n"
                             f"    joint execution: {getattr(self.config, 'joint_execution_mode', 'paper')}\n"
                             "    s = stop (no Enter)   q / Ctrl+C = emergency abort")
        self.journal.write("trial_begin", trial=trial.eval_trial_id, component=self.component, start_id=self.start.start_id, start_class=st.start_class)
        self.phase = "trial"
        try:
            stop_source = self.runner._run_one_trial(trial, self.spec, move_home_before=False)  # noqa: SLF001 - the donor's own trial body
        except KeyboardInterrupt:
            delivered = self._hard_stop("Ctrl+C") if self.phase in HARD_STOP_PHASES else None
            self._after_trial(st, failed="Ctrl+C")
            raise HardAbort(f"Ctrl+C: {_stop_words(delivered)}, no reset") from None
        except Halt as exc:
            self._after_trial(st, failed=str(exc))
            raise
        except Exception as exc:  # noqa: BLE001
            with contextlib.suppress(Exception):
                self._shim()._stop_after_model_rollout("manual_stop")  # gentle donor stop; the cause may be a dead link
            self._after_trial(st, failed=repr(exc))
            raise Halt(f"fault during trial: {exc!r}; stopped, no reset") from exc
        finally:
            self.phase = "idle"
        self._after_trial(st)
        if stop_source == "unsafe_abort":
            raise HardAbort("operator q: donor full stop stack called on the existing client (delivery not confirmed; verify the arm), no reset")
        return stop_source

    def _after_trial(self, st: TrialState, failed: str | None = None) -> None:
        saved = (self.writer.trial_dir(st.trial) / "rollout_eval_summary.json").is_file()
        if saved:
            self._write_sidecar(st)
            self.progress.mark_completed(st.trial)
            self.saved_trials.append(st.trial.eval_trial_id)
        else:
            self.progress.mark_failed(st.trial, failed or "not saved")
        self.journal.write("trial_end", trial=st.trial.eval_trial_id, saved=saved, stop_source=st.stop_source, failed=failed)

    def _hard_stop(self, why: str) -> bool:
        """Emergency stack (donor _full_stop order) through a FRESH client; every call's outcome is recorded."""
        results: dict[str, str] = {}
        client = None
        try:
            if self.stop_client_factory is None:
                raise RuntimeError("no stop-client factory")
            client = self.stop_client_factory()
        except Exception as exc:  # noqa: BLE001
            results["client"] = f"failed: {exc!r}"
        if client is not None:
            for name in ("speed_stop", "stop_linear", "stop_joints"):
                try:
                    getattr(client, name)()
                    results[name] = "delivered"
                except Exception as exc:  # noqa: BLE001
                    results[name] = f"failed: {exc!r}"
            with contextlib.suppress(Exception):
                client.close()
        ok = any(v == "delivered" for v in results.values())
        self.journal.write("hard_stop" if ok else "hard_stop_failed", why=why, results=results)
        self.term.show(f"[HARD STOP] {why}: " + ", ".join(f"{k}={v}" for k, v in results.items()) + ("" if ok else "  NO STOP DELIVERED - use the physical e-stop"))
        return ok

    def close(self) -> None:
        if self.agent is not None:
            with contextlib.suppress(Exception):
                self.agent.close()
            self.agent = None

    # -- menus --------------------------------------------------------------
    def select_component(self, *, allow_cancel: bool) -> str | None:
        pick = prompt_component(self.term, list(self.donor.config.COMPONENT_SEQUENCE), current=self.component if allow_cancel else None)
        if pick is not None:
            self.journal.write("component_selected", component=pick, previous=self.component, reference=self._reference_binding(pick))
        return pick

    def gate(self) -> bool:
        """Only an empty Enter starts a trial; anything else is re-prompted and never dispatches."""
        while True:
            a = self.term.ask(f"[{self.component}] start={self.start.start_id} ({self.start.class_for(self.component)}). Inspect pose, gripper and scene.  Enter = start trial, q = quit: ")
            if a is None or a.lower() in ("q", "quit"):
                return False
            if a == "":
                return True
            self.term.show("invalid choice: press Enter to start or q to quit")

    def menu(self) -> str:
        while True:
            a = self.term.ask(f"\nSaved. Arm is at start {self.start.start_id}. Inspect pose, gripper and scene.  Enter = repeat {self.component}   2 = joystick new start (R34 finishes)   3 = change component (keep start)   0 = exit : ")
            if a is None:
                return "quit"
            if a == "":
                return "repeat"
            if a in ("2", "3"):
                return a
            if a == "0" or a.lower() in ("q", "quit"):
                return "quit"
            self.term.show("invalid choice: press Enter, 2, 3 or 0")

    def run(self) -> None:
        if self.component is None:
            raise RuntimeError("component must be selected before run()")
        need_gate = True
        while True:
            if need_gate and not self.gate():
                return
            self.run_trial()
            while True:
                choice = self.menu()
                self.journal.write("menu_choice", choice=choice)
                if choice == "quit":
                    return
                if choice == "repeat":
                    need_gate = False
                    break
                if choice == "2":
                    if self.reposition():
                        need_gate = True
                        break
                    continue  # refused: the arm is still at the current start; back to the menu
                pick = self.select_component(allow_cancel=True)
                if pick is None:
                    return
                self.component = pick
                need_gate = True
                break


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def make_writer(donor: types.SimpleNamespace, output_root: str, run_id: str) -> Any:
    class Writer(donor.writer.RolloutEvalWriter):
        def save_trial(self, *, action_trace=None, **kw):
            if action_trace is not None:  # a suppressed dispatch is not an executed action
                action_trace = [({**r, "type": "dispatch_suppressed"} if r.get("type") == "executed_action" and (r.get("extra") or {}).get("dispatch_suppressed") else r) for r in action_trace]
            return super().save_trial(action_trace=action_trace, **kw)

    return Writer(output_root, run_id)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m frontier_disassembly.experiment_a", description=__doc__ + "\nNOTE: stdout must not be piped in --live (single-key s/q need the TTY). Use the tele interpreter.", formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT), help="absolute run root OUTSIDE the donor/model trees (default: project data/experiment_a); the run lives in <root>/run_<run-id>/")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--resume", action="store_true", help="re-enter an existing run at the menu using its persisted session start")
    ap.add_argument("--sim", action="store_true", help="inert simulated transports; the donor modules are still the real ones")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--confirm-hardware", action="store_true")
    ap.add_argument("--authenticate-profile", action="store_true", help="ONE-TIME preparation: authenticate the camera-ready profile from the historical run metadata and write --profile-receipt; reads the historical trees, nothing else")
    ap.add_argument("--profile-receipt", default=str(DEFAULT_PROFILE_RECEIPT), help="pinned profile receipt; at runtime it is compared with the pinned constants only if present")
    ap.add_argument("--donor-root", default=str(DEFAULT_DONOR_ROOT))
    ap.add_argument("--audit", default=str(DEFAULT_AUDIT), help="used only by --authenticate-profile")
    ap.add_argument("--config-id", default="adhoc", help="board placement label recorded with every trial (not a train/test split)")
    ap.add_argument("--operator", default="operator")
    ap.add_argument("--reference", action="append", default=[], metavar="COMPONENT=PATH", help="optional evaluator-only G per component; recorded in the sidecar, never sent to the policy")
    ap.add_argument("--robot-host", default="127.0.0.1")
    ap.add_argument("--camera-host", default="127.0.0.1")
    ap.add_argument("--robot-port", type=int, default=6000)
    ap.add_argument("--obs-port", type=int, default=6002)
    ap.add_argument("--wrist-camera-port", type=int, default=5000)
    ap.add_argument("--base-camera-port", type=int, default=5001)
    ap.add_argument("--joint-execution-mode", choices=["paper", "coordinated"], default="paper",
                    help="donor OpenPI joint execution: paper (default; the camera-ready independent 0.05-rad per-joint clip) or "
                         "coordinated (explicit; tree 0.1-rad whole-vector rule per executed chunk). Independent of the model / --use-current-t3")
    ap.add_argument("--use-current-t3", action="store_true", help="use whatever OpenPI policy T3 currently serves: skip the terminal-heavy identity/checkpoint/norm pins and the identity prompt; the published metadata (or current_t3_unreported) is recorded. Transport, stop, settle, gripper and reset protections are unchanged")
    ap.add_argument("--policy-host", "--server-host", dest="server_host", default=None, help="terminal-heavy T3 host (REQUIRED for --live, no default)")
    ap.add_argument("--policy-port", "--server-port", dest="server_port", type=int, default=None, help="terminal-heavy T3 port (REQUIRED for --live, no default; 8010 is refused)")
    ap.add_argument("--settle-dq-rad", type=float, default=SETTLE_DEFAULTS["dq_threshold_rad"])
    ap.add_argument("--settle-timeout-s", type=float, default=SETTLE_DEFAULTS["timeout_s"])
    ap.add_argument("--reposition-timeout-s", type=float, default=300.0, help="halt with a full stop if R34 is not pressed in time")
    ap.add_argument("--sim-native-stop-after", type=int, default=2, help="--sim: policy query index at which the native STOP chunk appears (0 = never)")
    ap.add_argument("--sim-fast", action="store_true", help="--sim: skip control-loop sleeps")
    return ap


def _load_references(items: Sequence[str], components: Sequence[str]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for item in items:
        comp, _, path = item.partition("=")
        if comp not in components or not path:
            raise Refused(f"--reference must be COMPONENT=PATH with a known component, got {item!r}")
        raw = json.loads(Path(path).read_text())
        if raw.get("component") != comp:
            raise Refused(f"reference {path} belongs to component {raw.get('component')!r}, not {comp!r}; refusing a wrong-component G")
        out[comp] = {"path": str(Path(path).resolve()), "sha256": sha256_file(path), **{k: raw.get(k) for k in ("reference_id", "target_instance_id", "board_id")}}
    return out


def main(argv: Sequence[str] | None = None, **injected: Any) -> int:
    """``injected`` seams (tests): terminal, clock, sleep, donor, identity, joystick_factory, joystick_resolver, adapter_factory, stop_client_factory,
    typed_confirmations, sim_sink (dict filled with the sim objects), sim_overrides, calibration_wait_s."""
    args = build_parser().parse_args(argv)
    clock, sleep = injected.get("clock", time.time), injected.get("sleep", time.sleep)
    term = injected.get("terminal") or TerminalIO()
    session: ExperimentASession | None = None
    donor_root = Path(args.donor_root).resolve()
    donor = injected.get("donor")
    identity = injected.get("identity") or default_identity()
    prov: dict[str, Any] = {}
    code = EXIT_OK
    try:
        if args.sim == args.live and not args.authenticate_profile:
            raise Refused("choose exactly one of --sim / --live")
        if args.authenticate_profile:
            donor = donor or load_donor(donor_root)
            auth = authenticate_donor_entry(donor, args.audit, identity)
            diff = profile_diff(auth["runner_profile"])
            if diff["diff"]:
                raise Refused(f"pinned profile differs from the authenticated camera-ready profile: {diff['diff']}")
            write_json(Path(args.profile_receipt), {**auth, "schema": "experiment_a_profile_auth.v1", "pinned_profile": PINNED_PROFILE, "pinned_profile_diff": diff})
            print(json.dumps({"profile_receipt": str(args.profile_receipt), "entry": auth["entry"], "sources": [s["run_dir"] for s in auth["sources"]]}, indent=2))
            return EXIT_OK
        typed = bool(args.live or injected.get("typed_confirmations", False))
        if args.live and not args.confirm_hardware:
            raise Refused("live run requires --confirm-hardware")
        if args.live and not (term.is_tty() if hasattr(term, "is_tty") else False):
            raise Refused("live run requires an interactive TTY on stdin (single-key s/q); refusing before any connection")
        if args.live and (args.server_port is None or args.server_host is None):
            raise Refused("live run requires explicit --policy-host and --policy-port (no defaults; the probe config leaves the port unbound on purpose)")
        server_host, server_port = args.server_host or "127.0.0.1", int(args.server_port or 8000)
        if server_port in FORBIDDEN_POLICY_PORTS:
            raise Refused(f"policy port {server_port} is an unrelated server; refusing")
        out_root = Path(args.output_root)
        if not out_root.is_absolute():
            raise Refused("--output-root must be absolute")
        for prot in (donor_root, *PROTECTED_ROOTS):
            if prot == out_root.resolve() or prot in out_root.resolve().parents:
                raise Refused(f"--output-root must not be inside {prot}")
        home_joints, home_grip, home_sha = strict_home(donor_root)  # sha-pinned, absolute path, no fallback
        run_id = args.run_id or time.strftime("expA_%Y%m%d_%H%M%S", time.localtime(clock()))
        run_dir = out_root / (run_id if run_id.startswith("run_") else f"run_{run_id}")
        if run_dir.exists() and not args.resume:
            raise Refused(f"run dir exists, refusing overwrite (use --resume to re-enter): {run_dir}")
        if args.resume and not (run_dir / "experiment_a" / "session_start.json").is_file():
            raise Refused(f"--resume needs an existing run with a persisted start: {run_dir}")
        donor = donor or load_donor(donor_root)
        norm_aliases = {} if args.use_current_t3 else verify_norm_aliases(identity)
        receipt_path = Path(args.profile_receipt)
        receipt = json.loads(receipt_path.read_text()) if receipt_path.is_file() else None
        pdiff = profile_diff(receipt["runner_profile"] if receipt else None)
        if pdiff["diff"]:
            raise Refused(f"profile drift: pinned camera-ready profile differs from {receipt_path}: {pdiff['diff']}")
        prov = {"schema": "experiment_a_runtime_provenance.v1", "pinned_profile": PINNED_PROFILE, "profile_vs_receipt": pdiff, "profile_receipt": str(receipt_path) if receipt else None,
                "home_sha256": home_sha, "norm_aliases_sha256": norm_aliases, "donor_file_sha256": donor.files,
                "source_baseline": compare_source_baseline(donor, donor_root / "SOURCE_BASELINE.json"),
                "deviations": DEVIATIONS, "model_identity_mode": "use_current_t3_unpinned" if args.use_current_t3 else "terminal_heavy_pinned"}
        prov["joint_execution"] = joint_execution_label(donor, args.joint_execution_mode)
        if args.resume:  # legacy runs (no label) are paper; never mix modes inside one run, never rewrite its records
            check_resume_joint_execution(run_dir / "experiment_a" / "provenance.json", prov["joint_execution"])
        references = _load_references(args.reference, list(donor.config.COMPONENT_SEQUENCE))
        protected = {rel: h for rel, h in donor.files.items()}
        protected.update({f"norm:{p}": h for p, h in norm_aliases.items()})
        if args.use_current_t3:
            spec = donor.plan.ModelSpec(model_id="current_t3", checkpoint_path="current_t3_unreported", server_host=server_host, server_port=server_port, notes="experiment_a --use-current-t3: model not pinned; see served metadata", **PINNED_MODEL)
        else:
            spec = donor.plan.ModelSpec(model_id=identity.model_id, checkpoint_path=identity.checkpoint_path, server_host=server_host, server_port=server_port, notes="experiment_a pinned", **PINNED_MODEL)
        P_ = PINNED_PROFILE
        config = donor.runner.RolloutEvalConfig(
            server_host=server_host, model_type=spec.model_type, openpi_base=spec.openpi_base, unnorm_key=spec.unnorm_key, fps=P_["fps"], max_steps=P_["max_steps"],
            open_loop_horizon=P_["open_loop_horizon"], image_size=P_["image_size"], inference_obs_mode=P_["inference_obs_mode"], inference_obs_max_wait_ms=P_["inference_obs_max_wait_ms"],
            gripper_cap_enabled=P_["gripper_cap_enabled"], gripper_cap_value_norm=P_["gripper_cap_value_norm"], gripper_cap_components=tuple(P_["gripper_cap_components"]),
            disable_safety=P_["disable_safety"], binary_feedback=P_["binary_feedback"], **_config_mode_kwargs(donor, args.joint_execution_mode))
        cd = config.to_dict()
        if {k: v for k, v in cd.items() if k in P_} != {k: (list(P_[k]) if k == "gripper_cap_components" else P_[k]) for k in cd if k in P_}:
            raise Refused("RolloutEvalConfig drifted from the pinned camera-ready profile")
        # -- component first, before any runtime connection ----------------
        first = prompt_component(term, list(donor.config.COMPONENT_SEQUENCE))
        if first is None:
            return EXIT_OK
        # -- runtime (connections) ------------------------------------------
        settle_cfg = {**SETTLE_DEFAULTS, "dq_threshold_rad": args.settle_dq_rad, "timeout_s": args.settle_timeout_s}
        sink = injected.get("sim_sink")
        runner_sleep = None
        resolver = injected.get("joystick_resolver")
        if args.sim:
            ov = {"native_stop_after": args.sim_native_stop_after, **(injected.get("sim_overrides") or {})}
            start_q = ov.pop("start_q", None)
            robot = SimRobot(start_q if start_q is not None else [h + 0.3 for h in home_joints], int(ov.get("start_gripper", 120)), on_call=ov.pop("on_call", None))  # starts displaced: first reset really runs
            robot.drift_after_stop = float(ov.get("drift_after_stop", 0.0))
            obs_client = robot
            cameras = {"wrist": SimCamera(60), "base": SimCamera(120)}
            safety = donor.safety.SafetyMonitor()
            policy_log: list[Any] = []
            expected_meta = {"model_id": identity.model_id, "checkpoint_path": identity.checkpoint_path, "norm_sha256": identity.norm_sha256, "config": identity.openpi_config,
                             "action_horizon": 10, "decoded_action_dim": 7, "action_semantics": "absolute_joint_and_normalized_gripper"}
            metadata = {} if ov.get("metadata_absent") else {**expected_meta, **ov.get("metadata", {})}
            requests: list[SimPolicy] = []
            probes: list[SimPolicy] = []
            stop_clients: list[SimStopClient] = []

            def adapter_factory(adapter_args: Any) -> Any:
                nsa = ov.get("native_stop_after", 2)
                if isinstance(nsa, (list, tuple)):  # per-trial schedule (tests); the last entry repeats
                    nsa = nsa[min(len(requests), len(nsa) - 1)]
                pol = SimPolicy(metadata, native_stop_after=nsa, stop_run_len=ov.get("stop_run_len", 10), fail_at_query=ov.get("fail_at_query"), log=policy_log)
                (probes if getattr(adapter_args, "probe", False) else requests).append(pol)
                ad = object.__new__(donor.vla.OpenPIAdapter)  # donor class, no websocket
                ad.policy, ad.open_loop_horizon = pol, int(adapter_args.open_loop_horizon)
                if getattr(adapter_args, "joint_execution_mode", "paper") != "paper":
                    ad.joint_execution_mode = adapter_args.joint_execution_mode
                return ad

            def stop_client_factory() -> Any:
                c = SimStopClient(bool(ov.get("stop_client_fail")))
                stop_clients.append(c)
                return c

            if args.sim_fast or ov.get("fast"):
                runner_sleep = lambda s: None  # noqa: E731
            if sink is not None:
                sink.update(robot=robot, cameras=cameras, policy_log=policy_log, policies=requests, probe_policies=probes, fresh_clients=stop_clients)
            joystick_factory = injected.get("joystick_factory") or (lambda: (sink.setdefault("joysticks", []).append(SimJoystick(**(ov.get("joystick") or {}))) or sink["joysticks"][-1]) if sink is not None else SimJoystick(**(ov.get("joystick") or {})))
            stop_client_factory = injected.get("stop_client_factory") or stop_client_factory
        else:
            rn, cn = donor.robot_node.ZMQClientRobot, donor.camera_node.ZMQClientCamera
            robot = rn(port=args.robot_port, host=args.robot_host)
            obs_client = rn(port=args.obs_port, host=args.robot_host)
            cameras = {"wrist": cn(port=args.wrist_camera_port, host=args.camera_host, camera_name="wrist"), "base": cn(port=args.base_camera_port, host=args.camera_host, camera_name="base")}
            safety = donor.safety.SafetyMonitor()
            adapter_factory = injected.get("adapter_factory") or donor.run_inference.create_adapter
            default_map = str(donor_root / "configs" / "button_mapping.json")
            joystick_factory = injected.get("joystick_factory") or (lambda: donor.joystick.JoystickAgent(button_map_path=default_map))
            stop_client_factory = injected.get("stop_client_factory") or (lambda: rn(port=args.robot_port, host=args.robot_host))  # FRESH client: the old REQ socket may be broken
            resolver = resolver or (lambda: (donor.resolver.load_mapping(donor_root / "configs" / "joystick_mapping.json"), donor.resolver.resolve_left_right(donor_root / "configs" / "joystick_mapping.json")))
        if "runner_sleep" in injected:
            runner_sleep = injected["runner_sleep"]
        writer = make_writer(donor, str(out_root), run_id)
        progress = donor.plan.EvalProgressTracker(writer.progress_path())
        session = ExperimentASession(donor=donor, auth=prov, identity=identity, term=term, run_dir=writer.run_dir, writer=writer, progress=progress, config=config, spec=spec, robot=robot,
                                     obs_client=obs_client, cameras=cameras, safety=safety, adapter_factory=adapter_factory, joystick_factory=joystick_factory, references=references,
                                     config_id=args.config_id, operator=args.operator, settle_cfg=settle_cfg, clock=clock, sleep=sleep, runner_sleep=runner_sleep, live=bool(args.live),
                                     typed_confirmations=typed, stop_client_factory=stop_client_factory, joystick_resolver=resolver,
                                     calibration_wait_s=float(injected.get("calibration_wait_s", 3.5)), reposition_timeout_s=args.reposition_timeout_s,
                                     use_current_t3=bool(args.use_current_t3))
        session.component = first
        writer.save_models_registry([spec])
        session.establish_identity()  # before ANY motion
        if not args.resume:
            if typed:
                if not enter_or_cancel(term, "The arm will now move to the donor HOME (lift TCP +Z 0.10 m, then joint move). Clear the cell.\n  Enter = move to HOME   0 = cancel : "):
                    raise Refused("initial HOME move not confirmed; no motion")
            write_json(session.adir / "provenance.json", prov, exclusive=True)
            write_json(session.adir / "session_meta.json", {"schema": SCHEMA, "run_id": run_id, "mode": "sim" if args.sim else "live", "config_id": args.config_id, "runner_profile": config.to_dict(),
                                                            "first_component": first, "references": references, "protected_sha256_at_start": protected, "settle": settle_cfg,
                                                            "identity_basis": session.identity_basis, "policy": {"host": server_host, "port": server_port},
                                                            "joint_execution": prov["joint_execution"]}, exclusive=True)
            session.initialise_home(donor_root)
        else:
            session.resume_start()
        session.run()
        code = EXIT_OK
    except Refused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    except Halt as exc:
        code = EXIT_HALT
        if session is not None:
            session.halt_reason = str(exc)
            session.journal.write("halt", reason=str(exc), hard=isinstance(exc, HardAbort), phase=session.phase)
        print(f"HALTED (arm stopped, NO reset): {exc}", file=sys.stderr)
    except Exception as exc:  # noqa: BLE001 - never leave an unexpected fault unlogged or the arm unstopped
        if session is None:
            print(f"REFUSED (unexpected, before any motion): {exc!r}", file=sys.stderr)
            return EXIT_REFUSED
        code = EXIT_HALT
        if session.phase in HARD_STOP_PHASES:
            with contextlib.suppress(Exception):
                session._shim()._stop_after_model_rollout("manual_stop")  # noqa: SLF001 gentle donor stop
        session.halt_reason = f"unexpected fault: {exc!r}"
        with contextlib.suppress(Exception):
            session.journal.write("halt", reason=session.halt_reason, hard=False, phase=session.phase)
        print(f"HALTED (arm stopped, NO reset): {session.halt_reason}", file=sys.stderr)
    except KeyboardInterrupt:
        code = EXIT_HALT
        if session is not None:
            delivered = session._hard_stop("Ctrl+C") if session.phase in HARD_STOP_PHASES else None  # noqa: SLF001 motion phases only
            session.halt_reason = f"Ctrl+C: {_stop_words(delivered)}"
            session.journal.write("halt", reason=session.halt_reason, hard=delivered is not None, phase=session.phase)
        print(f"HALTED ({session.halt_reason if session is not None else 'Ctrl+C'}; NO reset)", file=sys.stderr)
    finally:
        if session is not None:
            session.close()
            for c in (session.robot, session.obs_client, *session.cameras.values()):
                with contextlib.suppress(Exception):
                    getattr(c, "close", lambda: None)()
    if session is not None:
        after = {rel: sha256_file(donor.root / rel) for rel in donor.files if (donor.root / rel).is_file()}
        after.update({f"norm:{p}": sha256_file(p) for p in norm_aliases})
        write_json(session.adir / "run_manifest.json", {"schema": SCHEMA, "exit_code": code, "halt_reason": session.halt_reason, "saved_trials": session.saved_trials, "identity_basis": session.identity_basis,
                                                        "current_start": session.start.to_dict() if session.start else None, "protected_sha256_unchanged": after == protected,
                                                        "protected_sha256_at_end": after, "provenance": prov})
        print(json.dumps({"run_dir": str(session.run_dir), "saved_trials": session.saved_trials, "halt_reason": session.halt_reason, "exit_code": code}, indent=2))
    return code


if __name__ == "__main__":
    sys.exit(main())

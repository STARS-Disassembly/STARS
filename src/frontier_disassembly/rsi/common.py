"""What the commands of this package share: the config, a kind's part of a library and the checks on a revision of it, the trial
records and the verdict of a pose, the replay results, the model options and the loop that asks until an answer passes its checks."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Sequence

from .. import frontier_approach as F
from .. import frontier_knowledge as K
from .. import golden_pose as GP
from ..experiment_a import REPO_ROOT

CONFIG = REPO_ROOT / "configs" / "rsi.example.json"
TEXTS = Path(__file__).resolve().parent / "texts"
ATTEMPTS = 3  # a request, then at most 2 more turns in the same thread after a rejected answer
DEPTH_TOL_MM = 2.5  # how near a recorded goal depth a length in a new sentence may not lie
SCENE_ARGS = ("anchor_z", "clearance_z")  # arguments of routines that are heights of a scene: left out of the cases sent to the model

_MOTION = re.compile(r"\b\d+(?:\.\d+)? ?mm (?:of )?(?:measured |vertical |pure |nearly pure |nearly vertical )*(?:fall|trim|stage|descent|lift|finish)\b"
                     r"|\b(?:fall|fell|trim|stage|staged|descent|descended) (?:of |by )?(?:about |roughly |~)?\d+(?:\.\d+)? ?mm\b", re.I)
_OUTCOME = re.compile(r"\b(?:remain\w*|label\w*|finish\w*|ended|stopped|went)\b", re.I)
_LENGTHS = re.compile(  # a number, a range or a list of numbers before one unit: "31 mm", "31 to 46 mm", "31, 36 and 46 mm"
    r"(?<![\w.])(\d+(?:\.\d+)?(?:(?:\s*,\s*(?:and\s+|or\s+)?|\s+and\s+|\s+or\s+|\s*(?:–|-|to)\s*)\d+(?:\.\d+)?)*)\s*(mm|cm|m)\b")
_UNIT_MM = {"mm": 1.0, "cm": 10.0, "m": 1000.0}


# ---------------------------------------------------------------------------
# options and files
# ---------------------------------------------------------------------------


def parser(doc: str) -> argparse.ArgumentParser:
    return argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)


def add_config(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", type=Path, default=CONFIG, help="the component kinds and the shared routines (default: configs/rsi.example.json)")


def config(path: Path, *kinds: str) -> dict[str, Any]:
    """The config; it must hold every one of ``kinds``."""
    cfg = load(path)
    missing = sorted(set(kinds) - set(cfg["kinds"]))
    if missing:
        raise SystemExit(f"{path} has no component kind {', '.join(missing)}")
    return cfg


def add_region(p: argparse.ArgumentParser) -> None:
    p.add_argument("--region", action="append", default=[], metavar="KIND=FILE",
                   help="judge every trial of this kind by the success region in FILE, in place of the one in its record")


def regions(given: list[str], kinds: Sequence[str]) -> dict[str, dict[str, Any]]:
    """The regions of --region by kind; each must be for one of ``kinds``."""
    out = {k: load(f) for k, f in (r.split("=", 1) for r in given)}
    other = sorted(set(out) - set(kinds))
    if other:
        raise SystemExit(f"--region is given for {', '.join(other)}, and the kind here is {' or '.join(kinds)}")
    return out


def add_model(p: argparse.ArgumentParser, timeout_s: float) -> None:
    p.add_argument("--model", default=F.DEFAULT_MODEL)
    p.add_argument("--effort", default=F.DEFAULT_EFFORT)
    p.add_argument("--fast", action="store_true", help="the fast service tier instead of the standard one")
    p.add_argument("--timeout", type=float, default=timeout_s, help="seconds to wait for one reply (default: %(default)s)")


def start_model(args: argparse.Namespace, folder: Path, open_model: Callable[..., Any]) -> Any:
    """The model's transport, as the approach program opens it. ``open_model`` is ``F.open_astra``; the tests pass a scripted model."""
    t = open_model(folder / f"astra_{int(time.time())}_{os.getpid()}", args.model, args.effort, service_tier=F.FAST_TIER if args.fast else None)
    t.timeout = args.timeout
    return t


def load(path: Path | str) -> Any:
    return json.loads(Path(path).read_text())


def store(path: Path, obj: Any) -> None:
    """Write a result file; an existing one is never overwritten."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        f.write(json.dumps(obj, indent=1) + "\n")


def refuse_answered(out: Path) -> None:
    """Stop when the request of the folder ``out`` has come to its end. One whose next reply never came can be started again."""
    last = load(out / "turns.json")[-1] if (out / "turns.json").exists() else None
    if last and not last["problems"]:
        raise SystemExit(f"{out} holds an answer already")
    if last and last["attempt"] == ATTEMPTS:
        raise SystemExit(f"{out} holds {ATTEMPTS} answers with problems; give a new folder")


def ask(t: Any, thread: str, text: str, images: Sequence[Path], schema: dict[str, Any], check: Callable[[dict[str, Any]], list[str]],
        rejected: Callable[[list[str], int], str], out: Path) -> dict[str, Any] | None:
    """Ask up to ATTEMPTS times in one thread: an answer with problems is sent back with them. Every turn is kept in ``out``/turns.json,
    after those of a start that was cut off. Returns the first answer without problems, or None."""
    turns: list[dict[str, Any]] = load(out / "turns.json") if (out / "turns.json").exists() else []
    for attempt in range(1, ATTEMPTS + 1):
        r = t.turn(thread, text, images, schema=schema)
        reply = json.loads(r["raw"])
        problems = check(reply)
        turns.append({"attempt": attempt, "text_sent": text, "images": [str(p) for p in images], "reply": reply, "problems": problems,
                      "elapsed_s": round(r["elapsed_s"], 1), "context_compactions": r.get("context_compactions")})
        (out / "turns.json").write_text(json.dumps(turns, indent=1) + "\n")
        print(f"attempt {attempt}: {r['elapsed_s']:.0f} s; problems: {problems or 'none'}", flush=True)
        if not problems:
            return reply
        text, images = rejected(problems, attempt + 1), []
    return None


def texts(name: str) -> dict[str, str]:
    """The blocks of texts/<name> ("== block ==" lines) by their names."""
    parts = re.split(r"^== (\w+) ==\n", (TEXTS / name).read_text(), flags=re.M)
    return dict(zip(parts[1::2], parts[2::2]))


def sha256(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def accepted(answer: Path) -> dict[str, Any]:
    """The turn of an answer folder's turns.json whose reply was accepted."""
    turn = load(answer / "turns.json")[-1]
    if turn["problems"]:
        raise SystemExit(f"{answer}: no answer was accepted")
    return turn


# ---------------------------------------------------------------------------
# a kind's part of a library
# ---------------------------------------------------------------------------


def section(notes: str, cfg: dict[str, Any], kind: str) -> tuple[int, int, int]:
    """(first, last, shared): the paragraphs of the kind's section, counted from 1, and the number of paragraphs before the first section
    of any kind. (0, 0, shared) while the library has no section for the kind: it can then only be added, with paragraph 0."""
    paras = F.note_paragraphs(notes)
    starts = {}
    for k, c in cfg["kinds"].items():
        at = [i for i, p in enumerate(paras, 1) if p.startswith(c["section"])]
        if at:
            starts[k] = at[0]
    shared = min(starts.values()) - 1 if starts else len(paras)
    if kind not in starts:
        return 0, 0, shared
    later = [s for s in starts.values() if s > starts[kind]]
    return starts[kind], (min(later) - 1 if later else len(paras)), shared


def owned(lib: dict[str, Any], cfg: dict[str, Any], kind: str) -> list[str]:
    """The names of the library's routines that belong to the kind."""
    return [s["name"] for s in lib["skills"] if s["name"] not in cfg["shared_skills"] and s["name"].startswith(tuple(cfg["kinds"][kind]["skills"]))]


def part(lib: dict[str, Any], cfg: dict[str, Any], kind: str) -> dict[str, Any]:
    """The kind's part of a library: its paragraphs and its routines."""
    lo, hi, _ = section(lib["notes"], cfg, kind)
    mine = owned(lib, cfg, kind)
    return {"paragraphs": F.note_paragraphs(lib["notes"])[lo - 1:hi] if lo else [], "skills": [s for s in lib["skills"] if s["name"] in mine]}


def scope_problems(lib: dict[str, Any], cfg: dict[str, Any], kind: str, reply: dict[str, Any]) -> list[str]:
    """What a reply changes outside the kind's part."""
    lo, hi, _ = section(lib["notes"], cfg, kind)
    names, mine, prefixes = [s["name"] for s in lib["skills"]], owned(lib, cfg, kind), cfg["kinds"][kind]["skills"]
    where = f"({lo} to {hi}; paragraph 0 is not used here)" if lo else "(it has none yet; paragraph 0 adds them)"
    out = [f"notes: paragraph {c['paragraph']} is outside this component's part {where}" for c in reply["notes"] if not lo <= c["paragraph"] <= hi]
    out += [f"skills: {s['name']} is not a skill of this component; add a skill with a new name instead" for s in reply["skills"]
            if s["name"] in names and s["name"] not in mine]
    out += [f"skills: the name of a new skill of this component begins with {' or '.join(prefixes)}: {s['name']}" for s in reply["skills"]
            if s["name"] not in names and not s["name"].startswith(tuple(prefixes))]
    out += [f"remove_skills: {n} is not a skill of this component" for n in reply["remove_skills"] if n not in mine]
    return out


def shifted(reply: dict[str, Any], by: int) -> dict[str, Any]:
    """A reply with its paragraph numbers moved by ``by``: for a library in which the kind's section begins so many paragraphs later."""
    return {**reply, "notes": [{**c, "paragraph": c["paragraph"] and c["paragraph"] + by} for c in reply["notes"]]}


def next_library(kdir: Path, base: dict[str, Any], new: dict[str, Any], model: str, effort: str, answers: list[dict[str, Any]]) -> dict[str, Any]:
    """A new knowledge directory with the base's file as it is and ``new`` (notes, skills) as the next version. ``answers``: the accepted
    replies it holds, in the order they were applied: {"component", "turns_sha256", "shift"}, from which audit_rebuild builds it again."""
    (kdir / "library").mkdir(parents=True)
    (kdir / "library" / Path(base["path"]).name).write_bytes(Path(base["path"]).read_bytes())
    origin = {k: base["library"]["source"][k] for k in ("operator_guidance", "manual_origin") if k in base["library"]["source"]}
    source = {**origin, "kind": "result", "feedback_origin": True, "model": model, "effort": effort,
              "consolidation": {"base_version": base["version"], "base_sha256": base["sha256"], "answers": answers}}
    return K.write_library(kdir, new["notes"], new["skills"], source, time.time())


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.;])\s+", text)]


def record_sentences(lib: dict[str, Any], cfg: dict[str, Any], kind: str) -> list[str]:
    """Sentences of the kind's section that tie an outcome to a past motion of the robot, by a pattern: a hint, not a proof."""
    return [s for p in part(lib, cfg, kind)["paragraphs"] for s in _sentences(p) if _MOTION.search(s) and _OUTCOME.search(s)]


def depth_sentences(lib: dict[str, Any], cfg: dict[str, Any], kind: str, depths_mm: Sequence[float]) -> list[str]:
    """Sentences of the kind's part that give a length within DEPTH_TOL_MM of one of ``depths_mm``: a hint, not a proof."""
    mine = part(lib, cfg, kind)
    texts = mine["paragraphs"] + [s["description"] for s in mine["skills"]] + [p["description"] for s in mine["skills"] for p in s["params"]]
    found: list[str] = []
    for s in (s for text in texts for s in _sentences(text)):
        lengths = [float(v) * _UNIT_MM[m.group(2)] for m in _LENGTHS.finditer(s) for v in re.findall(r"\d+(?:\.\d+)?", m.group(1))]
        if any(abs(v - d) <= DEPTH_TOL_MM for v in lengths for d in depths_mm) and s not in found:
            found.append(s)
    return found


# ---------------------------------------------------------------------------
# trial records, replay results and the verdict
# ---------------------------------------------------------------------------


def trial(folder: Path | str) -> dict[str, Any]:
    return load(Path(folder) / F.RECORD_NAME)


def views(folder: Path | str, step: dict[str, Any]) -> list[Path]:
    """The images one observation was sent with (side, wrist, wrist crop): beside the record, else at the recorded paths."""
    return [here if (here := Path(folder) / Path(p).name).is_file() else Path(p) for p in step["images_sent"]]


def told_z(rec: dict[str, Any]) -> float | None:
    """The clearance height the trial was told, in m; None when none had been taught."""
    return rec["clearance_told"]["told_z"] if rec.get("clearance_told") else rec["bounds_base_m"]["clearance_z"]


def goal_depth_mm(rec: dict[str, Any]) -> float:
    """How far the goal lay below the clearance height that the operator had taught."""
    taught = rec["clearance_told"]["taught_z"] if rec.get("clearance_told") else rec["bounds_base_m"]["clearance_z"]
    return round(1000 * (taught - rec["G_evaluator_only"]["tcp_pose"][2]), 1)


def judge(rec: dict[str, Any], pose: Sequence[float], region: dict[str, Any] | None = None) -> tuple[bool, dict[str, float]]:
    """(inside, error) of a pose against the trial's goal: inside its success region with the rotation within its limits, as the program
    judges a trial. ``region``: another region than the record's own."""
    err = GP.error_vs_golden(rec["G_evaluator_only"]["tcp_pose"], pose)
    lim = rec["rotation_limits_deg"]
    out = GP._position_out(region or rec["success_region"], GP.position_error(rec["component"], err), GP.REGION_TOL_MM)  # noqa: SLF001
    return not out and abs(err["yaw_deg"]) <= lim["yaw"] and err["tilt_deg"] <= lim["tilt"], err


def _aim(pose: Sequence[float], move: dict[str, Any]) -> list[float]:
    return [float(v) for v in F.move_target(pose, move["translation_m"], move["rotation_rotvec_rad"])]


def refused_aim(rec: dict[str, Any], row: dict[str, Any] | None = None) -> list[float] | None:
    """The pose that the last decision aimed at when the safety floor refused its move, else None: of the trial itself, or of ``row``,
    a replay of it."""
    rule = rec["bounds_base_m"]["floor_rule"]
    if row is not None:
        return _aim(row["final_tcp"], row["computed_moves"][len(row["moves"])]) if rule in (row["refused"] or "") else None
    last = rec["steps"][-1]
    if rule in (last.get("refused") or ""):
        return _aim(last["measured"]["tcp_pose"], last["reply"])
    moves = (last.get("skill") or {}).get("moves") or [{}]
    return _aim(moves[-1]["measured"]["tcp_pose"], moves[-1]["move"]) if rule in (moves[-1].get("refused") or "") else None


def verdict(rec: dict[str, Any], refused_descent_counts: bool, row: dict[str, Any] | None = None, region: dict[str, Any] | None = None) -> dict[str, Any]:
    """Where a trial ended, or where its replay ``row`` would end: {"inside", "by_refused_descent", "error", "refused_error"}. A replay with
    a refused move or a failed routine is not inside. With ``refused_descent_counts`` a last descent that the safety floor refused counts
    when the pose it aimed at is inside (``refused_error``: the error of that pose)."""
    inside, err = judge(rec, row["final_tcp"] if row else rec["final_measured"]["tcp_pose"], region)
    if row and (row["refused"] or row["skill_error"]):
        inside = False
    aim = refused_aim(rec, row)
    aim_inside, aim_err = judge(rec, aim, region) if aim else (False, None)
    by_aim = bool(refused_descent_counts and not inside and aim_inside)
    return {"inside": bool(inside or by_aim), "by_refused_descent": by_aim, "error": err, "refused_error": aim_err}


def replays(folder: Path | str) -> dict[str, dict[str, Any]]:
    """The results of a replay folder by trial folder."""
    return {r["trial_dir"]: r for r in map(load, sorted(Path(folder).glob("*__trial_*.json")))}


def decided(reply: dict[str, Any]) -> dict[str, Any]:
    """A decision as a case of a request shows it."""
    d = {"decision": reply["decision"]}
    if reply["decision"] == "SKILL":
        d.update(skill=reply["skill_name"], args={a["name"]: a["value"] for a in reply["skill_args"] or [] if a["name"] not in SCENE_ARGS})
    elif reply["decision"] == "MOVE":
        d.update(translation_m=reply["translation_m"], rotation_rotvec_rad=reply["rotation_rotvec_rad"])
    return {**d, "reason_given": reply["reason"]}


def xyz(err: dict[str, float], digits: int = 2) -> dict[str, float]:
    return {a: round(err[f"d{a}_mm"], digits) for a in "xyz"}


def test_row(rec: dict[str, Any], row: dict[str, Any], refused_descent_counts: bool, region: dict[str, Any] | None = None) -> dict[str, Any]:
    """A replay as a case of a request shows it: {"third_decision": what was decided, planned and where it would end}."""
    v, t = verdict(rec, refused_descent_counts, row, region), decided(row["reply"])
    if row["computed_moves"] and row["computed_moves"][0]["translation_m"]:  # a MOVE may come without numbers: it is refused
        t["planned_down_mm"] = round(-1000 * sum(m["translation_m"][2] for m in row["computed_moves"]), 1)
    t["refused"] = bool(row["refused"])
    if row["skill_error"]:
        t["skill_call_failed"] = row["skill_error"]
    t.update(error_mm="not given: refused" if row["refused"] else xyz(v["error"]), inside=v["inside"])
    if v["refused_error"]:
        t["refused_target_error_mm"] = xyz(v["refused_error"])
    if v["by_refused_descent"]:
        t["inside_by"] = "the refused descent's target"
    return {f"{F.ORDINALS[len(rec['steps']) - 1]}_decision": t}


def group_word(group: str) -> str:
    """A group's mark in a request: NEW, EARLIER 1, ..."""
    return group.replace("_", " ").upper()


def case_names(cases: dict[str, Any]) -> dict[str, str]:
    """The names of the shown trials in a request, by trial folder: s1_01, s1_02, ..."""
    return {t["dir"]: f"{s['id']}_{i:02d}" for s in cases["sessions"] for i, t in enumerate((t for t in s["trials"] if t["split"] == "shown"), 1)}


def trials_of(cases: dict[str, Any], split: str | None = None) -> list[str]:
    """The trial folders of a case file, session by session: all, or those of one ``split``."""
    return [t["dir"] for s in cases["sessions"] for t in s["trials"] if split in (None, t["split"])]


def library(kdir: Path | str) -> dict[str, Any]:
    cur = K.current_library(Path(kdir))
    if cur is None:
        raise SystemExit(f"no library in {kdir} (expected {kdir}/library/vNNN.json)")
    return cur

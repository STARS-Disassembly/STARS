"""Replay of recorded trials at their last decision with a library: a new Astra decides from the recorded views and robot state, and the
pose it would reach is compared with the taught goal. Nothing moves; no robot and no camera is contacted.

usage: python -m frontier_disassembly.rsi.replay KDIR CASES.json OUT_DIR [--split shown|held_out] [--workers N] [--dry]

One trial is one turn of a fresh thread. The model gets the trial's opening text with the library of KDIR in the place of the recorded one
and with no lessons, then every recorded observation in order with the decision that was carried out after it, and the images of each. The
lessons that online practice stores beside a library (KDIR/experience.jsonl) are not sent: only the library is tested. The model is asked
for the decision at the last observation. The recorded error is never in the text; the goal is read only after the reply came, to judge
it. The reply goes through the program's own rules (the routine's run, the checks of a move within the trial's recorded bounds): each
move is taken as carried out exactly, a refused move ends the call where the arm stands, and a routine that fails moves nothing.

Writes OUT_DIR/<run>__<config>__<kind>__<trial>.json per trial and one line per thread to OUT_DIR/served.jsonl. A trial whose result
file exists is not asked again, so a second start asks only what is missing; a folder holds the results of one library. --dry asks
nothing: it writes the text of the first trial to OUT_DIR/dry_text.txt."""
from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
from pathlib import Path
from typing import Any, Callable

from . import common as C

F, K = C.F, C.K
REPLAY_NOTE = (
    "RECORDED TRIAL, REPLAYED AT ITS LAST DECISION (offline; nothing moves). This trial ran on the robot earlier. Below is everything you "
    "were given in it, in order and unchanged: each observation and, after it, the decision that was then carried out (what that decision "
    "did is in the next observation's previous_move). The earlier decisions stand as they are; they may have been made with an earlier "
    "version of the library. The last observation is where the trial is now: reply with the decision for it, exactly as you would on the "
    "robot, using the LIBRARY above. IMAGES: three per observation, in the order its text states; the observations follow each other in "
    "order (images 1 to 3 belong to the first observation, 4 to 6 to the second, and so on).")
BOUNDS = ("floor_z", "ceiling_z", "home_xy", "home_tcp", "floor_rule", "floor_allows_up", "volume")  # what F.check_move takes of a record's bounds


def case_text(folder: Path, rec: dict[str, Any], lib: dict[str, Any]) -> tuple[str, list[Path], dict[str, Any]]:
    """(text, images, output schema) of the one turn."""
    recorded, steps = "\n".join(rec["preamble"]), rec["steps"]
    given = {"LIBRARY (version": F.LIBRARY_GIVEN.format(version=lib["version"], library=F.library_text(lib["library"])), "LESSONS:": F.NO_LESSONS}
    parts = [next((new for mark, new in given.items() if line.startswith(mark)), line) for line in rec["preamble"]] + [REPLAY_NOTE]
    for k, s in enumerate(steps):
        parts.append(s["text_sent"][len(recorded) + 1:] if k == 0 else s["text_sent"])
        if k < len(steps) - 1:
            parts.append(f"DECISION CARRIED OUT AFTER {s['observation_id']}: {json.dumps(s['reply'])}")
    parts.append(f"You are at {steps[-1]['observation_id']}, the last observation above. Reply with your decision for it.")
    schema = F._decision_schema(tuple(steps[-1]["decisions_offered"]), then_done=True)  # noqa: SLF001
    return "\n".join(parts), [p for s in steps for p in C.views(folder, s)], schema


def moves_left(rec: dict[str, Any]) -> int:
    """The budget the last decision still had."""
    return rec["budget"] - sum(len(s["skill"]["moves"]) if s.get("skill") else 1 for s in rec["steps"][:-1])


def outcome(rec: dict[str, Any], reply: dict[str, Any], skills: list[dict[str, Any]]) -> dict[str, Any]:
    """Where the reply would end: {"computed_moves", "moves": those the controller would carry out, "refused", "skill_error", "final_tcp"}."""
    tcp = [float(v) for v in rec["steps"][-1]["measured"]["tcp_pose"]]
    bounds = {k: v for k, v in rec["bounds_base_m"].items() if k in BOUNDS}
    out: dict[str, Any] = {"computed_moves": [], "moves": [], "refused": None, "skill_error": None, "final_tcp": tcp}
    if reply["decision"] == "MOVE":
        out["computed_moves"] = [{k: reply[k] for k in ("translation_m", "rotation_rotvec_rad")}]
    elif reply["decision"] == "SKILL":
        try:
            skill = next((s for s in skills if s["name"] == reply["skill_name"]), None)
            if skill is None:
                raise K.SkillError(F.SKILL_UNKNOWN.format(name=reply["skill_name"]))
            computed = K.run_skill(skill, tcp, {a["name"]: a["value"] for a in reply["skill_args"]})
        except Exception as exc:  # noqa: BLE001 - as in a trial: whatever the call raises, it fails before any move
            return {**out, "skill_error": str(exc) if isinstance(exc, K.SkillError) else repr(exc)}
        out["computed_moves"] = computed[: min(reply["skill_max_moves"] or len(computed), moves_left(rec))]
    for i, mv in enumerate(out["computed_moves"]):
        target, why = F.check_move(mv, out["final_tcp"], **bounds)
        if why:
            out["refused"] = F.SKILL_MOVE_REFUSED.format(index=i + 1, why=why) if reply["decision"] == "SKILL" else why
            break
        out["moves"].append(mv)
        out["final_tcp"] = [float(v) for v in target]
    return out


def result_name(folder: Path) -> str:
    run, _, config, kind, name = folder.parts[-5:]
    return f"{run}__{config}__{kind}__{name}"


def replay(folders: list[Path], args: argparse.Namespace, lib: dict[str, Any], refused_descent_counts: bool, open_model: Callable[..., Any]) -> None:
    """Ask for the trials in ``folders``, one after the other, and store each result."""
    t = C.start_model(args, args.out_dir, open_model)
    try:
        for folder in folders:
            rec, name = C.trial(folder), result_name(folder)
            text, images, schema = case_text(folder, rec, lib)
            try:
                th = t.new_thread(f"replay_{name}", rec["instructions"])
                with (args.out_dir / "served.jsonl").open("a") as f:
                    f.write(json.dumps({"episode": name, "asked": args.model, "served": th["served"]}) + "\n")
                r = t.turn(th["thread_id"], text, images, schema=schema)
                reply = json.loads(r["raw"])
                end = outcome(rec, reply, lib["library"]["skills"])
            except Exception as exc:  # noqa: BLE001 - one failed trial does not end the pass: it has no result file and is asked again at the next start
                print(f"{name}: FAILED {exc!r}"[:300], flush=True)
                if not t.alive():
                    raise
                continue
            row = {"trial_dir": str(folder), "component": rec["component"], "kdir": str(args.kdir.absolute()),
                   "library_version": lib["version"], "library_sha256": lib["sha256"],
                   "model": args.model, "effort": args.effort, "service_tier": "fast" if args.fast else "standard", "reply": reply, **end,
                   "elapsed_s": round(r["elapsed_s"], 1), "context_compactions": r.get("context_compactions")}
            v = C.verdict(rec, refused_descent_counts, row)
            C.store(args.out_dir / f"{name}.json", {**row, "error": v["error"], "inside": v["inside"]})
            e = C.xyz(v["error"], 1)
            print(f"{name}: {'inside' if v['inside'] else 'outside'}, error x {e['x']:+.1f} y {e['y']:+.1f} z {e['z']:+.1f} mm, "
                  f"{reply['decision']} {reply['skill_name'] or ''} {end['refused'] or end['skill_error'] or ''}".rstrip(), flush=True)
    finally:
        t.close()


def main(argv: list[str] | None = None, open_model: Callable[..., Any] = F.open_astra) -> None:
    p = C.parser(__doc__)
    p.add_argument("kdir", type=Path)
    p.add_argument("cases", type=Path)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--split", choices=("shown", "held_out"), help="only these trials (default: all)")
    p.add_argument("--workers", type=int, default=1, help="processes that ask side by side (default: 1)")
    p.add_argument("--dry", action="store_true")
    C.add_config(p)
    C.add_model(p, 900.0)
    a = p.parse_args(argv)
    cases, lib = C.load(a.cases), C.library(a.kdir)
    counts_refused = C.config(a.config, cases["kind"])["kinds"][cases["kind"]]["refused_descent_counts"]
    other = sorted({r["library_version"] for r in C.replays(a.out_dir).values() if r["library_sha256"] != lib["sha256"]})
    if other:
        raise SystemExit(f"{a.out_dir} holds replays with another library (v{other[0]:03d}) than v{lib['version']:03d} of {a.kdir}; give a new folder")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    trials = [Path(d) for d in C.trials_of(cases, a.split)]
    todo = [d for d in trials if not (a.out_dir / f"{result_name(d)}.json").exists()]
    print(f"{len(todo)} of {len(trials)} trials to ask, library v{lib['version']:03d} of {a.kdir}", flush=True)
    if a.dry:
        text, images, _ = case_text(trials[0], C.trial(trials[0]), lib)
        (a.out_dir / "dry_text.txt").write_text(text)
        print(f"{a.out_dir / 'dry_text.txt'}: {len(text)} characters, {len(images)} images; nothing was asked")
        return
    if a.workers == 1 and todo:
        replay(todo, a, lib, counts_refused, open_model)
    elif todo:  # processes, not threads: a routine runs under a timer that works only in a main thread
        workers = [multiprocessing.Process(target=replay, args=(todo[i::a.workers], a, lib, counts_refused, open_model))
                   for i in range(min(a.workers, len(todo)))]
        for w in workers:
            w.start()
        for w in workers:
            w.join()
    missing = [d for d in trials if not (a.out_dir / f"{result_name(d)}.json").exists()]
    if missing:
        sys.exit(f"{len(missing)} of {len(trials)} trials have no result; start the command again to ask for them")


if __name__ == "__main__":
    main()

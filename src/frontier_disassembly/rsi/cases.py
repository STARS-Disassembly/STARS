"""The case file of an offline update: which recorded trials of one component kind it uses, in sessions, and which of them are held out.

usage: python -m frontier_disassembly.rsi.cases KIND OUT.json --new RUN[:FIRST-LAST] ... [--earlier CASES.json ...]

A session is one taught goal with one frozen library; the trials of an online practice, whose library changes from trial to trial, form
one session per taught goal (library_version null). In a session, in time order, every third trial is held out: it is replayed, but no
request shows it to the model. --new RUN is the folder of a run of frontier_approach, with FIRST-LAST only these trial numbers.
--earlier takes over the sessions of the case file of the update before, with their split unchanged: a trial once held out stays held
out. Every group of an earlier file stays a group of its own (earlier_1, earlier_2, ...), and its new trials become the last of them.

A trial that did not end by its own decisions (a fault, a stop by the operator), that has no taught goal, no library, no clearance height
or no limit on decisions, that used fewer decisions than its limit, or that ended tilted against the goal by more than MAX_TILT_DEG is
left out, with the reason. When no new trial is left, no case file is written. The ``note`` of a session is empty; what a person writes
there (another board, another part) goes into the request of the update."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable

from . import common as C

HOLD_OUT_EVERY = 3
MAX_TILT_DEG = 3.0
ENDED = ("done", "defer", "decision_limit", "budget_exhausted")  # the outcomes of a trial that ended by its own decisions


def no_trial(rec: dict[str, Any]) -> str | None:
    """Why a record is no trial of a library: an exploration, a fault or a stop by the operator, no taught goal; else None."""
    if rec["kind"] != "trial":
        return rec["kind"]
    if rec["outcome"] not in ENDED:
        return rec["outcome"]
    return None if "final_vs_G" in rec else "no taught goal"


def why_left_out(rec: dict[str, Any]) -> str | None:
    """Why an offline update does not use a trial, else None."""
    why, limit, n = no_trial(rec), rec["information"].get("decision_limit"), len(rec["steps"])
    if why:
        return why
    if rec["information"]["library_version"] is None:
        return "no library"
    if C.told_z(rec) is None:
        return "no clearance height"
    if not limit:
        return "no limit on decisions"
    if n < limit:
        return f"{n} of {limit} decisions"
    tilt = rec["final_vs_G"]["tilt_deg"]
    return f"tilted by {tilt:.1f} degrees" if tilt > MAX_TILT_DEG else None


def new_sessions(kind: str, runs: list[str],
                 why_not: Callable[[dict[str, Any]], str | None] = why_left_out) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """(sessions, left_out) of the kind's trials in ``runs`` ("RUN" or "RUN:FIRST-LAST"); ``why_not`` names the reason to leave one out."""
    by: dict[tuple, list[tuple[float, str]]] = {}
    goals: dict[tuple, str] = {}
    left_out = []
    for run in runs:
        folder, first, last = re.fullmatch(r"(.+?)(?::(\d+)-(\d+))?", run).groups()
        for path in sorted(Path(folder).absolute().glob(f"astra/*/{kind}/trial_*/{C.F.RECORD_NAME}")):
            if first and not int(first) <= int(path.parent.name[len("trial_"):]) <= int(last):
                continue
            rec = C.load(path)
            why = why_not(rec)
            if why:
                left_out.append({"dir": str(path.parent), "reason": why})
                continue
            goal, info = rec["G_evaluator_only"], rec["information"]
            key = (goal["measured_at"], info["library_version"] if info["frozen"] else None)
            goals[key] = goal["id"]
            by.setdefault(key, []).append((rec["start_measured"]["measured_at"], str(path.parent)))
    sessions = []
    for key in sorted(by, key=lambda k: min(by[k])):
        trials = [{"dir": d, "split": "held_out" if i % HOLD_OUT_EVERY == HOLD_OUT_EVERY - 1 else "shown"} for i, (_, d) in enumerate(sorted(by[key]))]
        sessions.append({"group": "new", "library_version": key[1], "goal_id": goals[key], "goal_measured_at": key[0], "note": "", "trials": trials})
    return sessions, left_out


def case_file(kind: str, new: list[str], earlier: list[Path]) -> dict[str, Any]:
    sessions, groups = [], 0
    for path in earlier:
        old = C.load(path)
        if old["kind"] != kind:
            raise SystemExit(f"{path} is a case file of the {old['kind']}, not of the {kind}")
        names = list(dict.fromkeys(s["group"] for s in old["sessions"]))
        sessions += [{**s, "group": f"earlier_{groups + 1 + names.index(s['group'])}"} for s in old["sessions"]]
        groups += len(names)
    fresh, left_out = new_sessions(kind, new)
    if not fresh:
        why = f"{len(left_out)} left out ({', '.join(sorted({t['reason'] for t in left_out}))})" if left_out else "no record found"
        raise SystemExit(f"no new trial of the {kind} in {', '.join(new)}: {why}")
    sessions = [{"id": f"s{i}", **{k: v for k, v in s.items() if k != "id"}} for i, s in enumerate(sessions + fresh, 1)]
    out = {"kind": kind, "sessions": sessions, "left_out": left_out}
    dirs = C.trials_of(out)
    twice = sorted({d for d in dirs if dirs.count(d) > 1})
    if twice:
        raise SystemExit(f"{len(twice)} trials are given twice, so their split is not settled; the first: {twice[0]}")
    return out


def main(argv: list[str] | None = None) -> None:
    p = C.parser(__doc__)
    p.add_argument("kind")
    p.add_argument("out", type=Path)
    p.add_argument("--new", nargs="+", required=True, metavar="RUN[:FIRST-LAST]")
    p.add_argument("--earlier", nargs="+", type=Path, default=[], metavar="CASES.json")
    a = p.parse_args(argv)
    cases = case_file(a.kind, a.new, a.earlier)
    C.store(a.out, cases)
    for s in cases["sessions"]:
        lib = "libraries of the practice" if s["library_version"] is None else f"library v{s['library_version']:03d}"
        shown = sum(t["split"] == "shown" for t in s["trials"])
        print(f"{s['id']} {s['group']}: goal {s['goal_id']}, {lib}, {len(s['trials'])} trials, {shown} shown, {len(s['trials']) - shown} held out")
    left = [f"{Path(t['dir']).name} ({t['reason']})" for t in cases["left_out"]]
    print(f"{len(left)} trials left out{': ' if left else ''}{', '.join(left)}")


if __name__ == "__main__":
    main()

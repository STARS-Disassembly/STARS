"""For the auditor: is every word of a library the model's? Each version is built again from the recorded replies, and every paragraph and
routine of the newest version is looked up in them.

usage: python -m frontier_disassembly.rsi.audit_rebuild KDIR ... --answers ANSWER_DIR ... [--runs RUN ...]

A version of an offline update (`revise`, `assemble`) is built from its base and the accepted replies of the answer folders, a version of
an online practice from the version its episode was given and the reply in that trial's record under RUN. A base is found by its hash in
any KDIR given. For every version of every KDIR it prints "equal", what differs, or which file is not among the given ones. The exit code
is 1 when a version is not equal, or when a paragraph or a routine of a newest version stands in no reply."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from . import common as C

F = C.F


def apply(base: dict[str, Any] | None, reply: dict[str, Any]) -> dict[str, Any]:
    """A reply in either form: a whole library (notes is a text) or the changes to ``base``."""
    if isinstance(reply["notes"], str):
        return {"notes": reply["notes"], "skills": reply["skills"]}
    new, problems = F.apply_library_changes(base, reply)
    if problems:
        raise ValueError("; ".join(problems))
    return new


def episode(source: dict[str, Any], runs: list[Path]) -> tuple[Path, dict[str, Any], dict[str, Any]] | None:
    """(trial folder, the accepted library reply, the record's information on the version it was given) of a version of an online practice."""
    for run in runs:
        if run.name in (source["run_id"], f"run_{source['run_id']}"):
            _, _, config, kind, number = source["eval_trial_id"].rsplit("__", 4)
            folder = run / "astra" / config / kind / f"trial_{number}"
            rec, post = C.trial(folder), C.load(folder / "frontier_post_trial.json")
            turns = [t for s in rec["steps"] for t in s.get("library_turns", [])] + [t for t in post["turns"] if t["kind"] == "library"]
            return folder, [t["reply"] for t in turns if not t["problems"]][-1], rec["information"]
    return None


def rebuild(lib: dict[str, Any], by_sha: dict[str, dict[str, Any]], answers: dict[str, Path], runs: list[Path],
            replies: list[tuple[str, dict[str, Any]]]) -> str:
    """"equal ...", or why the version is not shown to be the model's. Adds the replies it is built from to ``replies``."""
    source = lib["source"]
    if "answers" in source.get("consolidation", {}):
        c = source["consolidation"]
        new, where = by_sha.get(c["base_sha256"]), []
        if new is None:
            return f"its base v{c['base_version']:03d} is not in a given KDIR"
        for a in c["answers"]:
            if a["turns_sha256"] not in answers:
                return f"the answer for {a['component']} is not among --answers"
            folder = answers[a["turns_sha256"]]
            new = apply(new, C.shifted(C.accepted(folder)["reply"], a["shift"]))
            where.append(str(folder))
    elif "eval_trial_id" in source:
        found = episode(source, runs)
        if found is None:
            return f"its trial {source['eval_trial_id']} is not under --runs"
        folder, reply, info = found
        replies.append((str(folder), reply))
        given = by_sha.get(info["library_sha256"])
        if not isinstance(reply["notes"], str) and given is None:
            return f"its base v{info['library_version']:03d} is not in a given KDIR"
        new, where = apply(given, reply), [str(folder)]
    else:
        return f"its source names no reply ({source['kind']})"
    return f"equal: base and {', '.join(where)}" if C.K.same_library(new, lib) else f"DIFFERS from its base and {', '.join(where)}"


def main(argv: list[str] | None = None) -> None:
    p = C.parser(__doc__)
    p.add_argument("kdirs", type=Path, nargs="+", metavar="KDIR")
    p.add_argument("--answers", type=Path, nargs="+", default=[], metavar="ANSWER_DIR")
    p.add_argument("--runs", type=Path, nargs="+", default=[], metavar="RUN")
    a = p.parse_args(argv)
    answers = {C.sha256(d / "turns.json"): d for d in a.answers}
    replies = [(str(d), C.accepted(d)["reply"]) for d in a.answers]
    files = {kdir: sorted((kdir / "library").glob("v[0-9]*.json")) for kdir in a.kdirs}
    empty = [str(kdir) for kdir, fs in files.items() if not fs]
    if empty:
        raise SystemExit(f"NOTHING CHECKED: no library in {', '.join(empty)} (expected KDIR/library/vNNN.json)")
    by_sha = {C.sha256(f): C.load(f) for fs in files.values() for f in fs}
    bad, newest = [], {}
    for kdir, fs in files.items():
        for lib in map(C.load, fs):
            said = rebuild(lib, by_sha, answers, a.runs, replies)
            print(f"{kdir} v{lib['version']:03d}: {said}")
            if not said.startswith("equal"):
                bad.append(f"{kdir} v{lib['version']:03d}")
        newest[kdir] = lib
    pieces = []
    for where, r in replies:
        texts = [r["notes"]] if isinstance(r["notes"], str) else [c["text"] for c in r["notes"]]
        pieces.append((where, {q for text in texts for q in F.note_paragraphs(text)}, r["skills"]))
    for kdir, lib in newest.items():
        print(f"\n{kdir} v{lib['version']:03d}: the reply that holds each paragraph and routine")
        for i, para in enumerate(F.note_paragraphs(lib["notes"]), 1):
            hit = next((where for where, paras, _ in pieces if para in paras), None)
            print(f"  [{i}] {hit or 'NO REPLY'}: {para[:60]}")
            bad += [] if hit else [f"{kdir} paragraph {i}"]
        for s in lib["skills"]:
            hit = next((where for where, _, skills in pieces if s in skills), None)
            print(f"  {s['name']}: {hit or 'NO REPLY'}")
            bad += [] if hit else [f"{kdir} routine {s['name']}"]
    print(f"\n{len(bad)} without a reply or not equal: {json.dumps(bad)}" if bad else "\nevery version, paragraph and routine is of a recorded reply")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

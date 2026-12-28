"""The keep rule: the replays of a revision against the replays of the library it was made from, trial by trial.

usage: python -m frontier_disassembly.rsi.keep CASES.json BASE_REPLAYS ANSWER_REPLAYS [--region KIND=FILE] [--out keep.json] [--finding FILE]

A revision is kept only if its replays are no worse on the earlier trials and better on the new ones, including the third of the trials
held out from every offline update: inside the success region more often over all new trials and over their held-out third, and no less
often in every earlier group, on its own, over all its trials and over its held-out third. Every trial is judged by the region in its
own record, or, with --region, by the one in FILE. A replay with a refused move is not inside; for a kind whose config says
refused_descent_counts, a last descent that the safety floor refused counts when the pose it aimed at is inside. While a result file is
missing there is no count and no verdict.

--out writes the counts, the verdict, the region given, the two libraries and every trial's result; `assemble` asks for this file.
--finding writes, for an answer that is not kept, the text for a second request (`revise --finding FILE`): how the shown trials fared,
session by session, those that the answer lost, and what it wrote. Nothing of a held-out trial is in it, and it is written only when the
shown trials alone fail the rule: otherwise the text itself would tell that the held-out ones did."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from . import common as C

RULE = {"new": "more", "earlier": "no fewer"}  # asked of all trials of a group and of its held-out third


def keep(counts: dict[str, dict[str, tuple[int, int, int]]], parts: tuple[str, ...] = ("all", "held_out")) -> tuple[bool, list[str]]:
    """counts[group][part] = (inside with the base, inside with the answer, n); part: all, shown, held_out. Every group but "new" is an
    earlier one and must hold on its own. ``parts``: those that must meet the rule. Returns (kept, [what failed])."""
    failed = [] if "new" in counts else ["no new trial"]
    for group, of in counts.items():
        want = RULE["new" if group == "new" else "earlier"]
        for part in parts:
            base, answer, n = of[part]
            if not (answer > base if want == "more" else answer >= base):
                failed.append(f"{group}, {part}: {base} -> {answer} of {n}, {want} asked")
    return not failed, failed


def library_of(rows: list[dict[str, Any]], folder: Path) -> dict[str, Any]:
    libs = {(r["library_version"], r["library_sha256"]) for r in rows}
    if len(libs) > 1:
        raise SystemExit(f"{folder} holds replays of {len(libs)} libraries")
    version, sha = libs.pop()
    return {"version": version, "sha256": sha}


def count(trials: list[dict[str, Any]], by: str) -> dict[str, dict[str, tuple[int, int, int]]]:
    """{value of ``by`` (group or session): {all, shown, held_out: (base, answer, n)}}."""
    out: dict[str, dict[str, list[int]]] = defaultdict(lambda: {p: [0, 0, 0] for p in ("all", "shown", "held_out")})
    for t in trials:
        for p in ("all", t["split"]):
            for i, add in enumerate((t["base"], t["answer"], 1)):
                out[t[by]][p][i] += add
    return {k: {p: tuple(c) for p, c in parts.items()} for k, parts in out.items()}


def finding(cases: dict[str, Any], trials: list[dict[str, Any]], base: dict[str, Any], answer: dict[str, Any], refused_descent_counts: bool,
            region: dict[str, Any] | None) -> str:
    """The text for a second request, from the shown trials only."""
    names, version = C.case_names(cases), next(iter(base.values()))["library_version"]
    group_of = {s["id"]: C.group_word(s["group"]) for s in cases["sessions"]}
    line = "{0} -> {1} of {2}".format
    lost = []
    for t in trials:
        if t["split"] == "shown" and t["base"] and not t["answer"]:
            rec = C.trial(t["dir"])
            lost.append({"case": names[t["dir"]], "session": t["session"],
                         f"test_v{version:03d}": C.test_row(rec, base[t["dir"]], refused_descent_counts, region),
                         "test_earlier_answer": C.test_row(rec, answer[t["dir"]], refused_descent_counts, region)})
    reply, t = C.accepted(Path(next(iter(answer.values()))["kdir"]).parent)["reply"], C.texts("revise.txt")
    hold = t["finding_earlier"].format(base=version).strip() + " " if any(s["group"] != "new" for s in cases["sessions"]) else ""
    return t["finding"].format(
        base=version, n=len(lost), hold=hold, find=t["finding_lost"].strip() + " " if lost else "", lost="\n".join(json.dumps(x) for x in lost) or "none",
        sessions="\n".join(f"- {s} ({group_of[s]}): {line(*c['shown'])}" for s, c in count(trials, "session").items() if c["shown"][2]),
        groups=" ".join(f"The {C.group_word(g)} sessions together: {line(*c['shown'])}." for g, c in count(trials, "group").items() if c["shown"][2]),
        paragraphs=json.dumps(reply["notes"]), skills=json.dumps(reply["skills"]), removed=json.dumps(reply["remove_skills"]))


def main(argv: list[str] | None = None) -> None:
    p = C.parser(__doc__)
    p.add_argument("cases", type=Path)
    p.add_argument("base_replays", type=Path)
    p.add_argument("answer_replays", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--finding", type=Path)
    C.add_region(p)
    C.add_config(p)
    a = p.parse_args(argv)
    cases, base, answer = C.load(a.cases), C.replays(a.base_replays), C.replays(a.answer_replays)
    kind, dirs = cases["kind"], C.trials_of(cases)
    counts_refused, region = C.config(a.config, kind)["kinds"][kind]["refused_descent_counts"], C.regions(a.region, [kind]).get(kind)
    missing = [(folder, d) for folder, rows in ((a.base_replays, base), (a.answer_replays, answer)) for d in dirs if d not in rows]
    if missing:
        raise SystemExit(f"NO COUNT: {len(missing)} of {2 * len(dirs)} results are missing; the first: {missing[0][1]} in {missing[0][0]}")
    base, answer = {d: base[d] for d in dirs}, {d: answer[d] for d in dirs}
    libs = {"base": library_of(list(base.values()), a.base_replays), "answer": library_of(list(answer.values()), a.answer_replays)}
    trials = []
    for s in cases["sessions"]:
        for t in s["trials"]:
            rec = C.trial(t["dir"])
            trials.append({"dir": t["dir"], "session": s["id"], "group": s["group"], "split": t["split"],
                           **{who: C.verdict(rec, counts_refused, rows[t["dir"]], region)["inside"] for who, rows in (("base", base), ("answer", answer))}})
    print(f"{kind}: inside the region with v{libs['base']['version']:03d} -> with the answer, of the trials")
    for by in ("session", "group"):
        for name, parts in count(trials, by).items():
            print(f"  {name:10s} " + "   ".join(f"{part} {b:3d} -> {x:3d} of {n:3d}" for part, (b, x, n) in parts.items()))
    counts = count(trials, "group")
    kept, failed = keep(counts)
    print("KEPT" if kept else "NOT KEPT: " + "; ".join(failed))
    if a.out:
        C.store(a.out, {"kind": kind, "kept": kept, "failed": failed, "rule": RULE, "region": region, "counts": counts, **libs, "trials": trials})
    if a.finding and not kept:
        if keep(counts, ("shown",))[0]:
            print("no finding is written: the shown trials alone meet the rule, so a finding would tell the model a held-out result")
        else:
            a.finding.write_text(finding(cases, trials, base, answer, counts_refused, region))
            print(f"{a.finding}: the text for a second request")


if __name__ == "__main__":
    main()

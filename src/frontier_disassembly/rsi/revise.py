"""The offline update of one component kind: the model revises the kind's section of the library, notes and routines, from many recorded
trials at once.

usage: python -m frontier_disassembly.rsi.revise KDIR CASES.json OUT_DIR --tests REPLAYS [--region KIND=FILE] [--finding FILE] [--side] [--dry]

The kind is the case file's. One request in a fresh thread (rsi/texts/revise.txt, filled from the records). Of every session it shows the
shown trials of the case file: the true remaining move at each observation after the first, and, for a new trial, its decisions and its
measured error, for an earlier one the last decision of the library of KDIR when it was replayed (--tests: the folder `replay KDIR`
wrote). Wrist views are attached for VIEWS_PER_SESSION trials of a session, a miss and a hit first; --side adds the side view of the last
observation. Nothing of a held-out trial is in the request. What is inside is judged by the region in the trial's record, or, with
--region, by the one in FILE. --finding inserts the text of FILE: what `keep --finding` wrote about an earlier answer, or an auditor's
finding.

The answer names the paragraphs and routines it changes. An answer that changes nothing is taken as it is. Any other is checked: it changes
nothing outside the kind's section, which still begins at the same paragraph with its mark; no other paragraph it writes begins with the
mark of a section; every routine runs; no sentence of the section ties an outcome to a past motion; no new sentence gives a length near a
recorded goal's depth below the clearance height. An answer with problems is sent back with them, up to three attempts in all. When a
reply does not come, the same command starts the request again; the turns before stay in turns.json.

Writes OUT_DIR/turns.json (every text sent, its images, the reply, its problems), OUT_DIR/split.json (the shown and the held-out trials)
and OUT_DIR/kdir/library/ (the library it was asked with and the next version). --dry asks nothing and writes only OUT_DIR/dry_text.txt
and OUT_DIR/dry_images.json."""
from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Callable

from PIL import Image

from . import common as C

F, K = C.F, C.K
VIEWS_PER_SESSION = 2
REFUSED_RULE = {True: "for this component a trial or a test whose last descent was refused counts as inside when the pose that descent aimed at "
                      "lies inside the region; \"inside_by\" then says so",
                False: "a trial whose last descent was refused is judged at the pose the arm stayed at"}


# ---------------------------------------------------------------------------
# sessions and cases
# ---------------------------------------------------------------------------


def session_line(s: dict[str, Any], goal: int, recs: list[dict[str, Any]], verdicts: list[dict[str, Any]]) -> str:
    """One session in words. ``goal``: the number of its taught goal; ``recs``: its shown trials; a count is given for a NEW session only,
    over the shown trials."""
    library = "the versions of an online practice" if s["library_version"] is None else f"library v{s['library_version']:03d}"
    rec, words = recs[0], [f"taught goal {goal}, {library}"] + ([s["note"]] if s["note"] else [])
    if rec["information"].get("board"):
        words.append(f"the board's direction {round(rec['information']['board']['direction_deg']):+d} degrees (the tool turn about the vertical "
                     "from HOME, as BOARD MEMORY 1 gives it in a trial)")
    for line in rec["preamble"]:
        if line.startswith("YOUR ITEM"):
            words.append(f"the part, in the words of the instance that read that board: \"{line.split(': ', 1)[1]}\"")
        elif line.startswith("BOARD MEMORY 2"):
            words.append(f"what the episodes were told had been done on the board before: {line.split('so far: ', 1)[1].rstrip('.')}")
    words.append(f"{len(s['trials'])} trials, {len(recs)} of them given here")
    told = sorted(1000 * (C.told_z(r) - r["G_evaluator_only"]["tcp_pose"][2]) for r in recs)
    words.append(f"one clearance height, {told[0]:.0f} mm above the goal" if told[-1] - told[0] < 1.0
                 else f"the clearance height told from {told[0]:.0f} to {told[-1]:.0f} mm above the goal in those")
    if s["group"] == "new":
        words.append(f"inside the region {inside_of(verdicts)}")
    return f"- {s['id']} ({C.group_word(s['group'])}): {'; '.join(words)}."


def inside_of(verdicts: list[dict[str, Any]]) -> str:
    by = sum(v["by_refused_descent"] for v in verdicts)
    return f"{sum(v['inside'] for v in verdicts)} of {len(verdicts)}" + (f" ({by} of them by the refused descent's target)" if by else "")


def test_line(sid: str, rows: list[dict[str, Any]], verdicts: list[dict[str, Any]]) -> str:
    """The base's tests over the shown trials of an EARLIER session."""
    z = [v["error"]["dz_mm"] for r, v in zip(rows, verdicts) if not r["refused"]]
    return (f"- {sid}, {len(rows)} cases: inside {inside_of(verdicts)}, refused {sum(bool(r['refused']) for r in rows)}"
            + (f", z {statistics.mean(z):+.1f} ± {statistics.stdev(z) if len(z) > 1 else 0:.1f} mm" if z else "") + ".")


def measured_move(a: list[float], b: list[float]) -> dict[str, float]:
    ax = K.tool_axes(a)["x"]
    n = math.hypot(ax[0], ax[1])
    x, y, (dx, dy, dz) = ax[0] / n, ax[1] / n, (q - p for p, q in zip(a[:3], b[:3]))
    return {"along_jaws": round(1000 * (dx * x + dy * y), 1), "across": round(1000 * (dy * x - dx * y), 1), "up": round(1000 * dz, 1)}


def case_row(name: str, sid: str, rec: dict[str, Any]) -> dict[str, Any]:
    """What every case shows: the truth at each observation after the first."""
    goal, steps = rec["G_evaluator_only"]["tcp_pose"], rec["steps"]
    sightings = {}
    for s in steps[1:]:
        e = C.xyz(C.GP.error_vs_golden(goal, s["measured"]["tcp_pose"]), 1)
        sightings[s["observation_id"]] = {"x": -e["x"], "y": -e["y"], "down": e["z"]}
    return {"case": name, "session": sid, "clearance_above_goal_mm": round(1000 * (C.told_z(rec) - goal[2]), 1),
            "gripper_raw": steps[-1]["measured"]["gripper_raw"], "sightings": sightings}


def robot_row(rec: dict[str, Any], v: dict[str, Any]) -> dict[str, Any]:
    """What a NEW case adds: the decisions after the first as they were made on the robot, and where the trial ended."""
    steps, row = rec["steps"], {"library": f"v{rec['information']['library_version']:03d}"}
    ends = [s["measured"]["tcp_pose"] for s in steps[2:]] + [rec["final_measured"]["tcp_pose"]]
    for k, (s, end) in enumerate(zip(steps[1:], ends), 1):
        block, d = s.get("skill") or {}, C.decided(s["reply"])
        if s.get("refused") or block.get("refused"):
            d["refused"] = True
        if "error" in block:
            d["skill_call_failed"] = block["error"]
        row[f"{F.ORDINALS[k]}_decision"] = {**d, "measured_move_mm": measured_move(s["measured"]["tcp_pose"], end)}
    block = steps[-1].get("skill") or {}
    if "computed_moves" in block:
        row["finish_planned_down_mm"] = round(-1000 * sum(m["translation_m"][2] for m in block["computed_moves"][: block["max_moves"]]), 1)
    why = steps[-1].get("refused") or block.get("refused")
    if why:
        row["ended"] = f"the controller refused a move of the last decision ({why}); the arm stayed where it was"
    row.update(error_mm=C.xyz(v["error"]), inside=v["inside"])
    if v["refused_error"]:
        row["refused_target_error_mm"] = C.xyz(v["refused_error"])
    if v["by_refused_descent"]:
        row["inside_by"] = "the refused descent's target"
    return row


def viewed(verdicts: list[dict[str, Any]]) -> list[int]:
    """The shown trials of a session whose views are attached: its first miss and its first hit, then in time order."""
    inside = [v["inside"] for v in verdicts]
    first = [inside.index(x) for x in (False, True) if x in inside]
    return sorted((first + [i for i in range(len(inside)) if i not in first])[:VIEWS_PER_SESSION])


def request(cases: dict[str, Any], base: dict[str, Any], cfg: dict[str, Any], tests: dict[str, dict[str, Any]], region: dict[str, Any] | None,
            finding: str | None, side: bool) -> tuple[str, list[Path], dict[str, Any], list[float]]:
    """(text, images, the newest shown trial, the goal depths of the shown trials in mm)."""
    kind, lib, version = cases["kind"], base["library"], base["version"]
    counts_refused, names = cfg["kinds"][kind]["refused_descent_counts"], C.case_names(cases)
    lines, table, rows, images, image_lines, depths, newest = [], [], [], [], [], set(), None
    goals = list(dict.fromkeys(s["goal_measured_at"] for s in cases["sessions"]))  # one teaching, one number
    for s in cases["sessions"]:
        dirs = [t["dir"] for t in s["trials"] if t["split"] == "shown"]
        recs, new = [C.trial(d) for d in dirs], s["group"] == "new"
        verdicts = [C.verdict(r, counts_refused, None if new else tests[d], region) for d, r in zip(dirs, recs)]
        lines.append(session_line(s, goals.index(s["goal_measured_at"]) + 1, recs, verdicts))
        if not new:
            table.append(test_line(s["id"], [tests[d] for d in dirs], verdicts))
        depths |= {C.goal_depth_mm(r) for r in recs}
        newest = recs[-1]  # the sessions come in time order, the new ones last
        for i, (d, rec, v) in enumerate(zip(dirs, recs, verdicts)):
            attached = i in viewed(verdicts)
            result = robot_row(rec, v) if new else {f"test_v{version:03d}": C.test_row(rec, tests[d], counts_refused, region)}
            rows.append({**case_row(names[d], s["id"], rec), **result, "views": "attached" if attached else "not attached"})
            sent = [(step, 1, "WRIST") for step in rec["steps"][1:]] + ([(rec["steps"][-1], 0, "SIDE")] if side else [])
            for step, view, word in sent if attached else []:
                images.append(C.views(d, step)[view])
                image_lines.append(f"image {len(images)} = {names[d]}, {F.ORDINALS[step['step']]} observation" + (f", {word}" if side else ""))
    lo, hi, shared_hi = C.section(lib["notes"], cfg, kind)
    mine, limit, prefixes = C.owned(lib, cfg, kind), newest["information"]["decision_limit"], " or ".join(cfg["kinds"][kind]["skills"])
    if mine:
        skills_rule = f"the skills {', '.join(mine)} (you may also add a skill with a new name that begins with {prefixes})"
    else:
        skills_rule = f"no existing skill (add a skill with a new name that begins with {prefixes} if this component needs one)"
    if lo:
        part_rule = f"paragraphs {lo} to {hi} and {skills_rule}"
    else:
        part_rule = f"it has no paragraphs yet, add them with paragraph 0, the first beginning with \"{cfg['kinds'][kind]['section']}\"; and {skills_rule}"
    with Image.open(images[0]) as im:
        size = "{}x{}".format(*im.size)
    t = C.texts("revise.txt")
    fill = {"version": version, "last_decision": f"\"{F.ORDINALS[limit - 1]}_decision\"", "table": "\n".join(table)}
    text = t["request"].format(
        **fill, goal=newest["preamble"][0], limit=limit, sessions="\n".join(lines), refused_rule=REFUSED_RULE[counts_refused], n=len(rows), shared_hi=shared_hi,
        condition=t["condition" if table else "condition_first"].format(**fill).rstrip(), new_and_earlier=", NEW and EARLIER" if table else "",
        earlier=t["earlier"].format(**fill).strip() + "\n" if table else "", tests=t["tests"].format(**fill) if table else "",
        earlier_case=t["earlier_case"].format(**fill).strip() + "\n" if table else "",
        finding=finding.strip() + "\n\n" if finding else "", side=t["side"] if side else "",
        decisions=" and ".join(f"\"{o}_decision\"" for o in F.ORDINALS[1:limit]), floor_mm=1000 * newest["limits"]["floor_below_G_m"],
        part_rule=part_rule, paragraph_0=" Do not use paragraph 0." if lo else "", shared=", ".join(cfg["shared_skills"]),
        cases="\n".join(json.dumps(r) for r in rows), skills=json.dumps(json.loads(F.library_text(lib))["skills"]),
        images=f"IMAGES: full WRIST views ({size}, crop rectangle drawn){' and SIDE views' if side else ''} of the cases whose views are attached, "
               f"in the order of the cases: {'; '.join(image_lines)}.")
    text += F.LIBRARY_CHANGES_RESULT.format(paragraphs=F.numbered_paragraphs(lib["notes"])).replace(
        "The library you were given at the start of this episode", "The library given above")
    return text, images, newest, sorted(depths)


# ---------------------------------------------------------------------------
# the answer
# ---------------------------------------------------------------------------


def problems_of(reply: dict[str, Any], lib: dict[str, Any], cfg: dict[str, Any], kind: str, tcp: list[float], depths: list[float]) -> list[str]:
    """What is wrong with an answer: its form and scope, then the part's mark, then the routines, then rules 1 and 2 by pattern and number."""
    cand, problems = F.apply_library_changes(lib, reply)
    problems = problems + C.scope_problems(lib, cfg, kind, reply)
    if problems or K.same_library(cand, lib):  # changing nothing is valid, whatever the section holds already
        return problems
    (lo, hi, _), old, new = C.section(lib["notes"], cfg, kind), F.note_paragraphs(lib["notes"]), F.note_paragraphs(cand["notes"])
    begin, after = (lo, len(old) - hi) if lo else (len(old) + 1, 0)  # a kind's first section is added at the end
    if C.section(cand["notes"], cfg, kind)[0] != begin:
        return [f"notes: the first paragraph of this component's part must begin with \"{cfg['kinds'][kind]['section']}\""]
    marks = tuple(c["section"] for c in cfg["kinds"].values())  # a section ends where the next mark stands
    found = [p[:60] for p in new[begin:len(new) - after] if p.startswith(marks) and p not in old[begin - 1:hi]]
    if found:
        return [f"notes: {', '.join(marks)} mark where a component's part begins, so no other paragraph may begin with one; begin these another way: "
                + json.dumps(found, ensure_ascii=False)]
    problems = K.validate_library(cand, tcp)
    if problems:
        return problems
    found = C.record_sentences(cand, cfg, kind)
    if found:
        return ["rule 1, these sentences tie a result to what the robot did in a past trial; tie the distance to what the image shows or drop them: "
                + json.dumps(found[:12], ensure_ascii=False)]
    before = C.depth_sentences(lib, cfg, kind, depths)
    found = [s for s in C.depth_sentences(cand, cfg, kind, depths) if s not in before]
    if found:
        return ["rule 2, these sentences give a length that equals, within a few mm, how far a goal of this component lay below the clearance height "
                "of its trials; remove it, or replace it by what the episode measures in its own views: " + json.dumps(found[:8], ensure_ascii=False)]
    return []


def main(argv: list[str] | None = None, open_model: Callable[..., Any] = F.open_astra) -> None:
    p = C.parser(__doc__)
    p.add_argument("kdir", type=Path)
    p.add_argument("cases", type=Path)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--tests", type=Path, required=True, metavar="REPLAYS", help="the replays of the library of KDIR on these cases")
    p.add_argument("--finding", type=Path)
    p.add_argument("--side", action="store_true")
    p.add_argument("--dry", action="store_true")
    C.add_region(p)
    C.add_config(p)
    C.add_model(p, 5400.0)
    a = p.parse_args(argv)
    out, cases, base = a.out_dir, C.load(a.cases), C.library(a.kdir)
    kind = cases["kind"]
    cfg, region = C.config(a.config, kind), C.regions(a.region, [kind]).get(kind)
    C.refuse_answered(out)
    tests = C.replays(a.tests)
    untested = [t["dir"] for s in cases["sessions"] if s["group"] != "new" for t in s["trials"]
                if t["split"] == "shown" and tests.get(t["dir"], {}).get("library_sha256") != base["sha256"]]
    if untested:
        raise SystemExit(f"{len(untested)} shown earlier trials have no replay with v{base['version']:03d} in {a.tests}; the first: {untested[0]}")
    text, images, newest, depths = request(cases, base, cfg, tests, region, a.finding.read_text() if a.finding else None, a.side)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{kind}: library v{base['version']:03d}, {len(cases['sessions'])} sessions, {len(C.trials_of(cases, 'shown'))} trials shown, "
          f"{len(C.trials_of(cases, 'held_out'))} held out, {len(images)} images, {len(text)} characters", flush=True)
    if a.dry:
        (out / "dry_text.txt").write_text(text)
        (out / "dry_images.json").write_text(json.dumps([str(p) for p in images], indent=1) + "\n")
        return
    (out / "split.json").write_text(json.dumps({split: C.trials_of(cases, split) for split in ("shown", "held_out")}, indent=1) + "\n")
    tcp = newest["steps"][-1]["measured"]["tcp_pose"]
    t = C.start_model(a, out, open_model)
    try:
        th = t.new_thread(f"revise_{kind}", newest["instructions"])["thread_id"]
        reply = C.ask(t, th, text, images, F.LIBRARY_CHANGES_SCHEMA, lambda r: problems_of(r, base["library"], cfg, kind, tcp, depths),
                      lambda problems, attempt: F.LIBRARY_CHANGES_REJECTED.format(problems="; ".join(problems), attempt=attempt), out)
    finally:
        t.close()
    if reply is None:
        sys.exit(f"{kind}: no valid revision in {C.ATTEMPTS} attempts; nothing is stored")
    new = F.apply_library_changes(base["library"], reply)[0]
    if K.same_library(new, base["library"]):
        print(f"{kind}: the answer changes nothing; the library stays")
        return
    stored = C.next_library(out / "kdir", base, new, a.model, a.effort, [{"component": kind, "turns_sha256": C.sha256(out / "turns.json"), "shift": 0}])
    print(f"{kind}: paragraphs {sorted(c['paragraph'] for c in reply['notes'])}, routines {[s['name'] for s in reply['skills']]}, "
          f"removed {reply['remove_skills']}; v{stored['version']:03d} in {out / 'kdir'}")


if __name__ == "__main__":
    main()

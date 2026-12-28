"""The next version of the library from the kept answers of one offline update.

usage: python -m frontier_disassembly.rsi.assemble BASE_KDIR OUT_KDIR --take ANSWER_DIR:KEEP.json ...
       python -m frontier_disassembly.rsi.assemble --check OUT_KDIR

Each answer is one kind's (`revise`), and is taken only with the `keep.json` that says that this answer, on this base, is kept. The
accepted replies are applied to the base's notes and routines, the last section first, with the program's own function. An answer may have
been made on an older base when the kind's part has not changed since; its paragraph numbers then move with the section.

Writes OUT_KDIR/library/ (the base and the next version) and OUT_KDIR/COPY.json (what was taken, from which files, with their hashes).
--check reads OUT_KDIR and the files COPY.json names, asks nobody and prints PASS or FAIL per point; it exits with 1 after a FAIL."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

from . import common as C

F, K = C.F, C.K


def rest(lib: dict[str, Any], cfg: dict[str, Any], kinds: list[str]) -> tuple[list[str], list[dict[str, Any]]]:
    """The paragraphs and the routines of a library outside the parts of ``kinds``."""
    inside = {i for k in kinds for i in range(C.section(lib["notes"], cfg, k)[0], C.section(lib["notes"], cfg, k)[1] + 1)}
    mine = {n for k in kinds for n in C.owned(lib, cfg, k)}
    return [p for i, p in enumerate(F.note_paragraphs(lib["notes"]), 1) if i not in inside], [s for s in lib["skills"] if s["name"] not in mine]


def take(answer: Path, keep_file: Path, base: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """One answer, if its keep.json says kept and belongs to it, and if the kind's part of ``base`` is the one it was made on."""
    k, turn, stored = C.load(keep_file), C.accepted(answer), C.library(answer / "kdir")
    kind, made_on = k["kind"], [p for p in sorted((answer / "kdir" / "library").glob("v*.json")) if C.sha256(p) == k["base"]["sha256"]]
    if not k["kept"]:
        raise SystemExit(f"{answer}: {keep_file} says not kept: {'; '.join(k['failed'])}")
    if k["answer"]["sha256"] != stored["sha256"] or not made_on:
        raise SystemExit(f"{keep_file} is not about the library in {answer / 'kdir'} and its base")
    old = C.load(made_on[0])
    if C.part(old, cfg, kind) != C.part(base["library"], cfg, kind):
        raise SystemExit(f"{answer}: the {kind} part of v{base['version']:03d} is not the one this answer was made on (v{old['version']:03d})")
    reply = turn["reply"]
    return {"component": kind, "answer": str(answer.absolute()), "attempt": turn["attempt"], "turns_sha256": C.sha256(answer / "turns.json"),
            "keep": str(keep_file.absolute()), "keep_sha256": C.sha256(keep_file), "made_on": {"version": old["version"], "sha256": k["base"]["sha256"]},
            "shift": C.section(base["library"]["notes"], cfg, kind)[0] - C.section(old["notes"], cfg, kind)[0], "stored_sha256": stored["sha256"],
            "model": stored["library"]["source"]["model"], "effort": stored["library"]["source"]["effort"],
            "paragraphs": sorted(c["paragraph"] for c in reply["notes"]), "skills": [s["name"] for s in reply["skills"]], "removed": reply["remove_skills"]}


def assemble(base_kdir: Path, out: Path, takes: list[str], cfg: dict[str, Any]) -> None:
    if out.exists():
        raise SystemExit(f"{out} exists")
    base = C.library(base_kdir)
    taken = [take(*map(Path, t.rsplit(":", 1)), base, cfg) for t in takes]
    kinds = [t["component"] for t in taken]
    if len(set(kinds)) < len(kinds):
        raise SystemExit(f"two answers for one kind: {kinds}")
    taken.sort(key=lambda t: C.section(base["library"]["notes"], cfg, t["component"])[0] or 10**6, reverse=True)  # a new section goes to the end, so first
    lib = base["library"]
    for t in taken:
        lib, problems = F.apply_library_changes(lib, C.shifted(C.accepted(Path(t["answer"]))["reply"], t["shift"]))
        if problems:
            raise SystemExit(f"{t['answer']}: {problems}")
    cur = C.next_library(out, base, lib, taken[0]["model"], taken[0]["effort"], [{k: t[k] for k in ("component", "turns_sha256", "shift")} for t in taken])
    C.store(out / "COPY.json", {"written_at": time.strftime("%Y-%m-%d %H:%M:%S"), "library": {"version": cur["version"], "sha256": cur["sha256"]},
                                "base": {"version": base["version"], "path": str(Path(base["path"]).absolute()), "sha256": base["sha256"]}, "taken": taken})
    parts = [f"{t['component']} (paragraphs {t['paragraphs']}, routines {t['skills']}, removed {t['removed']})" for t in taken]
    print(f"{cur['path']}: v{base['version']:03d} with the answers for {', '.join(parts)}")


def check(out: Path, cfg: dict[str, Any]) -> bool:
    copy, cur, fails = C.load(out / "COPY.json"), C.library(out), []

    def line(what: str, ok: bool, detail: Any = "") -> None:
        print(f"{'PASS' if ok else 'FAIL'}  {what}" + (f"  [{detail}]" if detail and not ok else ""))
        if not ok:
            fails.append(what)

    base_file = out / "library" / f"v{copy['base']['version']:03d}.json"
    line("the library is the one COPY.json names", cur["sha256"] == copy["library"]["sha256"])
    line("the base beside it is the one COPY.json names", C.sha256(base_file) == copy["base"]["sha256"])
    base, lib, kinds = C.load(base_file), cur["library"], [t["component"] for t in copy["taken"]]
    line(f"everything outside the parts of {', '.join(kinds)} is the base's", rest(lib, cfg, kinds) == rest(base, cfg, kinds))
    poses, depths = [], {}
    for t in copy["taken"]:
        kind, answer = t["component"], Path(t["answer"])
        line(f"{kind}: turns.json and keep.json are the ones taken, and keep.json says kept",
             (C.sha256(answer / "turns.json"), C.sha256(t["keep"])) == (t["turns_sha256"], t["keep_sha256"]) and C.load(t["keep"])["kept"])
        stored = C.library(answer / "kdir")["library"]
        line(f"{kind}: the part is the stored answer's, character for character", C.part(lib, cfg, kind) == C.part(stored, cfg, kind))
        recs = [C.trial(d) for d in C.load(answer / "split.json")["shown"]]
        poses += [recs[0]["steps"][-1]["measured"]["tcp_pose"], recs[-1]["steps"][-1]["measured"]["tcp_pose"]]
        depths[kind] = sorted({C.goal_depth_mm(r) for r in recs})
    problems = [p for tcp in poses for p in K.validate_library(lib, tcp)]
    line(f"every routine runs with its example arguments, at {len(poses)} recorded tool poses", not problems, problems)
    for kind in kinds:
        found = C.record_sentences(lib, cfg, kind)
        line(f"{kind}: no sentence ties a result to a past motion (by pattern)", not found, json.dumps(found))
        found = [s for s in C.depth_sentences(lib, cfg, kind, depths[kind]) if s not in C.depth_sentences(base, cfg, kind, depths[kind])]
        line(f"{kind}: no new sentence gives a length near a recorded goal depth", not found, json.dumps(found))
    print("ALL PASS" if not fails else f"{len(fails)} FAIL")
    return not fails


def main(argv: list[str] | None = None) -> None:
    p = C.parser(__doc__)
    p.add_argument("base_kdir", type=Path, nargs="?")
    p.add_argument("out_kdir", type=Path, nargs="?")
    p.add_argument("--take", nargs="+", metavar="ANSWER_DIR:KEEP.json")
    p.add_argument("--check", type=Path, metavar="OUT_KDIR")
    C.add_config(p)
    a = p.parse_args(argv)
    cfg = C.load(a.config)
    if a.check:
        sys.exit(0 if check(a.check, cfg) else 1)
    if not (a.base_kdir and a.out_kdir and a.take):
        p.error("give BASE_KDIR OUT_KDIR --take ANSWER_DIR:KEEP.json ..., or --check OUT_KDIR")
    assemble(a.base_kdir, a.out_kdir, a.take, cfg)


if __name__ == "__main__":
    main()

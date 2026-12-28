"""For the auditor: every number written in a library, beside the recorded quantities of a scene that it is near to.

usage: python -m frontier_disassembly.rsi.audit_numbers LIBRARY.json CASES.json ... [--tolerance 0.3]

The numbers are those of the notes, of the routines' descriptions and code, and of their example arguments. The recorded quantities are
those of all trials of the case files, shown and held out: the goal, start and home poses, the safety floor, the clearance heights
taught and told, how far a goal lies below each of these heights, the goal's heading and the board's direction. A number is compared with
each in every unit a reader could mean: metres, millimetres and degrees, within the tolerance (mm or degrees), with either sign.

A match is a line to read, not a verdict: with many trials a robot constant is near some quantity by chance. A number in another unit (a
pixel scale, a sum of two numbers) is not found this way; the auditor reads the whole library as well."""
from __future__ import annotations

import ast
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from . import common as C

NUMBER = re.compile(r"(?<![A-Za-z_\d.])[-−]?(?:\d+\.\d+|\.\d+|\d+)(?!\d)")
COMMON = (0, 1, 2, 3, 4, 5, 6, 10)  # too frequent to say anything
LEAST = {"m": 0.005, "mm": 3.0, "deg": 3.0}  # a quantity nearer to zero than this matches too much
MATCHES_SHOWN = 4


def quantities(case_files: list[dict[str, Any]]) -> dict[tuple[str, float], set[str]]:
    """{(unit, value): what it is} over all trials of the case files."""
    out: dict[tuple[str, float], set[str]] = defaultdict(set)

    def length(metres: float, what: str) -> None:
        out[("m", round(metres, 5))].add(what)
        out[("mm", round(1000 * metres, 2))].add(what)

    for cases in case_files:
        for folder in C.trials_of(cases):
            rec = C.trial(folder)
            goal, bounds, told = rec["G_evaluator_only"], rec["bounds_base_m"], rec.get("clearance_told") or {}
            name = f"goal {goal['id']}"
            for what, pose in ((name, goal["tcp_pose"]), ("a start pose", rec["start_measured"]["tcp_pose"]), ("the home pose", bounds["home_tcp"])):
                for axis, v in zip("xyz", pose):
                    length(v, f"{what}, {axis}")
            heights = {"the safety floor": bounds["floor_z"], "the clearance height told": C.told_z(rec),
                       "the start height": rec["start_measured"]["tcp_pose"][2], "the home height": bounds["home_tcp"][2]}
            if "taught_z" in told:
                heights["the clearance height taught"] = told["taught_z"]
            for what, z in heights.items():
                length(z, what)
                length(z - goal["tcp_pose"][2], f"{name} below {what}")
            out[("deg", round(math.degrees(C.GP.g_yaw_rad(goal["tcp_pose"])), 2))].add(f"{name}, heading")
            if rec["information"].get("board"):
                out[("deg", round(rec["information"]["board"]["direction_deg"], 2))].add("the board's direction")
    return out


def matches(value: float, known: dict[tuple[str, float], set[str]], tolerance: float) -> list[str]:
    if abs(value) in COMMON:
        return []
    return [f"{'; '.join(sorted(what))} = {v:g} {unit}" for (unit, v), what in known.items()
            if abs(v) > LEAST[unit] and abs(abs(value) - abs(v)) <= (tolerance / 1000 if unit == "m" else tolerance)]


def numbers(lib: dict[str, Any]) -> list[tuple[str, float, str]]:
    """(where, number, the words or the line around it) of every number of the library."""
    out = []
    texts = [(f"paragraph {i}", p) for i, p in enumerate(C.F.note_paragraphs(lib["notes"]), 1)]
    for s in lib["skills"]:
        texts += [(f"{s['name']}, description", s["description"])] + [(f"{s['name']}, parameter {p['name']}", p["description"]) for p in s["params"]]
    for where, text in texts:
        for m in NUMBER.finditer(text):
            out.append((where, float(m.group().replace("−", "-")), " ".join(text[max(0, m.start() - 50):m.end() + 40].split())))
    for s in lib["skills"]:
        lines = s["code"].splitlines()
        for node in ast.walk(ast.parse(s["code"])):
            if isinstance(node, ast.Constant) and type(node.value) in (int, float):
                out.append((f"{s['name']}, code line {node.lineno}", float(node.value), lines[node.lineno - 1].strip()[:120]))
        out += [(f"{s['name']}, example argument", float(e["value"]), e["name"]) for e in s["example_args"]]
    return out


def main(argv: list[str] | None = None) -> None:
    p = C.parser(__doc__)
    p.add_argument("library", type=Path, metavar="LIBRARY.json")
    p.add_argument("cases", type=Path, nargs="+", metavar="CASES.json")
    p.add_argument("--tolerance", type=float, default=0.3, help="mm or degrees (default: %(default)s)")
    a = p.parse_args(argv)
    known, found, hits = quantities([C.load(c) for c in a.cases]), numbers(C.load(a.library)), 0
    for where, value, context in found:
        near = matches(value, known, a.tolerance)
        hits += bool(near)
        print(f"{value:>10g}  {where}: {context}" + "".join(f"\n            MATCH {m}" for m in near[:MATCHES_SHOWN])
              + (f"\n            and {len(near) - MATCHES_SHOWN} more" if len(near) > MATCHES_SHOWN else ""))
    print(f"{len(found)} numbers, {hits} within {a.tolerance:g} mm or degrees of one of {len(known)} recorded quantities")


if __name__ == "__main__":
    main()

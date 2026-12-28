"""The results of recorded robot trials as a table, one line per trial and one block per session.

usage: python -m frontier_disassembly.rsi.count RUN_OR_CASES ... [--region KIND=FILE ...] [--out FILE.md]

RUN_OR_CASES is the folder of a run of frontier_approach (every kind in it) or a case file. A trial is judged by the region and the
rotation limits in its own record; --region judges the trials of one kind by the region in FILE instead. For a kind whose config says
refused_descent_counts, a last descent that the safety floor refused counts when the pose it aimed at is inside (marked "aim"). A trial
that is none (an exploration, a fault, a stop by the operator, no taught goal) is listed with its reason and not counted. The operator's
own verdict stands beside the program's; it decides nothing here."""
from __future__ import annotations

import statistics
from pathlib import Path
from typing import Any

from . import cases as cases_cmd
from . import common as C


def of_run(run: Path) -> list[dict[str, Any]]:
    """A run as case files, one per kind, every counted trial in them."""
    kinds = sorted({p.name for p in run.glob("astra/*/*") if any(p.glob(f"trial_*/{C.F.RECORD_NAME}"))})
    out = []
    for kind in kinds:
        sessions, left_out = cases_cmd.new_sessions(kind, [str(run)], cases_cmd.no_trial)
        out.append({"kind": kind, "sessions": [{**s, "id": f"s{i}"} for i, s in enumerate(sessions, 1)], "left_out": left_out})
    return out


def trial_row(folder: str, refused_descent_counts: bool, region: dict[str, Any] | None) -> dict[str, Any]:
    rec, path = C.trial(folder), Path(folder) / C.F.VERDICT_NAME
    v, info, told = C.verdict(rec, refused_descent_counts, region=region), rec["information"], C.told_z(rec)
    return {"run": Path(folder).parts[-5], "trial": Path(folder).name[-3:],
            "library": f"v{info['library_version']:03d}" if info["library_version"] else "none", "frozen": info["frozen"],
            "clearance": "-" if told is None else f"{1000 * (told - rec['G_evaluator_only']['tcp_pose'][2]):.0f}",
            "outcome": rec["outcome"], "decisions": len(rec["steps"]),
            "operator": (C.load(path)["verdict"] or "none") if path.is_file() else "-", **v}


def table(cases: dict[str, Any], refused_descent_counts: bool, region: dict[str, Any] | None) -> list[str]:
    lines, blocks, total = [], [], [0, 0]
    lines.append(f"{'session':8s} {'run':32s} {'trial':5s} {'library':8s} {'clear.':>6s} {'outcome':15s} {'dec':>3s} {'operator':8s} "
                 f"{'inside':6s} {'dx':>6s} {'dy':>6s} {'dz':>6s} {'yaw':>6s}")
    for s in cases["sessions"]:
        rows = [trial_row(t["dir"], refused_descent_counts, region) for t in s["trials"]]
        for r in rows:
            e, word = r["error"], "aim" if r["by_refused_descent"] else "yes" if r["inside"] else "no"
            lines.append(f"{s['id']:8s} {r['run'][-32:]:32s} {r['trial']:5s} {r['library'] + '*' * r['frozen']:8s} {r['clearance']:>6s} "
                         f"{r['outcome']:15s} {r['decisions']:3d} {r['operator']:8s} {word:6s} "
                         f"{e['dx_mm']:+6.1f} {e['dy_mm']:+6.1f} {e['dz_mm']:+6.1f} {e['yaw_deg']:+6.1f}")
        inside, dz = sum(r["inside"] for r in rows), [r["error"]["dz_mm"] for r in rows]
        total = [total[0] + inside, total[1] + len(rows)]
        dx, dy = (statistics.mean(abs(r["error"][k]) for r in rows) for k in ("dx_mm", "dy_mm"))
        blocks.append(f"{s['id']}: goal {s['goal_id']}, {', '.join(sorted({r['library'] for r in rows}))}: inside {inside} of {len(rows)}; "
                      f"operator's successes {sum(r['operator'] == 'success' for r in rows)}; height error mean {statistics.mean(dz):+.1f} mm, "
                      f"from {min(dz):+.1f} to {max(dz):+.1f}; mean |dx| {dx:.1f}, mean |dy| {dy:.1f} mm; "
                      f"decisions per trial {statistics.mean(r['decisions'] for r in rows):.1f}")
    left = [f"not counted: {Path(t['dir']).parts[-5]} {Path(t['dir']).name}: {t['reason']}" for t in cases["left_out"]]
    return [f"== {cases['kind']}: inside {total[0]} of {total[1]}", *lines, *blocks, *left, ""]


def main(argv: list[str] | None = None) -> None:
    p = C.parser(__doc__)
    p.add_argument("inputs", type=Path, nargs="+", metavar="RUN_OR_CASES")
    p.add_argument("--out", type=Path, metavar="FILE.md")
    C.add_region(p)
    C.add_config(p)
    a = p.parse_args(argv)
    files, lines = [cases for path in a.inputs for cases in (of_run(path) if path.is_dir() else [C.load(path)])], []
    kinds = C.config(a.config, *(cases["kind"] for cases in files))["kinds"]
    regions = C.regions(a.region, list(kinds))
    for cases in files:
        lines += table(cases, kinds[cases["kind"]]["refused_descent_counts"], regions.get(cases["kind"]))
    lines.append("library: * = frozen launch. clear.: the clearance height told, mm above the goal. "
                 "dx, dy, dz, yaw: final minus goal, mm and degrees, in the goal's frame.")
    text = "\n".join(lines)
    print(text)
    if a.out:
        with a.out.open("x") as f:
            f.write(f"```\n{text}\n```\n")


if __name__ == "__main__":
    main()

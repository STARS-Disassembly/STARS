"""The freeze of a library: what was frozen, and whether anything has changed since.

usage: python -m frontier_disassembly.rsi.freeze KDIR --write --note TEXT      (once, by the operator, after the auditor's final check)
       python -m frontier_disassembly.rsi.freeze KDIR                          (before and after a test session: prints every difference)

KDIR/FROZEN.json holds the time, the operator's note and the sha256 of every file of the knowledge directory, of every program file of
the package, of the active success region of every kind and of the config that gives the region of a kind for which none was taught.
Without --write nothing is written; the exit code is 1 after a difference."""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

from . import common as C

RECORD = "FROZEN.json"


def state(kdir: Path) -> dict[str, dict[str, Any]]:
    package, regions = Path(C.F.__file__).parent, C.GP.regions_dir()
    kinds = sorted(d.name for d in regions.iterdir() if d.is_dir()) if regions.is_dir() else []
    active = {k: Path(reg["path"]) for k in kinds if (reg := C.GP.current_region(k))}
    return {"library": {str(p.relative_to(kdir)): C.sha256(p) for p in sorted(kdir.rglob("*")) if p.is_file() and p.name != RECORD},
            "program": {str(p.relative_to(package)): C.sha256(p) for p in sorted(package.rglob("*.py"))},
            "regions": {k: {"file": p.name, "sha256": C.sha256(p)} for k, p in active.items()},
            "config": {C.GP.B_CONFIG.name: C.sha256(C.GP.B_CONFIG)}}


def main(argv: list[str] | None = None) -> None:
    p = C.parser(__doc__)
    p.add_argument("kdir", type=Path)
    p.add_argument("--write", action="store_true")
    p.add_argument("--note", metavar="TEXT", help="who froze it and why (with --write)")
    a = p.parse_args(argv)
    now, cur = state(a.kdir), C.library(a.kdir)
    if a.write:
        if not a.note:
            p.error("--write needs --note")
        C.store(a.kdir / RECORD, {"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "note": a.note, "version": cur["version"], **now})
        print(f"frozen: v{cur['version']:03d} of {a.kdir}, {len(now['program'])} program files, "
              f"taught regions: {', '.join(now['regions']) or 'none, the config regions are used'}")
        return
    if not (a.kdir / RECORD).exists():
        raise SystemExit(f"{a.kdir} has no {RECORD}: it is not frozen (--write --note TEXT freezes it)")
    was = C.load(a.kdir / RECORD)
    diffs = [f"{part}: {k}: at the freeze {was[part].get(k)}, now {now[part].get(k)}" for part in now for k in sorted(set(was[part]) | set(now[part]))
             if was[part].get(k) != now[part].get(k)]
    print(f"v{was['version']:03d}, frozen {was['frozen_at']}: {was['note']}")
    print("\n".join(diffs) or "no difference: the library, every program file, every active success region and the config are as they were at the freeze")
    sys.exit(1 if diffs else 0)


if __name__ == "__main__":
    main()

"""For the auditor: did a request show the model anything of a trial that is held out?

usage: python -m frontier_disassembly.rsi.audit_split CASES.json ANSWER_DIR ...

Prints the split of the case file, session by session. Then, for every text and image list sent in every ANSWER_DIR (turns.json; the
folders of earlier updates too, because a trial held out now may have been shown then), it looks for the held-out trials of the case file:
their folders, their images, and their numbers as a request writes them, the final error and the true remaining move at each observation.
A number that a shown trial has as well is not reported. The exit code is 1 after a find. A total over all trials of a session, from
which the held-out ones follow, is not found this way: the auditor reads the request for it."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from . import common as C
from .revise import case_row


def traces(folder: str) -> set[str]:
    """The numbers of a trial in the form a request writes them."""
    rec = C.trial(folder)
    return {json.dumps(C.xyz(rec["final_vs_G"]))} | {json.dumps(v) for v in case_row("", "", rec)["sightings"].values()}


def main(argv: list[str] | None = None) -> None:
    p = C.parser(__doc__)
    p.add_argument("cases", type=Path, metavar="CASES.json")
    p.add_argument("answers", type=Path, nargs="+", metavar="ANSWER_DIR")
    a = p.parse_args(argv)
    cases = C.load(a.cases)
    for s in cases["sessions"]:
        marks = "".join("h" if t["split"] == "held_out" else "s" for t in s["trials"])
        print(f"{s['id']} {s['group']}: {marks.count('s')} shown, {marks.count('h')} held out, in time order {marks}")
    held = C.trials_of(cases, "held_out")
    common = {t for d in C.trials_of(cases, "shown") for t in traces(d)}
    numbers = {d: traces(d) - common for d in held}
    finds = 0
    missing = [str(answer / name) for answer in a.answers for name in ("turns.json", "split.json") if not (answer / name).exists()]
    if missing:
        raise SystemExit(f"NOTHING CHECKED: {', '.join(missing)} not found; an answer folder of `revise` holds both")
    for answer in a.answers:
        turns = C.load(answer / "turns.json")
        text, images = "\n".join(t["text_sent"] for t in turns), [p for t in turns for p in t["images"]]
        listed = set(C.load(answer / "split.json")["shown"])
        found = []
        for d in held:
            place = "/".join(Path(d).parts[-5:])
            what = [w for w, yes in (("its folder is named", place in text), ("an image is attached", any(place in str(Path(p).parent) for p in images)),
                                     ("split.json lists it as shown", d in listed), ("its numbers are written", any(n in text for n in numbers[d]))) if yes]
            found += [f"  {place}: {', '.join(what)}"] if what else []
        finds += len(found)
        print(f"{answer}: {len(turns)} turns, {len(images)} images, {len(listed)} trials shown; held-out trials found: {len(found)} of {len(held)}")
        print("\n".join(found), end="\n" if found else "")
    sys.exit(1 if finds else 0)


if __name__ == "__main__":
    main()

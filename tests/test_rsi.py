"""The offline commands of frontier_disassembly.rsi on synthetic trial records with a scripted model (rsi_synthetic.py): no model, no
robot, no recorded trial."""
import csv
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

import rsi_synthetic as S
from frontier_disassembly import frontier_knowledge as K
from frontier_disassembly import golden_pose as GP
from frontier_disassembly.rsi import assemble as assemble_cmd
from frontier_disassembly.rsi import audit_numbers, audit_rebuild, audit_split
from frontier_disassembly.rsi import cases as cases_cmd
from frontier_disassembly.rsi import common as C
from frontier_disassembly.rsi import count as count_cmd
from frontier_disassembly.rsi import demo_skill, freeze
from frontier_disassembly.rsi import keep as keep_cmd
from frontier_disassembly.rsi import replay as replay_cmd
from frontier_disassembly.rsi import revise as revise_cmd


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """A library, a run with two earlier sessions of the ram (one of an online practice), and a new run with six trials, of which trial_003
    had its last descent refused, and a fault. The misses in mm decide what is inside: the region is x 2, y 4, z -7 to 3."""
    root = tmp_path_factory.mktemp("rsi")
    base, practice = root / "base", root / "run_practice"
    lib = S.make_library(base, {"kind": "explore", "run_id": "practice", "eval_trial_id": "practice__astra__adhoc__ram__000"})["library"]
    trial = practice / "astra/adhoc/ram/trial_000"
    S.make_trial(trial, "ram", (0.09, -0.42, 0.02), base, (0, 0, 0), 0.12, when=500.0, goal_at=490.0)
    (trial / "frontier_post_trial.json").write_text(json.dumps({"turns": [{"kind": "library", "problems": [], "reply": {"notes": lib["notes"], "skills": lib["skills"]}}]}))
    earlier, new = root / "run_earlier", root / "run_new"

    def trials(run, goal, goal_at, misses, first=0, **kw):
        for i, miss in enumerate(misses, first):
            S.make_trial(run / "astra" / "adhoc" / "ram" / f"trial_{i:03d}", "ram", goal, base, miss, (0.12, 0.13, 0.14)[i % 3], when=goal_at + 10.0 * (i + 1), goal_at=goal_at, **kw)

    trials(earlier, (0.12, -0.41, 0.021), 1000.0, [(0.5, 1, 1), (0, 0, 9), (1, 1, 2), (0, 2, 0), (0, 0, 1), (1, 0, 8)], frozen=False)
    trials(earlier, (0.05, -0.44, 0.021), 2000.0, [(0, 1, 1), (1, 1, 0), (0, 0, 2), (0, 0, 7), (1, 0, 1), (0, 1, 1)], first=6)
    trials(new, (0.18, -0.39, 0.033), 3000.0, [(0, 1, 6), (0.7, 0, 1.3), (0, 0, 8), (0, 0, -6), (5, 0, 0), (0.6, 0, 11.7)])
    trials(new, (0.18, -0.39, 0.033), 3000.0, [(0, 0, 0)], first=6, outcome="motion_fault")
    config = root / "rsi.json"
    config.write_text(json.dumps(S.CONFIG))
    cases_cmd.main(["ram", str(root / "old.json"), "--new", str(earlier)])
    cases_cmd.main(["ram", str(root / "cases.json"), "--new", str(new), "--earlier", str(root / "old.json")])
    return SimpleNamespace(root=root, base=base, practice=practice, earlier=earlier, new=new, config=config, old=root / "old.json", cases=root / "cases.json")


def numbers(session):
    return {split: [int(t["dir"][-3:]) for t in session["trials"] if t["split"] == split] for split in ("shown", "held_out")}


# ---------------------------------------------------------------------------
# cases
# ---------------------------------------------------------------------------


def test_cases_hold_out_every_third_trial_of_a_session(world):
    old = C.load(world.old)
    assert [(s["id"], s["group"], s["library_version"]) for s in old["sessions"]] == [("s1", "new", None), ("s2", "new", 1)]  # s1: an online practice
    assert [numbers(s) for s in old["sessions"]] == [{"shown": [0, 1, 3, 4], "held_out": [2, 5]}, {"shown": [6, 7, 9, 10], "held_out": [8, 11]}]


def test_cases_keep_the_split_of_an_earlier_file(world):
    old, cases = C.load(world.old), C.load(world.cases)
    assert [(s["id"], s["group"]) for s in cases["sessions"]] == [("s1", "earlier_1"), ("s2", "earlier_1"), ("s3", "new")]
    assert [s["trials"] for s in cases["sessions"][:2]] == [s["trials"] for s in old["sessions"]]
    assert cases["left_out"] == [{"dir": str(world.new / "astra/adhoc/ram/trial_006"), "reason": "motion_fault"}]


def test_cases_name_each_group_and_refuse_a_trial_given_twice(world, tmp_path):
    later = tmp_path / "run_later"
    S.make_trial(later / "astra/adhoc/ram/trial_000", "ram", (0.1, -0.4, 0.02), world.base, (0, 0, 0), 0.13, when=5000.0, goal_at=4990.0)
    third = cases_cmd.case_file("ram", [str(later)], [world.cases])
    assert [s["group"] for s in third["sessions"]] == ["earlier_1", "earlier_1", "earlier_2", "new"]
    with pytest.raises(SystemExit, match="given twice"):
        cases_cmd.case_file("ram", [f"{world.new}:0-2"], [world.cases])


def test_cases_choose_trials_by_number_and_say_why_one_is_left_out(world):
    sessions, _ = cases_cmd.new_sessions("ram", [f"{world.new}:1-2"])
    assert numbers(sessions[0]) == {"shown": [1, 2], "held_out": []}
    rec = C.trial(world.new / "astra/adhoc/ram/trial_000")
    assert cases_cmd.why_left_out(rec) is None
    assert cases_cmd.why_left_out({**rec, "outcome": "operator_stop"}) == "operator_stop"
    assert cases_cmd.why_left_out({**rec, "steps": rec["steps"][:2]}) == "2 of 3 decisions"
    assert cases_cmd.why_left_out({**rec, "information": {**rec["information"], "decision_limit": None}}) == "no limit on decisions"
    assert cases_cmd.why_left_out({**rec, "information": {**rec["information"], "library_version": None}}) == "no library"
    assert cases_cmd.why_left_out({**rec, "clearance_told": None, "bounds_base_m": {**rec["bounds_base_m"], "clearance_z": None}}) == "no clearance height"
    assert cases_cmd.why_left_out({**rec, "final_vs_G": {**rec["final_vs_G"], "tilt_deg": 3.4}}) == "tilted by 3.4 degrees"
    assert cases_cmd.why_left_out({k: v for k, v in rec.items() if k != "final_vs_G"}) == "no taught goal"


def test_cases_stop_without_a_new_trial_and_at_a_file_of_another_kind(world, tmp_path):
    out = str(tmp_path / "cases.json")
    with pytest.raises(SystemExit, match="no new trial of the ram in .*no record found"):
        cases_cmd.main(["ram", out, "--new", str(tmp_path / "run_mistyped")])
    with pytest.raises(SystemExit, match="1 left out .motion_fault."):
        cases_cmd.main(["ram", out, "--new", f"{world.new}:6-6", "--earlier", str(world.old)])
    with pytest.raises(SystemExit, match="is a case file of the ram, not of the latch"):
        cases_cmd.main(["latch", out, "--new", str(world.new), "--earlier", str(world.old)])
    assert not Path(out).exists()


# ---------------------------------------------------------------------------
# replay
# ---------------------------------------------------------------------------


def aim(world, misses):
    """A scripted model whose last decision of a trial aims ``misses[trial number]`` mm beside its goal, else on the goal."""
    def reply(text, images):
        folder = Path(images[0]).parent
        return S.finish(C.trial(folder), misses.get(int(folder.name[-3:]), (0, 0, 0)))
    return S.ScriptedModel(reply)


def options(world, *more):
    return ["--config", str(world.config), *more]


def test_replay_gives_the_library_of_the_folder_and_no_error(world, tmp_path):
    kdir = tmp_path / "kdir"
    lib = S.make_library(kdir)["library"]
    K.write_library(kdir, lib["notes"] + "\n\nThe pads are 22 mm wide.", lib["skills"], {"kind": "result"}, 0.0)
    K.append_experience(kdir, {"component": "ram", "lessons": [{"situation": "the last descent", "mistake": "ended high", "rule": "go lower"}]})
    model = aim(world, {})
    replay_cmd.main([str(kdir), str(world.cases), str(tmp_path / "out"), "--split", "held_out", *options(world)], model.open)
    folders = C.trials_of(C.load(world.cases), "held_out")
    assert [str(Path(t["images"][0]).parent) for t in model.turns] == folders and model.closed
    assert model.opened == {"model": C.F.DEFAULT_MODEL, "effort": C.F.DEFAULT_EFFORT, "service_tier": None} and model.timeout == 900.0
    for folder, turn in zip(folders, model.turns):
        rec, text = C.trial(folder), turn["text"]
        assert "LIBRARY (version v002): " in text and "The pads are 22 mm wide." in text and "LIBRARY (version v001)" not in text
        assert C.F.NO_LESSONS in text and "go lower" not in text  # the lessons of an online practice beside the library are not sent
        assert text.count("DECISION CARRIED OUT AFTER") == 2 and json.dumps(rec["steps"][2]["reply"]) not in text  # the recorded last decision is not told
        assert "dz_mm" not in text and str(rec["final_vs_G"]["dz_mm"]) not in text and len(turn["images"]) == 9
        assert set(turn["schema"]["properties"]["decision"]["enum"]) == {"MOVE", "SKILL", "DONE", "DEFER"}
    assert len((tmp_path / "out" / "served.jsonl").read_text().splitlines()) == len(folders)


def test_replay_ends_a_refused_move_where_the_arm_stands_and_asks_nothing_twice(world, tmp_path):
    out, new = tmp_path / "out", tmp_path / "new.json"
    cases_cmd.main(["ram", str(new), "--new", str(world.new)])
    replay_cmd.main([str(world.base), str(new), str(out), *options(world)], aim(world, {1: (0, 0, -6), 2: (0, 0, 9)}).open)
    rows = {Path(d).name: r for d, r in C.replays(out).items()}
    assert {n: r["inside"] for n, r in rows.items()} == {"trial_000": True, "trial_001": True, "trial_002": False, "trial_003": True, "trial_004": True, "trial_005": True}
    refused = rows["trial_001"]  # the sideways move is taken as made, the descent is refused by the floor: the arm stays 40 mm above the goal
    assert refused["refused"].startswith("move 2: ") and len(refused["moves"]) == 1 and refused["error"]["dz_mm"] == pytest.approx(40.0)
    again = S.ScriptedModel([])
    replay_cmd.main([str(world.base), str(new), str(out), *options(world)], again.open)
    assert again.turns == [] and again.opened is None


def test_replay_asks_again_only_for_a_trial_that_failed(world, tmp_path):
    new, args = tmp_path / "new.json", [str(world.base), str(tmp_path / "new.json"), str(tmp_path / "out"), *options(world)]
    cases_cmd.main(["ram", str(new), "--new", f"{world.new}:0-1"])
    good = S.finish(C.trial(world.new / "astra/adhoc/ram/trial_000"), (0, 0, 0))
    with pytest.raises(SystemExit, match="1 of 2 trials have no result"):
        replay_cmd.main(args, S.ScriptedModel([TimeoutError("no reply"), {**good, "skill_name": "no_such_routine"}]).open)
    model = aim(world, {})
    replay_cmd.main(args, model.open)
    rows = list(C.replays(tmp_path / "out").values())
    assert len(model.turns) == 1 and [r["skill_error"] for r in rows] == [None, "no skill named 'no_such_routine' in the library"]
    assert [r["inside"] for r in rows] == [True, False]


def test_replay_stores_a_routine_that_fails_in_any_way(world, tmp_path):
    kdir, new = tmp_path / "kdir", tmp_path / "new.json"
    lib = S.make_library(kdir)["library"]
    K.write_library(kdir, lib["notes"], [*lib["skills"], S.skill("ram_bad", ["dx"], "[mm(dx, 0, 0)] * int(1 / (dx - dx))")], {"kind": "result"}, 0.0)
    cases_cmd.main(["ram", str(new), "--new", f"{world.new}:0-0"])
    replay_cmd.main([str(kdir), str(new), str(tmp_path / "out"), *options(world)], S.ScriptedModel([S.skill_reply("ram_bad", {"dx": 1.0})]).open)
    row, = C.replays(tmp_path / "out").values()
    assert "division by zero" in row["skill_error"] and row["moves"] == [] and row["inside"] is False


def test_replay_asks_nothing_for_an_unknown_kind_or_beside_another_library(world, tested, tmp_path):
    config, other, model = tmp_path / "rsi.json", tmp_path / "other", S.ScriptedModel([])
    config.write_text(json.dumps({**S.CONFIG, "kinds": {"latch": S.CONFIG["kinds"]["latch"]}}))
    with pytest.raises(SystemExit, match="has no component kind ram"):
        replay_cmd.main([str(world.base), str(world.cases), str(tmp_path / "out"), "--config", str(config)], model.open)
    K.write_library(other, "x", [], {"kind": "result"}, 0.0)
    K.write_library(other, "y", [], {"kind": "result"}, 0.0)
    with pytest.raises(SystemExit, match="holds replays with another library .v001. than v002"):
        replay_cmd.main([str(other), str(world.cases), str(tested.base), *options(world)], model.open)
    assert model.opened is None


def test_replay_in_two_processes_and_dry(world, tmp_path):
    out = tmp_path / "out"
    replay_cmd.main([str(world.base), str(world.cases), str(out), "--dry", *options(world)], None)
    assert "RECORDED TRIAL, REPLAYED AT ITS LAST DECISION" in (out / "dry_text.txt").read_text() and not C.replays(out)
    replay_cmd.main([str(world.base), str(world.cases), str(out), "--workers", "2", *options(world)], S.ScriptedModel(S.on_goal).open)
    assert sorted(C.replays(out)) == sorted(C.trials_of(C.load(world.cases)))


# ---------------------------------------------------------------------------
# keep
# ---------------------------------------------------------------------------


def group(all_, held_out):
    """Counts of one group: (base, answer, n) over all trials and over the held-out ones; the shown ones are the rest."""
    return {"all": all_, "held_out": held_out, "shown": tuple(a - h for a, h in zip(all_, held_out))}


@pytest.mark.parametrize("counts, failed", [
    ({"new": group((20, 25, 30), (6, 8, 10)), "earlier_1": group((18, 19, 20), (6, 6, 6))}, []),
    ({"new": group((20, 25, 30), (6, 8, 10)), "earlier_1": group((18, 18, 20), (6, 6, 6))}, []),  # the earlier trials as before
    ({"new": group((20, 18, 30), (6, 7, 10)), "earlier_1": group((18, 18, 20), (6, 6, 6))}, ["new, all: 20 -> 18 of 30, more asked"]),
    ({"new": group((20, 20, 30), (6, 7, 10)), "earlier_1": group((18, 18, 20), (6, 6, 6))}, ["new, all: 20 -> 20 of 30, more asked"]),
    ({"new": group((20, 24, 30), (6, 6, 10)), "earlier_1": group((18, 18, 20), (6, 6, 6))}, ["new, held_out: 6 -> 6 of 10, more asked"]),
    ({"new": group((20, 25, 30), (6, 8, 10)), "earlier_1": group((18, 17, 20), (6, 6, 6))}, ["earlier_1, all: 18 -> 17 of 20, no fewer asked"]),
    ({"new": group((20, 25, 30), (6, 8, 10)), "earlier_1": group((18, 18, 20), (6, 5, 6))}, ["earlier_1, held_out: 6 -> 5 of 6, no fewer asked"]),
    ({"new": group((20, 25, 30), (6, 8, 10)), "earlier_1": group((10, 15, 20), (3, 5, 6)), "earlier_2": group((9, 8, 9), (3, 3, 3))},
     ["earlier_2, all: 9 -> 8 of 9, no fewer asked"]),  # each earlier group counts on its own: the gain of one does not pay for the other
    ({"new": group((1, 2, 2), (0, 0, 0)), "earlier_1": group((2, 2, 2), (0, 0, 0))}, ["new, held_out: 0 -> 0 of 0, more asked"]),  # no trial, no gain
    ({"earlier_1": group((18, 19, 20), (6, 6, 6))}, ["no new trial"]),
])
def test_keep_rule(counts, failed):
    assert keep_cmd.keep(counts) == (not failed, failed)


@pytest.fixture(scope="module")
def tested(world, tmp_path_factory):
    """The base's replays on all cases: it misses the new trials 1, 2 and 5 and the earlier trial 2; and a revision with the replays."""
    root = tmp_path_factory.mktemp("tested")
    base = root / "base"
    replay_cmd.main([str(world.base), str(world.cases), str(base), *options(world)], miss_in(world, {("run_new", 1): (0, 0, 9), ("run_new", 2): (4, 0, 0), ("run_new", 5): (0, 0, 9), ("run_earlier", 2): (0, 0, 9)}).open)
    return SimpleNamespace(root=root, base=base)


def miss_in(world, misses):
    def reply(text, images):
        folder = Path(images[0]).parent
        return S.finish(C.trial(folder), misses.get((folder.parts[-5], int(folder.name[-3:])), (0, 0, 0)))
    return S.ScriptedModel(reply)


REVISED = {"notes": [{"paragraph": 5, "text": "RAM: sight the notch of the module in both views, then its end."}],
           "skills": [], "remove_skills": []}


def revise(world, tested, out, replies, *more):
    model = S.ScriptedModel(replies)
    args = [str(world.base), str(world.cases), str(out), "--tests", str(tested.base), *more, *options(world)]
    revise_cmd.main(args, model.open)
    return model


def answer_replays(world, tested, answer, out, misses):
    replay_cmd.main([str(answer / "kdir"), str(world.cases), str(out), *options(world)], miss_in(world, misses).open)
    return [str(world.cases), str(tested.base), str(out), "--config", str(world.config)]


def test_keep_takes_a_revision_that_gains_on_the_new_trials(world, tested, tmp_path, capsys):
    revise(world, tested, tmp_path / "answer", [REVISED])
    args = answer_replays(world, tested, tmp_path / "answer", tmp_path / "replays", {("run_earlier", 2): (0, 0, 9), ("run_new", 1): (0, 0, 9)})
    keep_cmd.main([*args, "--out", str(tmp_path / "keep.json"), "--finding", str(tmp_path / "finding.txt")])
    k = C.load(tmp_path / "keep.json")
    assert k["kept"] and k["counts"]["new"] == {"all": [3, 5, 6], "shown": [3, 3, 4], "held_out": [0, 2, 2]} and k["counts"]["earlier_1"]["all"] == [11, 11, 12]
    assert (k["base"]["version"], k["answer"]["version"]) == (1, 2) and "KEPT" in capsys.readouterr().out and not (tmp_path / "finding.txt").exists()


def test_keep_gives_no_verdict_without_every_result(world, tested, tmp_path):
    with pytest.raises(SystemExit, match="NO COUNT: 18 of 36 results are missing"):
        keep_cmd.main([str(world.cases), str(tested.base), str(tmp_path / "empty"), *options(world), "--out", str(tmp_path / "keep.json")])
    assert not (tmp_path / "keep.json").exists()


def test_keep_writes_a_finding_of_shown_trials_only(world, tested, tmp_path):
    revise(world, tested, tmp_path / "answer", [REVISED])
    lost = {("run_new", n): (0, 0, 9) for n in (0, 2, 3, 5)}  # 0 and 3 are shown, 2 and 5 held out
    args = answer_replays(world, tested, tmp_path / "answer", tmp_path / "replays", lost)
    keep_cmd.main([*args, "--finding", str(tmp_path / "finding.txt")])
    text = (tmp_path / "finding.txt").read_text()
    assert "- s3 (NEW): 3 -> 2 of 4" in text and "- s1 (EARLIER 1): 4 -> 4 of 4" in text and "LOST (2)" in text
    assert '"case": "s3_01"' in text and '"case": "s3_03"' in text and REVISED["notes"][0]["text"] in text
    assert not any(Path(d).name in text for d in C.trials_of(C.load(world.cases))) and "held" not in text and "THE CONDITION" not in text
    assert "a revision that holds the EARLIER sessions as v001 does, gains in the NEW sessions" in text


def test_keep_writes_no_finding_that_would_tell_a_held_out_result(world, tested, tmp_path, capsys):
    revise(world, tested, tmp_path / "answer", [REVISED])
    lost = {("run_new", n): (0, 0, 9) for n in (2, 5)}  # the shown trials gain (3 -> 4 of 4), the held-out ones do not (0 -> 0 of 2)
    args = answer_replays(world, tested, tmp_path / "answer", tmp_path / "replays", lost)
    keep_cmd.main([*args, "--finding", str(tmp_path / "finding.txt")])
    printed = capsys.readouterr().out
    assert "NOT KEPT: new, held_out: 0 -> 0 of 2" in printed and "no finding is written" in printed and not (tmp_path / "finding.txt").exists()


def test_a_finding_speaks_of_lost_cases_only_when_there_are_some(world, tested, tmp_path):
    revise(world, tested, tmp_path / "answer", [REVISED])
    for name, lost, asks in (("none", {1: (0, 0, 9), 2: (4, 0, 0), 5: (0, 0, 9)}, False), ("one", {0: (0, 0, 9), 1: (0, 0, 9), 2: (0, 0, 9)}, True)):
        misses = {("run_earlier", 2): (0, 0, 9), **{("run_new", n): m for n, m in lost.items()}}
        args = answer_replays(world, tested, tmp_path / "answer", tmp_path / name, misses)
        keep_cmd.main([*args, "--finding", str(tmp_path / f"{name}.txt")])
        text = (tmp_path / f"{name}.txt").read_text()
        assert f"LOST ({int(asks)})" in text and ("what took the lost cases outside" in text) is asks and "of that answer. " in text


def region_file(path, z):
    """A success region as wide as the records', with other limits in z."""
    path.write_text(json.dumps({"shape": "box", "bounds_mm": {**S.REGION["bounds_mm"], "z": z}}))
    return ["--region", f"ram={path}"]


def test_keep_judges_every_trial_by_the_region_given(world, tested, tmp_path):
    revise(world, tested, tmp_path / "answer", [REVISED])
    args = answer_replays(world, tested, tmp_path / "answer", tmp_path / "replays", {("run_new", 0): (0, 0, 2)})
    high, low = region_file(tmp_path / "high.json", [-7, 9]), region_file(tmp_path / "low.json", [-7, 1])
    keep_cmd.main([*args, "--out", str(tmp_path / "own.json")])
    own = C.load(tmp_path / "own.json")
    assert own["kept"] and own["region"] is None and own["counts"]["new"]["all"] == [3, 6, 6] and own["counts"]["earlier_1"]["all"] == [11, 12, 12]
    keep_cmd.main([*args, *high, "--out", str(tmp_path / "keep.json")])  # only the base's miss of 4 mm in x is outside now
    k = C.load(tmp_path / "keep.json")
    assert k["counts"]["new"] == {"all": [5, 6, 6], "shown": [4, 4, 4], "held_out": [1, 2, 2]} and k["counts"]["earlier_1"]["all"] == [12, 12, 12]
    assert k["kept"] and k["region"]["bounds_mm"]["z"] == [-7, 9]
    keep_cmd.main([*args, *low, "--out", str(tmp_path / "keep_low.json")])
    assert C.load(tmp_path / "keep_low.json")["counts"]["new"]["all"] == [3, 5, 6]  # 2 mm above the goal is outside now
    for other in ("rma", "latch"):  # no kind of the config, and a kind that these cases are not about
        with pytest.raises(SystemExit, match=f"--region is given for {other}, and the kind here is ram"):
            keep_cmd.main([*args, "--region", f"{other}={tmp_path / 'low.json'}"])


def test_keep_judges_the_finding_by_the_region_given(world, tested, tmp_path):
    revise(world, tested, tmp_path / "answer", [REVISED])
    args = answer_replays(world, tested, tmp_path / "answer", tmp_path / "replays", {("run_new", n): (0, 0, 2) for n in (0, 2, 3, 5)})
    keep_cmd.main([*args, *region_file(tmp_path / "low.json", [-7, 1]), "--finding", str(tmp_path / "finding.txt")])
    text = (tmp_path / "finding.txt").read_text()  # 2 mm above the goal is inside by the records, and outside by the region given
    lost = [json.loads(line) for line in text.splitlines() if line.startswith('{"case"')]
    assert "LOST (2)" in text and [x["case"] for x in lost] == ["s3_01", "s3_03"]
    assert [(x["test_v001"]["third_decision"]["inside"], x["test_earlier_answer"]["third_decision"]["inside"]) for x in lost] == [(True, False)] * 2


# ---------------------------------------------------------------------------
# revise
# ---------------------------------------------------------------------------


def test_revise_dry_holds_nothing_of_a_held_out_trial(world, tested, tmp_path):
    out = tmp_path / "answer"
    revise(world, tested, out, [], "--dry", "--side")
    text, images = (out / "dry_text.txt").read_text(), C.load(out / "dry_images.json")
    cases = C.load(world.cases)
    assert sorted(p.name for p in out.iterdir()) == ["dry_images.json", "dry_text.txt"] and "{" + "version" not in text
    rows = [json.loads(line) for line in text.split("in time order.\n")[-1].split("\n\nIMAGES")[0].splitlines()]
    shown = C.trials_of(cases, "shown")
    assert len(rows) == len(shown) == 12 and [r["session"] for r in rows] == ["s1"] * 4 + ["s2"] * 4 + ["s3"] * 4
    held = C.trials_of(cases, "held_out")
    assert not any(str(Path(p).parent) in held for p in images) and len(images) == 2 * 3 * 3  # 2 of a session, 2 wrist views and the side view
    told = {C.trial(d)["clearance_told"]["told_z"] for d in held}
    assert told == {0.14} and not any(C.trial(d)["clearance_told"]["told_z"] in told for d in shown)  # so a held-out case would show by its clearance
    assert {r["clearance_above_goal_mm"] for r in rows} == {99.0, 109.0, 87.0, 97.0} and "from 99 to 109 mm above the goal" in text
    assert all(str(Path(d).parent.parent) not in text for d in shown)


def test_revise_tells_new_and_earlier_cases_apart(world, tested, tmp_path):
    out = tmp_path / "answer"
    revise(world, tested, out, [], "--dry")
    text = (out / "dry_text.txt").read_text()
    rows = [json.loads(line) for line in text.split("in time order.\n")[-1].split("\n\nIMAGES")[0].splitlines()]
    new, old = rows[-4:], rows[0]
    assert "- s1 (EARLIER 1):" in text and "- s3 (NEW):" in text and "THE TESTS OF v001's LAST DECISION" in text
    assert [r["inside"] for r in new] == [False, True, True, False] and new[2]["inside_by"] == "the refused descent's target" and "ended" in new[2]
    assert new[2]["refused_target_error_mm"] == {"x": 0.0, "y": 0.0, "z": -6.0} and new[0]["third_decision"]["args"].keys() == {"dx", "dy", "down"}
    assert old["test_v001"]["third_decision"]["inside"] is True and "third_decision" not in old and "library" not in old
    assert "- s1 (EARLIER 1): taught goal 1, the versions of an online practice" in text and "- s2 (EARLIER 1): taught goal 2, library v001" in text
    assert "NEW and EARLIER" in text and "AND stay as accurate in the EARLIER ones" in text
    assert "do not fit one taught goal" in text and "Paragraphs 1 to 2 and the skills straight_route are shared" in text and "paragraphs 5 to 6 and the skills ram_finish" in text


def test_a_first_update_speaks_of_no_earlier_session(world, tmp_path):
    out, cases, again = tmp_path / "answer", tmp_path / "cases.json", world.root / "run_new_same_goal"
    for i in range(3):  # the same teaching with another library: a session of its own, the same goal
        S.make_trial(again / f"astra/adhoc/ram/trial_{i:03d}", "ram", (0.18, -0.39, 0.033), world.base, (0, 0, 9), 0.13, when=3500.0 + i, goal_at=3000.0, frozen=False)
    cases_cmd.main(["ram", str(cases), "--new", str(world.new), str(again)])
    replays = tmp_path / "base"
    replay_cmd.main([str(world.base), str(cases), str(replays), *options(world)], miss_in(world, {("run_new", 0): (0, 0, 9)}).open)
    revise_cmd.main([str(world.base), str(cases), str(out), "--tests", str(replays), "--dry", *options(world)], None)
    text = (out / "dry_text.txt").read_text()
    assert "EARLIER" not in text and "over those not given here. Otherwise the part of v001 stays." in text and "in all sessions at once. If" in text
    assert "- s1 (NEW): taught goal 1, library v001" in text and "- s2 (NEW): taught goal 1, the versions of an online practice" in text
    revise_cmd.main([str(world.base), str(cases), str(out), "--tests", str(replays), *options(world)], S.ScriptedModel([REVISED]).open)
    replay_cmd.main([str(out / "kdir"), str(cases), str(tmp_path / "revised"), *options(world)], miss_in(world, {("run_new", 1): (0, 0, 9)}).open)
    keep_cmd.main([str(cases), str(replays), str(tmp_path / "revised"), "--finding", str(tmp_path / "finding.txt"), *options(world)])
    finding = (tmp_path / "finding.txt").read_text()
    assert "EARLIER sessions" not in finding and "a revision that gains in the NEW sessions" in finding


def test_revise_judges_by_the_region_given(world, tested, tmp_path):
    out = tmp_path / "answer"
    revise(world, tested, out, [], "--dry", *region_file(tmp_path / "above.json", [5, 9]))  # the goal itself is outside
    text = (out / "dry_text.txt").read_text()
    rows = [json.loads(line) for line in text.split("in time order.\n")[-1].split("\n\nIMAGES")[0].splitlines()]
    assert [r["inside"] for r in rows[-4:]] == [True, False, False, False] and "inside_by" not in rows[-2]
    assert [r["test_v001"]["third_decision"]["inside"] for r in rows[:8]] == [False] * 8
    assert "inside the region 1 of 4." in text and "- s1, 4 cases: inside 0 of 4" in text and "- s2, 4 cases: inside 0 of 4" in text


def test_revise_stores_a_valid_answer(world, tested, tmp_path):
    out, side = tmp_path / "answer", S.skill("ram_side", ["dx"], "[mm(dx, 0, 0)]")
    model = revise(world, tested, out, [{**REVISED, "skills": [side]}])
    lib = K.current_library(out / "kdir")
    assert lib["version"] == 2 and lib["library"]["parent_version"] == 1 and "in both views, then its end" in lib["library"]["notes"]
    assert [s["name"] for s in lib["library"]["skills"]] == ["straight_route", "ram_finish", "ram_side"]
    assert (out / "kdir/library/v001.json").read_bytes() == (world.base / "library/v001.json").read_bytes()
    assert C.load(out / "split.json")["held_out"] == C.trials_of(C.load(world.cases), "held_out")
    assert model.instructions == ["You are Astra."] and model.timeout == 5400.0 and len(C.load(out / "turns.json")) == 1
    with pytest.raises(SystemExit, match="holds an answer already"):
        revise(world, tested, out, [REVISED])


@pytest.mark.parametrize("bad, why", [
    ({"notes": [{"paragraph": 3, "text": "LATCH: other."}]}, "paragraph 3 is outside this component's part (5 to 6"),
    ({"skills": [S.skill("straight_route", ["dx"], "[mm(dx, 0, 0)]")]}, "straight_route is not a skill of this component"),
    ({"skills": [S.skill("latch_new", ["dx"], "[mm(dx, 0, 0)]")]}, "begins with ram_"),
    ({"remove_skills": ["straight_route"]}, "remove_skills: straight_route"),
    ({"skills": [S.skill("ram_finish", ["dx"], "[mm(dx, 0, 'low')]")]}, "ram_finish"),
    ({"notes": [{"paragraph": 5, "text": "Sight the notch."}]}, 'must begin with "RAM:"'),
    ({"notes": [{"paragraph": 5, "text": "Sight the notch.\n\nRAM: its end."}]}, 'must begin with "RAM:"'),  # the first paragraph would be the latch's
    ({"notes": [{"paragraph": 6, "text": "Read the scale twice.\n\nLATCH: it stands beside the module."}]}, "begin these another way"),
    ({"notes": [{"paragraph": 6, "text": "The notch lies 60, 119 and 140 mm below the clearance height."}]}, "rule 2"),
    ({"notes": [{"paragraph": 6, "text": "After a 40 mm descent the finish ended high."}]}, "rule 1"),
    ({"notes": [{"paragraph": 6, "text": "The notch lies 119 mm below the clearance height."}]}, "rule 2"),
])
def test_revise_sends_a_bad_answer_back(world, tested, tmp_path, bad, why):
    out = tmp_path / "answer"
    model = revise(world, tested, out, [{**{"notes": [], "skills": [], "remove_skills": []}, **bad}, REVISED])
    turns = C.load(out / "turns.json")
    assert why in turns[0]["problems"][0] and why in turns[1]["text_sent"] and model.turns[1]["images"] == []
    assert not turns[1]["problems"] and K.current_library(out / "kdir")["version"] == 2


@pytest.mark.parametrize("text, taken", [("FAN: sight the hub.\n\nThe hub is round.", True), ("Sight the hub.\n\nFAN: the hub is round.", False)])
def test_the_first_section_of_a_kind_begins_with_its_mark(world, text, taken):
    fan = {"section": "FAN:", "skills": ["fan_"], "refused_descent_counts": False, "part": "a fan"}
    cfg = {**S.CONFIG, "kinds": {**S.CONFIG["kinds"], "fan": fan}}
    reply = {"notes": [{"paragraph": 0, "text": text}], "skills": [], "remove_skills": []}
    problems = revise_cmd.problems_of(reply, K.current_library(world.base)["library"], cfg, "fan", list(S.HOME), [119.0])
    assert problems == ([] if taken else ['notes: the first paragraph of this component\'s part must begin with "FAN:"'])


def test_an_answer_leaves_the_beginning_of_the_next_section(world):
    lib = K.current_library(world.base)["library"]  # paragraphs 3 and 4 are the latch's, 5 and 6 the ram's
    for text, taken in (("RAM: modules stand beside the latch.", False), ("The pads close on its shorter side.\n\nRAM: modules stand beside it.", False),
                        ("Beside the RAM: close on the shorter side.", True)):
        reply = {"notes": [{"paragraph": 4, "text": text}], "skills": [], "remove_skills": []}
        problems = revise_cmd.problems_of(reply, lib, S.CONFIG, "latch", list(S.HOME), [119.0])
        assert problems == [] if taken else "begin these another way" in problems[0] and "RAM: modules stand" in problems[0]


def test_revise_stores_nothing_after_three_bad_answers(world, tested, tmp_path):
    bad = {**REVISED, "remove_skills": ["straight_route"]}
    with pytest.raises(SystemExit, match="no valid revision in 3 attempts"):
        revise(world, tested, tmp_path / "answer", [bad] * 3)
    assert len(C.load(tmp_path / "answer" / "turns.json")) == 3 and not (tmp_path / "answer" / "kdir").exists()
    with pytest.raises(SystemExit, match="holds 3 answers with problems; give a new folder"):
        revise(world, tested, tmp_path / "answer", [REVISED])


def test_revise_can_be_started_again_after_a_request_without_a_reply(world, tested, tmp_path):
    with pytest.raises(TimeoutError):
        revise(world, tested, tmp_path / "answer", [TimeoutError("no reply")])
    revise(world, tested, tmp_path / "answer", [REVISED])
    assert K.current_library(tmp_path / "answer" / "kdir")["version"] == 2


def test_revise_can_be_started_again_after_a_second_turn_without_a_reply(world, tested, tmp_path, capsys):
    out, bad = tmp_path / "answer", {**REVISED, "remove_skills": ["straight_route"]}
    with pytest.raises(TimeoutError):
        revise(world, tested, out, [bad, TimeoutError("no reply")])
    with pytest.raises(SystemExit) as done:  # the request went out, so the auditor can ask about it
        audit_split.main([str(world.cases), str(out)])
    assert done.value.code == 0 and "1 turns" in capsys.readouterr().out
    revise(world, tested, out, [REVISED])
    turns = C.load(out / "turns.json")
    assert [(t["attempt"], bool(t["problems"])) for t in turns] == [(1, True), (1, False)] and turns[0]["text_sent"] == turns[1]["text_sent"]
    assert C.accepted(out)["reply"] == REVISED and K.current_library(out / "kdir")["version"] == 2


def test_revise_shows_a_replayed_move_without_numbers(world, tested, tmp_path):
    folder = tmp_path / "base"
    shutil.copytree(tested.base, folder)
    dirs = C.trials_of(C.load(world.cases), "shown")
    path, row = next((p, r) for p in sorted(folder.glob("run_*.json")) if (r := C.load(p))["trial_dir"] == dirs[0])
    reply = {**row["reply"], "decision": "MOVE", "skill_name": None, "skill_args": None}
    path.write_text(json.dumps({**row, "reply": reply, "computed_moves": [{"translation_m": None, "yaw_deg": None}], "moves": [], "refused": "move 1: no numbers"}))
    revise(world, SimpleNamespace(base=folder), tmp_path / "answer", [], "--dry")
    text = (tmp_path / "answer" / "dry_text.txt").read_text()
    decided = json.loads(text.split("in time order.\n")[-1].splitlines()[0])["test_v001"]["third_decision"]
    assert decided["refused"] and "planned_down_mm" not in decided


def test_revise_accepts_no_change_and_asks_for_tests_of_the_same_library(world, tested, tmp_path):
    revise(world, tested, tmp_path / "answer", [{"notes": [], "skills": [], "remove_skills": []}])
    assert not (tmp_path / "answer" / "kdir").exists()
    lib, cfg = K.current_library(world.base)["library"], C.load(world.config)
    old = {**lib, "notes": lib["notes"] + " After a 40 mm descent the finish ended high."}  # the last paragraph is the ram's: a sentence rule 1 refuses
    none = {"notes": [], "skills": [], "remove_skills": []}
    assert C.record_sentences(old, cfg, "ram") and revise_cmd.problems_of(none, old, cfg, "ram", list(S.HOME), {119.0}) == []
    other = tmp_path / "other"
    S.make_library(other)
    K.write_library(other, "x", [], {"kind": "result"}, 0.0)
    with pytest.raises(SystemExit, match="have no replay with v002"):
        revise_cmd.main([str(other), str(world.cases), str(tmp_path / "b"), "--tests", str(tested.base), *options(world)], None)


# ---------------------------------------------------------------------------
# assemble and audit_rebuild
# ---------------------------------------------------------------------------

LATCH = {"notes": [{"paragraph": 3, "text": "LATCH: sight the upper edge of the latch, then its corner.\n\nThe corner is rounded."}],
         "skills": [S.skill("latch_side", ["dx"], "[mm(dx, 0, 0)]")], "remove_skills": []}


@pytest.fixture(scope="module")
def answers(world, tested, tmp_path_factory):
    """A kept answer for the ram and one for the latch, each on the base: {kind: "ANSWER_DIR:KEEP.json"}. The latch's adds a paragraph,
    so the ram's section begins one paragraph later in a library that holds it."""
    root, out = tmp_path_factory.mktemp("answers"), {}
    run = root / "run_latch"
    for i in range(3):
        S.make_trial(run / f"astra/adhoc/latch/trial_{i:03d}", "latch", (0.15, -0.35, 0.025), world.base, (0, 0, 9), (0.12, 0.13, 0.14)[i], when=7000.0 + i, goal_at=6990.0)
    cases_cmd.main(["latch", str(root / "latch.json"), "--new", str(run)])
    replay_cmd.main([str(world.base), str(root / "latch.json"), str(root / "latch_base"), *options(world)], miss_in(world, {("run_latch", i): (0, 0, 9) for i in range(3)}).open)
    for kind, cases, base, reply in (("ram", world.cases, tested.base, REVISED), ("latch", root / "latch.json", root / "latch_base", LATCH)):
        answer, replays = root / kind, root / f"{kind}_replays"
        revise_cmd.main([str(world.base), str(cases), str(answer), "--tests", str(base), *options(world)], S.ScriptedModel([reply]).open)
        replay_cmd.main([str(answer / "kdir"), str(cases), str(replays), *options(world)], aim(world, {}).open)
        keep_cmd.main([str(cases), str(base), str(replays), "--out", str(root / f"keep_{kind}.json"), *options(world)])
        out[kind] = f"{answer}:{root / f'keep_{kind}.json'}"
    return SimpleNamespace(root=root, takes=out)


def paragraphs(lib):
    return C.F.note_paragraphs(lib["notes"])


def test_assemble_applies_two_answers_last_section_first(world, answers, tmp_path, capsys):
    out = tmp_path / "v2"
    assemble_cmd.main([str(world.base), str(out), "--take", answers.takes["latch"], answers.takes["ram"], *options(world)])
    lib = K.current_library(out)["library"]
    assert lib["version"] == 2 and [t["component"] for t in C.load(out / "COPY.json")["taken"]] == ["ram", "latch"]
    assert paragraphs(lib)[2:6] == ["LATCH: sight the upper edge of the latch, then its corner.", "The corner is rounded.", "The pads close on the shorter side of the latch.",
                                    REVISED["notes"][0]["text"]]
    assert [s["name"] for s in lib["skills"]] == ["straight_route", "ram_finish", "latch_side"]
    with pytest.raises(SystemExit) as done:
        assemble_cmd.main(["--check", str(out), *options(world)])
    assert done.value.code == 0 and "ALL PASS" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="exists"):  # nothing is written over
        assemble_cmd.main([str(world.base), str(out), "--take", answers.takes["ram"], *options(world)])


def test_assemble_takes_an_answer_of_an_older_base_and_audit_rebuild_follows_it(world, answers, tmp_path, capsys):
    first, second = tmp_path / "v2", tmp_path / "v3"
    assemble_cmd.main([str(world.base), str(first), "--take", answers.takes["latch"], *options(world)])
    assemble_cmd.main([str(first), str(second), "--take", answers.takes["ram"], *options(world)])  # made on v1: its section begins at 6 now, not at 5
    lib = K.current_library(second)["library"]
    assert lib["version"] == 3 and C.load(second / "COPY.json")["taken"][0]["shift"] == 1 and paragraphs(lib)[5] == REVISED["notes"][0]["text"]
    folders = [t.split(":")[0] for t in answers.takes.values()]
    given = [str(world.base), str(first), str(second), "--answers", *folders, "--runs", str(world.practice)]
    with pytest.raises(SystemExit) as done:
        audit_rebuild.main(given)
    printed = capsys.readouterr().out
    assert done.value.code == 0 and f"{second} v003: equal" in printed and f"[6] {folders[0]}: RAM: sight the notch" in printed
    path = second / "library" / "v003.json"  # a word that no reply holds
    path.write_text(path.read_text().replace("The corner is rounded.", "The corner is sharp."))
    with pytest.raises(SystemExit) as done:
        audit_rebuild.main(given)
    printed = capsys.readouterr().out
    assert done.value.code == 1 and "v003: DIFFERS" in printed and "[4] NO REPLY: The corner is sharp." in printed
    with pytest.raises(SystemExit) as done:
        assemble_cmd.main(["--check", str(second), *options(world)])
    printed = capsys.readouterr().out
    assert done.value.code == 1 and "FAIL  the library is the one COPY.json names" in printed and "FAIL  everything outside the parts of ram is the base's" in printed


def test_audit_rebuild_names_the_file_that_is_not_given(world, tmp_path, capsys):
    lib, trial = K.current_library(world.base)["library"], tmp_path / "run_p/astra/adhoc/ram/trial_000"
    S.make_trial(trial, "ram", (0.09, -0.42, 0.02), world.base, (0, 0, 0), 0.12, when=600.0, goal_at=590.0)
    (trial / "frontier_post_trial.json").write_text(json.dumps({"turns": [{"kind": "library", "problems": [], "reply": REVISED}]}))  # changes to v1
    (tmp_path / "kdir/library").mkdir(parents=True)
    revised = {**lib, "notes": lib["notes"].replace(paragraphs(lib)[4], REVISED["notes"][0]["text"])}
    for version, run_id, trial_id in ((2, "p", "p__astra__adhoc__ram__000"), (3, "by_hand", "by_hand__a_rule")):
        source = {"kind": "result", "run_id": run_id, "eval_trial_id": trial_id}
        (tmp_path / f"kdir/library/v{version:03d}.json").write_text(json.dumps({**revised, "version": version, "source": source}))
    with pytest.raises(SystemExit) as done:
        audit_rebuild.main([str(tmp_path / "kdir"), "--runs", str(tmp_path / "run_p")])
    printed = capsys.readouterr().out
    assert done.value.code == 1 and "v002: its base v001 is not in a given KDIR" in printed and "v003: its trial by_hand__a_rule is not under --runs" in printed
    with pytest.raises(SystemExit):
        audit_rebuild.main([str(tmp_path / "kdir"), str(world.base), "--runs", str(tmp_path / "run_p")])
    assert "v002: equal" in capsys.readouterr().out  # the base is found by its hash in another folder
    for kdirs in ([tmp_path / "typo"], [world.base, tmp_path / "typo"]):
        with pytest.raises(SystemExit, match="NOTHING CHECKED: no library in .*typo"):
            audit_rebuild.main([*map(str, kdirs), "--runs", str(world.practice)])


def test_assemble_refuses_an_answer_that_is_not_kept(world, answers, tmp_path):
    folder, keep_file = answers.takes["ram"].split(":")
    changed = {**C.load(keep_file), "kept": False, "failed": ["new, all: 5 -> 5 of 6, more asked"]}
    (tmp_path / "keep.json").write_text(json.dumps(changed))
    with pytest.raises(SystemExit, match="says not kept: new, all"):
        assemble_cmd.main([str(world.base), str(tmp_path / "out"), "--take", f"{folder}:{tmp_path / 'keep.json'}", *options(world)])
    (tmp_path / "other.json").write_text(json.dumps({**C.load(keep_file), "answer": {"version": 2, "sha256": "0" * 64}}))
    (tmp_path / "base.json").write_text(json.dumps({**C.load(keep_file), "base": {"version": 1, "sha256": "0" * 64}}))
    for name in ("other.json", "base.json"):  # a verdict on another answer, and one against another base
        with pytest.raises(SystemExit, match="is not about the library"):
            assemble_cmd.main([str(world.base), str(tmp_path / "out"), "--take", f"{folder}:{tmp_path / name}", *options(world)])
    assert not (tmp_path / "out").exists()


# ---------------------------------------------------------------------------
# freeze and count
# ---------------------------------------------------------------------------


@pytest.fixture
def regions(tmp_path, monkeypatch):
    """An active success region for the ram, taught in this test's own folder."""
    folder = tmp_path / "success_regions"
    (folder / "ram").mkdir(parents=True)
    (folder / "ram" / "r001.json").write_text(json.dumps({"id": "r001", "run_id": "x", **S.REGION}))
    monkeypatch.setattr(GP, "REGIONS_DIR", folder)
    return folder


def test_freeze_reports_a_changed_byte(world, regions, tmp_path, monkeypatch, capsys):
    kdir, config = tmp_path / "kdir", tmp_path / "experiment_b.json"
    shutil.copytree(world.base, kdir)
    shutil.copy(GP.B_CONFIG, config)
    monkeypatch.setattr(GP, "B_CONFIG", config)
    with pytest.raises(SystemExit, match="is not frozen"):
        freeze.main([str(kdir)])
    freeze.main([str(kdir), "--write", "--note", "the operator, after the audit"])
    with pytest.raises(SystemExit) as done:
        freeze.main([str(kdir)])
    assert done.value.code == 0 and "no difference" in capsys.readouterr().out
    record = C.load(kdir / "FROZEN.json")
    assert record["version"] == 1 and "rsi/keep.py" in record["program"] and record["regions"]["ram"]["file"] == "r001.json"
    path = kdir / "library" / "v001.json"
    path.write_text(path.read_text().replace("notch", "Notch", 1))
    (regions / "ram" / "r002.json").write_text((regions / "ram" / "r001.json").read_text())
    config.write_text(config.read_text() + "\n")  # it gives the region of a kind for which none was taught
    with pytest.raises(SystemExit) as done:
        freeze.main([str(kdir)])
    printed = capsys.readouterr().out
    assert done.value.code == 1 and "library: library/v001.json" in printed and "regions: ram" in printed and "program:" not in printed
    assert "config: experiment_b.json" in printed
    with pytest.raises(FileExistsError):
        freeze.main([str(kdir), "--write", "--note", "again"])


def test_count_judges_by_the_recorded_region_and_the_refused_descent(world, tmp_path, capsys):
    run = tmp_path / "run_new"
    shutil.copytree(world.new, run)
    (run / "astra/adhoc/ram/trial_001/operator_verdict.json").write_text(json.dumps({"verdict": "success"}))
    count_cmd.main([str(run), "--out", str(tmp_path / "count.md"), *options(world)])
    text = capsys.readouterr().out
    assert "== ram: inside 2 of 6" in text and "operator's successes 1" in text and "not counted: run_new trial_006: motion_fault" in text
    rows = {line.split()[2]: line.split()[8] for line in text.splitlines() if line.startswith("s1 ")}
    assert rows == {"000": "no", "001": "yes", "002": "no", "003": "aim", "004": "no", "005": "no"}  # 003: the refused descent aimed inside
    assert (tmp_path / "count.md").read_text().startswith("```\n== ram")
    wide = tmp_path / "wide.json"
    wide.write_text(json.dumps({"shape": "box", "bounds_mm": {"x": [-9, 9], "y": [-9, 9], "z": [-9, 9]}}))
    count_cmd.main([str(world.cases), "--region", f"ram={wide}", *options(world)])
    assert "== ram: inside 17 of 18" in capsys.readouterr().out  # a case file: every session of it


# ---------------------------------------------------------------------------
# audit_numbers and audit_split
# ---------------------------------------------------------------------------


def test_audit_numbers_finds_a_planted_height(world, tmp_path, capsys):
    lib = K.current_library(world.base)["library"]
    notes = lib["notes"] + "\n\nThe pads are 22.6 mm wide. Go down 99 mm from the clearance height."
    planted = S.skill("ram_side", ["dx"], "[mm(dx, 0, -0.0871 * 1000)]")
    path = Path(K.write_library(tmp_path / "kdir", notes, [*lib["skills"], planted], {"kind": "result"}, 0.0)["path"])
    audit_numbers.main([str(path), str(world.cases)])
    lines = capsys.readouterr().out.split("\n")
    at = {name: next(i for i, line in enumerate(lines) if line.split()[:1] == [name]) for name in ("22.6", "99", "0.0871")}
    assert "MATCH" not in lines[at["22.6"] + 1] and "MATCH" in lines[at["99"] + 1] and "below the clearance height told" in lines[at["99"] + 1]
    assert "ram_side, code line 4" in lines[at["0.0871"]] and "MATCH" in lines[at["0.0871"] + 1]


def test_audit_split_finds_a_planted_held_out_trial(world, answers, tmp_path, capsys):
    answer = Path(answers.takes["ram"].split(":")[0])
    with pytest.raises(SystemExit) as done:
        audit_split.main([str(world.cases), str(answer)])
    printed = capsys.readouterr().out
    assert done.value.code == 0 and "in time order sshssh" in printed and "held-out trials found: 0 of 6" in printed
    planted, turns = tmp_path / "planted", C.load(answer / "turns.json")
    planted.mkdir()
    held = world.new / "astra/adhoc/ram/trial_005"
    turns[0]["text_sent"] += json.dumps(C.xyz(C.trial(held)["final_vs_G"]))
    turns[0]["images"].append(str(world.earlier / "astra/adhoc/ram/trial_002/step_01_wrist_marked.png"))
    (planted / "turns.json").write_text(json.dumps(turns))
    with pytest.raises(SystemExit, match="NOTHING CHECKED: .*planted/split.json not found"):
        audit_split.main([str(world.cases), str(planted)])
    shutil.copy(answer / "split.json", planted / "split.json")
    with pytest.raises(SystemExit) as done:
        audit_split.main([str(world.cases), str(planted)])
    printed = capsys.readouterr().out
    assert done.value.code == 1 and "run_new/astra/adhoc/ram/trial_005: its numbers are written" in printed and "trial_002: an image is attached" in printed


# ---------------------------------------------------------------------------
# demo_skill
# ---------------------------------------------------------------------------

FRAMES = 40


def skill_answer(**changes):
    """An answer of six waypoints; ``changes``: {"w3_frame": 12} sets one field of one waypoint."""
    waypoints = [{"frame": f, "anchor": a, "gripper": g, "does": d} for f, a, g, d in (
        (0, "start", 120, "stays at the start pose"), (0, "start", 230, "closes on the part"), (10, "start", 230, "lifts the part"),
        (30, "base", 230, "carries it to the sorting place"), (30, "base", 0, "releases it"), (39, "base", 3, "lifts away"))]
    for key, value in changes.items():
        i, field = key[1:].split("_")
        waypoints[int(i)][field] = value
    return {"waypoints": waypoints, "notes": ""}


@pytest.fixture
def demo(tmp_path, regions):
    folder = tmp_path / "demo"
    folder.mkdir()
    rows = [{"frame": i, "t": round(i / 30, 4), "tcp_pose": [0.2 + 0.001 * i, -0.41, 0.06 + 0.002 * i, 3.14159, 0.0001 * i, 0.0],
             "joint_positions": [0.1 * k + 0.01 * i for k in range(6)], "gripper_pos": 3 + 5 * i} for i in range(FRAMES)]
    (folder / "demo.json").write_text(json.dumps({"episode": "synthetic", "fps": 30, "t0_unix": 1000.25, "image_frames": [0, 30, 39], "rows": rows}))
    return folder


def write_skill(world, demo, out, replies, *more):
    model = S.ScriptedModel(replies)
    demo_skill.main(["ram", str(demo), str(out), *more, *options(world)], model.open)
    return model


def test_demo_skill_writes_the_executors_file(world, demo, tmp_path):
    out = tmp_path / "skill"
    model = write_skill(world, demo, out, [skill_answer(w0_frame=5, w1_frame=5), skill_answer()])
    text, rows = model.turns[0]["text"], C.load(demo / "demo.json")["rows"]
    assert "The skill removes a RAM module." in text and "x from -2.0 to +2.0 mm along the jaw opening" in text and "z from -7.0 to +3.0 mm" in text
    assert "(14 rows)" in text and [Path(p).name for p in model.turns[0]["images"]][:3] == ["side_0000.png", "wrist_0000.png", "side_0030.png"]
    assert model.turns[1]["text"].startswith("Your answer cannot be used: the first waypoint must be frame 0.") and model.instructions[0].startswith("You write a code-based skill")
    back = list(csv.DictReader((out / "ram.csv").open()))
    assert list(back[0]) == demo_skill.HEADER and [int(r["gripper_pos"]) for r in back] == [120, 230, 230, 230, 0, 3]
    assert [float(back[2][k]) for k in ("tcp_x", "tcp_y", "tcp_z", "tcp_rx", "tcp_ry", "tcp_rz")] == rows[10]["tcp_pose"] and [float(back[3][f"j{k}"]) for k in range(6)] == rows[30]["joint_positions"]
    manifest = C.load(out / "manifest.json")
    assert C.load(out / "relative_count.json") == {"ram": 3} and manifest["files"]["ram.csv"] == C.sha256(out / "ram.csv") and manifest["attempt"] == 2


@pytest.mark.parametrize("changes, words", [
    ({"w3_frame": FRAMES}, "frames not in the demonstration"),
    ({"w3_frame": -1}, "frames not in the demonstration"),
    ({"w2_frame": 35}, "must not decrease"),
    ({"w0_frame": 2, "w1_frame": 2}, "the first waypoint must be frame 0"),
    ({f"w{i}_anchor": "start" for i in range(6)}, 'at least one "start" and one "base"'),
    ({"w2_anchor": "base", "w3_anchor": "start"}, 'every "start" waypoint must come before every "base"'),
    ({"w4_gripper": 256}, "gripper commands must be 0 to 255"),
])
def test_demo_skill_names_each_problem(changes, words):
    problems = demo_skill.check_reply(skill_answer(**changes), FRAMES)
    assert len(problems) == 1 and words in problems[0] and demo_skill.check_reply(skill_answer(), FRAMES) == []


def summary(out, keys):
    """The summary of frontier_skill_test over one test per key, from the starts in their order."""
    starts = [("centre", {"x": 0, "y": 0, "z": -2}), ("x-", {"x": -2, "y": 0, "z": -2}), ("z-", {"x": 0, "y": 0, "z": -4.9})]
    views = {name: f"after_{name}.png" for name in ("side", "wrist", "wrist_marked", "wrist_crop")}
    return {"kind": "ram", "csv_sha256": C.sha256(out / "ram.csv"), "attempts": [
        {"record": f"/runs/run_t/skill_test/adhoc/ram/trial_{i:03d}/skill_test.json", "start": {"number": i, "name": n, "offset_mm": o},
         "skill_outcome": "COMPLETED", "operator": {"key": k, "note": "slipped" if k != "1" else None, "views": views} if k != "-" else None}
        for i, ((n, o), k) in enumerate(zip(starts, keys), 1)]}


def test_demo_skill_is_written_again_from_its_tests(world, demo, tmp_path, capsys):
    first, second, tests = tmp_path / "first", tmp_path / "second", tmp_path / "summary.json"
    write_skill(world, demo, first, [skill_answer()])
    tests.write_text(json.dumps(summary(first, "131")))
    model = write_skill(world, demo, second, [skill_answer(w2_frame=12)], "--previous", str(first), "--tests", str(tests))
    text = model.turns[0]["text"]
    assert "THE SKILL AS IT IS NOW" in text and json.dumps(skill_answer()["waypoints"]) in text and text.count('"result"') == 3
    assert ('{"start": "x-", "start_offset_mm": {"x": -2, "y": 0, "z": -2}, "result": "the part is still on the board", "operator_note": "slipped", '
            '"executor": "COMPLETED", "images": {"side": 9, "wrist": 10}}') in text
    assert float(list(csv.DictReader((second / "ram.csv").open()))[2]["tcp_x"]) == pytest.approx(0.212)
    tests.write_text(json.dumps(summary(first, "111")))
    model = write_skill(world, demo, tmp_path / "third", [], "--previous", str(first), "--tests", str(tests))
    assert model.turns == [] and "every tested start succeeded; nothing is asked" in capsys.readouterr().out and not (tmp_path / "third").exists()
    with pytest.raises(SystemExit, match="is about another skill"):
        write_skill(world, demo, tmp_path / "third", [], "--previous", str(second), "--tests", str(tests))


def test_demo_skill_attaches_the_last_views_of_each_test(world, demo, tmp_path):
    first, tests = tmp_path / "first", tmp_path / "summary.json"
    write_skill(world, demo, first, [skill_answer()])
    tests.write_text(json.dumps(summary(first, "1-3")))  # the second start was not run: no outcome, no views
    turn = write_skill(world, demo, tmp_path / "second", [skill_answer()], "--previous", str(first), "--tests", str(tests)).turns[0]
    rows = [json.loads(line) for line in turn["text"].splitlines() if line.startswith('{"start"')]
    assert "THE IMAGES (6, attached in this order)" in turn["text"] and "These 4 images are attached after those of the demonstration" in turn["text"]
    assert [r["images"] for r in rows] == [{"side": 7, "wrist": 8}, {"side": 9, "wrist": 10}] and len(turn["images"]) == 10
    assert [Path(p).parts[-2:] for p in turn["images"][6:]] == [(t, f"after_{cam}.png") for t in ("trial_001", "trial_003") for cam in ("side", "wrist")]


def test_demo_skill_writes_no_skill_after_three_bad_answers(world, demo, tmp_path):
    with pytest.raises(SystemExit, match="no usable answer in 3 attempts"):
        write_skill(world, demo, tmp_path / "skill", [skill_answer(w4_gripper=300)] * 3)
    assert [p.name for p in (tmp_path / "skill").iterdir()] == ["turns.json"]

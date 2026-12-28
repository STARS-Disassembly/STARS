"""frontier_knowledge: the versioned library store, the lesson log, library validation and the skill sandbox (pure; no robot, no Astra)."""
from __future__ import annotations

import json
import math

import pytest

from frontier_disassembly import frontier_knowledge as K

TCP = [-0.08, -0.46, 0.18, math.pi, 0.0, 0.0]  # tool pointing down: tool x = base +x, tool z = base -z

STEP = '''def step_along_jaw(tcp, mm):
    x = tool_axes(tcp)["x"]
    return [{"translation_m": [x[0] * mm / 1000.0, x[1] * mm / 1000.0, x[2] * mm / 1000.0], "rotation_rotvec_rad": [0.0, 0.0, 0.0]}]
'''


def skill(code=STEP, name="step_along_jaw", params=("mm",), example=(("mm", 5.0),)):
    return {"name": name, "description": "d", "params": [{"name": p, "description": "p"} for p in params], "code": code,
            "example_args": [{"name": n, "value": v} for n, v in example]}


def library(*skills):
    return {"notes": "base +x is to the right in SIDE", "skills": list(skills) or [skill()]}


def test_a_good_skill_runs_with_tool_axes_and_its_arguments():
    assert K.validate_library(library(), TCP) == []
    moves = K.run_skill(skill(), TCP, {"mm": 10.0})
    assert moves == [{"translation_m": [pytest.approx(0.01), pytest.approx(0.0, abs=1e-12), pytest.approx(0.0, abs=1e-12)], "rotation_rotvec_rad": [0.0, 0.0, 0.0]}]
    axes = K.tool_axes(TCP)
    assert axes["x"] == pytest.approx([1, 0, 0], abs=1e-9) and axes["z"] == pytest.approx([0, 0, -1], abs=1e-9)


@pytest.mark.parametrize("code,expected", [
    ("import os\n" + STEP, "imports are not allowed"),
    (STEP.replace("x = tool_axes", "global g\n    x = tool_axes"), "global / nonlocal"),
    (STEP.replace("    return [", "    try:\n        pass\n    except:\n        pass\n    return ["), "try / except is not allowed"),
    (STEP.replace('tool_axes(tcp)["x"]', "tcp.__class__"), "underscore"),
    (STEP.replace("def step_along_jaw", "def other"), "no top-level function named"),
    (STEP.replace("(tcp, mm)", "(tcp, mm, extra)"), "parameters must be (tcp, mm)"),
    ("def step_along_jaw(tcp, mm)\n    return []", "does not parse"),
    (STEP.replace("return [", "return open('x') or ["), "NameError"),  # not an allowed builtin
    (STEP.replace('"rotation_rotvec_rad": [0.0, 0.0, 0.0]', '"rotation_rotvec_rad": [0.0, 0.0]'), "three finite numbers"),
    ("def step_along_jaw(tcp, mm):\n    return []", "1 to 6 moves"),
    ("def step_along_jaw(tcp, mm):\n    return [{'translation_m': [0, 0, mm / 0], 'rotation_rotvec_rad': [0, 0, 0]}]", "ZeroDivisionError"),
])
def test_each_rule_is_a_problem(code, expected):
    problems = K.validate_library(library(skill(code)), TCP)
    assert len(problems) == 1 and expected in problems[0], problems


def test_library_level_problems():
    assert "duplicate name" in " ".join(K.validate_library(library(skill(), skill()), TCP))
    assert "identifier" in K.validate_library(library(skill(name="_hidden")), TCP)[0]
    assert K.validate_library({"notes": 3, "skills": []}, TCP) == ["notes must be a string"]
    bad_examples = K.validate_library(library(skill(example=(("width", 1.0),))), TCP)
    assert "arguments ['width'] != declared parameters ['mm']" in bad_examples[0]


def test_a_runaway_skill_is_stopped_by_the_timer(monkeypatch):
    monkeypatch.setattr(K, "SKILL_TIMEOUT_S", 0.2)
    code = "def step_along_jaw(tcp, mm):\n    n = 0\n    while True:\n        n = n + abs(mm)\n"
    with pytest.raises(K.SkillError, match="exceeded 0.2 s"):
        K.run_skill(skill(code), TCP, {"mm": 1.0})


def test_store_versions_are_never_overwritten_and_the_highest_is_current(tmp_path):
    assert K.current_library(tmp_path) is None
    src = {"kind": "explore", "run_id": "r", "eval_trial_id": "t", "model": "m", "effort": "e"}
    first = K.write_library(tmp_path, "n1", [skill()], src, 1.0)
    second = K.write_library(tmp_path, "n2", [skill()], {**src, "kind": "reflect"}, 2.0)
    assert (first["version"], second["version"]) == (1, 2) and K.current_library(tmp_path)["library"]["notes"] == "n2"
    assert json.loads((tmp_path / "library" / "v001.json").read_text())["notes"] == "n1"  # v001 kept
    assert second["library"]["parent_version"] == 1 and second["library"]["source"]["kind"] == "reflect"
    assert K.same_library({"notes": "n2", "skills": [skill()]}, second["library"]) and not K.same_library({"notes": "x", "skills": []}, second["library"])


def test_the_latest_experience_line_per_component_gives_the_lessons(tmp_path):
    assert K.latest_lessons(tmp_path, "ram") is None
    lesson = {"situation": "s", "mistake": "none observed", "rule": "r"}
    K.append_experience(tmp_path, {"component": "ram", "lessons": [lesson]})
    K.append_experience(tmp_path, {"component": "cpu_fan", "lessons": [{**lesson, "rule": "fan"}]})
    K.append_experience(tmp_path, {"component": "ram", "lessons": [{**lesson, "rule": "r2"}, lesson]})
    assert [les["rule"] for les in K.latest_lessons(tmp_path, "ram")] == ["r2", "r"]
    assert K.latest_lessons(tmp_path, "cpu_fan")[0]["rule"] == "fan" and K.latest_lessons(tmp_path, "cpu") is None
    assert all(json.loads(line)["schema"] == K.EXPERIENCE_SCHEMA_ID for line in (tmp_path / "experience.jsonl").read_text().splitlines())


def test_an_alarm_up_to_the_cancel_is_a_skill_error_and_the_previous_handler_always_comes_back(monkeypatch):
    import signal

    def mine(signum, frame):  # the handler that was installed before run_skill
        raise AssertionError("must never be called by run_skill")

    real = signal.setitimer
    signal.signal(signal.SIGALRM, mine)
    try:
        assert K.run_skill(skill(), TCP, {"mm": 1.0}) and signal.getsignal(signal.SIGALRM) is mine  # success
        with pytest.raises(K.SkillError, match="raised ZeroDivisionError"):
            K.run_skill(skill(STEP.replace("mm / 1000.0", "mm / 0", 1)), TCP, {"mm": 1.0})
        assert signal.getsignal(signal.SIGALRM) is mine  # exception
        monkeypatch.setattr(K, "SKILL_TIMEOUT_S", 0.1)
        with pytest.raises(K.SkillError, match="exceeded 0.1 s"):
            K.run_skill(skill("def step_along_jaw(tcp, mm):\n    while True:\n        mm = mm + 1\n"), TCP, {"mm": 1.0})
        assert signal.getsignal(signal.SIGALRM) is mine  # timeout

        def alarm_at_cancel(which, seconds, *rest):  # the alarm is delivered just before the cancel: after the skill returned
            if seconds == 0:
                signal.getsignal(signal.SIGALRM)(signal.SIGALRM, None)
            return real(which, seconds, *rest)

        monkeypatch.setattr(signal, "setitimer", alarm_at_cancel)
        with pytest.raises(K.SkillError, match="exceeded 0.1 s"):
            K.run_skill(skill(), TCP, {"mm": 1.0})
        assert signal.getsignal(signal.SIGALRM) is mine
    finally:
        signal.signal(signal.SIGALRM, signal.SIG_DFL)


def test_huge_integers_are_skill_errors_and_library_problems_not_overflow():
    with pytest.raises(K.SkillError, match="every argument must be a finite number"):
        K.run_skill(skill(), TCP, {"mm": 2 ** 1100})
    with pytest.raises(K.SkillError, match="three finite numbers"):
        K.run_skill(skill("def step_along_jaw(tcp, mm):\n    return [{'translation_m': [2 ** 1100, 0, 0], 'rotation_rotvec_rad': [0, 0, 0]}]\n"), TCP, {"mm": 1.0})
    assert "every argument must be a finite number" in K.validate_library(library(skill(example=(("mm", 10 ** 400),))), TCP)[0]


def test_library_problems_checks_the_structure_without_running_anything():
    no_description = {k: v for k, v in skill().items() if k != "description"}
    assert K.library_problems(library(no_description)) == ["skill 1 (step_along_jaw): description must be a string"]
    assert K.library_problems(library(skill(code="while True:\n    pass\n"))) == ["skill 1 (step_along_jaw): the code defines no top-level function named 'step_along_jaw'"]
    assert K.library_problems(library()) == [] and K.library_problems([]) == ["the library must be an object with notes and skills"]

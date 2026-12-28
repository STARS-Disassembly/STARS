"""Knowledge directory of the frontier approach (levels 2 and 3): the versioned skill library, the lesson log, library validation and the
skill sandbox. Pure: no robot, no Astra.

    <knowledge>/library/v001.json, v002.json, ...   one file per version, never overwritten; the highest number is current
    <knowledge>/experience.jsonl                     one line per level-3 trial: the lesson list for that component after the trial

A skill is one pure Python function written by Astra::

    def name(tcp, <declared numeric params>):
        return [{"translation_m": [dx, dy, dz], "rotation_rotvec_rad": [rx, ry, rz]}, ...]   # 1 to 6 base-frame moves

It runs with only ``math``, ``tool_axes`` and a short list of builtins, under a 2 s timer (``signal.setitimer``, main thread only).
"""
from __future__ import annotations

import ast
import builtins
import hashlib
import json
import math
import os
import signal
from pathlib import Path
from typing import Any, Sequence

from .geometry import rotvec_to_matrix

LIBRARY_SCHEMA_ID, EXPERIENCE_SCHEMA_ID = "frontier_library.v1", "frontier_experience.v1"
SKILL_TIMEOUT_S, MAX_SKILL_MOVES = 2.0, 6
ALLOWED_BUILTINS = ("abs", "min", "max", "len", "range", "sum", "round", "float", "int", "bool", "list", "tuple", "dict", "zip", "enumerate", "sorted")


class SkillError(Exception):
    """A skill could not produce moves; the message is one line."""


class _SkillTimeout(BaseException):  # raised by the 2 s timer; skills may not contain try / except (code_problem)
    pass


# ---------------------------------------------------------------------------
# store
# ---------------------------------------------------------------------------


def _versions(kdir: Path) -> list[int]:
    d = Path(kdir) / "library"
    return sorted(int(p.stem[1:]) for p in d.glob("v[0-9][0-9][0-9]*.json") if p.stem[1:].isdigit()) if d.is_dir() else []


def current_library(kdir: Path) -> dict[str, Any] | None:
    """The highest version: {"version", "path", "sha256", "library": the file's content}, or None when there is none."""
    vs = _versions(kdir)
    if not vs:
        return None
    path = Path(kdir) / "library" / f"v{vs[-1]:03d}.json"
    data = path.read_bytes()
    return {"version": vs[-1], "path": str(path), "sha256": hashlib.sha256(data).hexdigest(), "library": json.loads(data)}


def write_library(kdir: Path, notes: str, skills: list[dict[str, Any]], source: dict[str, Any], created: float) -> dict[str, Any]:
    """Store notes + skills as the next version (exclusive create; nothing is overwritten). Returns what ``current_library`` returns."""
    vs = _versions(kdir)
    version = (vs[-1] if vs else 0) + 1
    path = Path(kdir) / "library" / f"v{version:03d}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {"schema": LIBRARY_SCHEMA_ID, "version": version, "created": created, "parent_version": vs[-1] if vs else None, "source": source,
            "notes": notes, "skills": skills}
    with path.open("x") as f:
        f.write(json.dumps(body, indent=2) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return current_library(kdir)


def same_library(a: dict[str, Any] | None, b: dict[str, Any] | None) -> bool:
    """Equal notes and skills (version, source and dates ignored)."""
    return a is not None and b is not None and (a.get("notes"), a.get("skills")) == (b.get("notes"), b.get("skills"))


def append_experience(kdir: Path, row: dict[str, Any]) -> Path:
    path = Path(kdir) / "experience.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps({"schema": EXPERIENCE_SCHEMA_ID, **row}) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return path


def latest_lessons(kdir: Path, component: str) -> list[dict[str, str]] | None:
    """The ``lessons`` of the LATEST experience line for this component (the model curates its own list), or None."""
    path = Path(kdir) / "experience.jsonl"
    if not path.is_file():
        return None
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    mine = [r for r in rows if r.get("component") == component]
    return mine[-1]["lessons"] if mine else None


# ---------------------------------------------------------------------------
# skills
# ---------------------------------------------------------------------------


def tool_axes(tcp: Sequence[float]) -> dict[str, list[float]]:
    """The tool-frame unit vectors in base coordinates (the columns of the TCP rotation); x is the jaw axis."""
    R = rotvec_to_matrix([float(v) for v in tcp[3:6]])
    return {axis: [float(R[0, i]), float(R[1, i]), float(R[2, i])] for i, axis in enumerate("xyz")}


def code_problem(skill: dict[str, Any]) -> str | None:
    """The static rules: parses; no import, global, nonlocal or try; no name or attribute starting with an underscore; defines a function
    named like the skill whose parameters are ``tcp`` and then exactly the declared params."""
    name, code = skill.get("name"), skill.get("code")
    if not isinstance(code, str):
        return "code must be a string"
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"code does not parse: {exc.msg} (line {exc.lineno})"
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return "imports are not allowed"
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            return "global / nonlocal are not allowed"
        if isinstance(node, ast.Try):  # a bare except would swallow the timer; CPython 3.10 never checks signals entering a try block
            return "try / except is not allowed (the 2 s limit must be able to stop the skill)"
        names = [getattr(node, "id", None), getattr(node, "attr", None), getattr(node, "arg", None)]
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.append(node.name)
        if any(isinstance(n, str) and n.startswith("_") for n in names):
            return "names and attributes starting with an underscore are not allowed"
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    if not fns:
        return f"the code defines no top-level function named {name!r}"
    a = fns[-1].args
    declared = [p.get("name") for p in skill.get("params") or []]
    if a.vararg or a.kwarg or a.kwonlyargs or [p.arg for p in a.posonlyargs + a.args] != ["tcp", *declared]:
        return f"the function's parameters must be (tcp, {', '.join(declared)})" if declared else "the function's only parameter must be tcp"
    return None


def _number(x: Any) -> bool:
    """A finite int or float; an integer too large for a float (``2**1100``, a 400-digit JSON literal) is not."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return False
    try:
        return math.isfinite(float(x))
    except OverflowError:
        return False


def _moves(out: Any) -> list[dict[str, list[float]]]:
    if not isinstance(out, (list, tuple)) or not 1 <= len(out) <= MAX_SKILL_MOVES:
        raise SkillError(f"must return a list of 1 to {MAX_SKILL_MOVES} moves, got {type(out).__name__}{'' if not isinstance(out, (list, tuple)) else f' of {len(out)}'}")
    moves = []
    for i, m in enumerate(out):
        if not isinstance(m, dict) or sorted(m) != ["rotation_rotvec_rad", "translation_m"]:
            raise SkillError(f"move {i + 1} must be a dict with exactly translation_m and rotation_rotvec_rad")
        vecs = []
        for key in ("translation_m", "rotation_rotvec_rad"):
            v = m[key]
            if not isinstance(v, (list, tuple)) or len(v) != 3 or not all(_number(x) for x in v):
                raise SkillError(f"move {i + 1} {key} must be three finite numbers")
            vecs.append([float(x) for x in v])
        moves.append({"translation_m": vecs[0], "rotation_rotvec_rad": vecs[1]})
    return moves


def run_skill(skill: dict[str, Any], tcp: Sequence[float], args: dict[str, Any]) -> list[dict[str, list[float]]]:
    """The skill's moves for this TCP and these arguments ({param: number}); SkillError with a one-line reason otherwise. An alarm that
    fires at any moment up to the timer's cancel becomes SkillError, and the previous SIGALRM handler is always restored."""
    name = skill.get("name")
    problem = code_problem(skill)
    if problem:
        raise SkillError(f"skill {name}: {problem}")
    declared = [p["name"] for p in skill["params"]]
    if sorted(args) != sorted(declared):
        raise SkillError(f"skill {name}: arguments {sorted(args)} != declared parameters {declared}")
    if not all(_number(v) for v in args.values()):
        raise SkillError(f"skill {name}: every argument must be a finite number")
    timed_out = f"exceeded {SKILL_TIMEOUT_S:g} s"
    fired, armed = [], [True]

    def alarm(signum: int, frame: Any) -> None:
        fired.append(True)
        if armed[0]:  # only while the skill may still run; a later alarm is noted (below), never raised outside run_skill
            raise _SkillTimeout

    env = {"__builtins__": {b: getattr(builtins, b) for b in ALLOWED_BUILTINS}, "math": math, "tool_axes": tool_axes}
    error, out = None, None
    previous = signal.signal(signal.SIGALRM, alarm)
    try:
        signal.setitimer(signal.ITIMER_REAL, SKILL_TIMEOUT_S)
        try:
            exec(compile(skill["code"], f"<skill {name}>", "exec"), env)  # noqa: S102 - checked by code_problem; restricted builtins
            out = env[name]([float(v) for v in tcp], **args)
        except _SkillTimeout:
            error = timed_out
        except Exception as exc:  # noqa: BLE001
            error = f"raised {type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}".rstrip(": ")
        armed[0] = False
    except _SkillTimeout:  # the alarm fired while an except clause above ran, before disarming
        error = timed_out
    finally:
        armed[0] = False
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    if error is None and fired:  # fired after the skill returned, before the cancel
        error = timed_out
    if error:
        raise SkillError(f"skill {name}: {error}")
    try:
        return _moves(out)
    except SkillError as exc:
        raise SkillError(f"skill {name}: {exc}") from None


def library_problems(lib: Any) -> list[str]:
    """The structure of a library without running anything: notes; per skill a unique identifier name, a description, params
    [{name, description}], code that passes the static rules, example_args [{name, value}]. Used for every stored library before use."""
    if not isinstance(lib, dict):
        return ["the library must be an object with notes and skills"]
    problems = [] if isinstance(lib.get("notes"), str) else ["notes must be a string"]
    skills = lib.get("skills")
    if not isinstance(skills, list):
        return problems + ["skills must be a list"]
    seen: set[str] = set()
    for i, s in enumerate(skills):
        name = s.get("name") if isinstance(s, dict) else None
        label = f"skill {i + 1} ({name})"
        if not isinstance(name, str) or not name.isidentifier() or name.startswith("_"):
            problems.append(f"{label}: the name must be a Python identifier not starting with an underscore")
        elif name in seen:
            problems.append(f"{label}: duplicate name")
        elif not isinstance(s.get("description"), str):
            problems.append(f"{label}: description must be a string")
        elif not isinstance(s.get("params"), list) or not all(isinstance(p, dict) and isinstance(p.get("name"), str) and p["name"].isidentifier()
                                                              and isinstance(p.get("description"), str) for p in s["params"]):
            problems.append(f"{label}: params must be a list of {{name, description}} with identifier names")
        elif not isinstance(s.get("example_args"), list) or not all(isinstance(a, dict) and "name" in a and "value" in a for a in s["example_args"]):
            problems.append(f"{label}: example_args must be a list of {{name, value}}")
        elif code_problem(s):
            problems.append(f"{label}: {code_problem(s)}")
        if isinstance(name, str):
            seen.add(name)
    return problems


def validate_library(lib: Any, tcp: Sequence[float]) -> list[str]:
    """Problems of a received library (empty = ok): ``library_problems``, then a dry run of every skill with the given TCP and its
    example_args that must return a well-formed move list (nothing is executed on any robot)."""
    problems = library_problems(lib)
    if problems:
        return problems
    for i, s in enumerate(lib["skills"]):
        try:
            run_skill(s, tcp, {a["name"]: a["value"] for a in s["example_args"]})
        except SkillError as exc:
            problems.append(f"skill {i + 1} ({s['name']}): {exc}")
    return problems

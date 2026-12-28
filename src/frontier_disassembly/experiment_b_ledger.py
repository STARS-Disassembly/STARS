"""Campaign ledger for Experiment B collection.

A small JSON file that accumulates, per (board, config, component) cell, how
many excursions each run completed or left incomplete, so a campaign spread
over many runs can tell how much of the per-cell budget remains. ``planned``
is recorded on each cell for reference only; nothing here enforces it.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Callable

from frontier_disassembly.cell import write_json

LEDGER_SCHEMA = "experiment_b_ledger.v1"
LEDGER_NAME = "CAMPAIGN_LEDGER.json"


def cell_key(board_id: str, config_id: str, component: str) -> str:
    return f"{board_id}|{config_id}|{component}"


def load_ledger(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read the ledger; a missing file is an empty ledger."""
    p = Path(path)
    if not p.exists():
        return {"schema": LEDGER_SCHEMA, "cells": {}}
    data = json.loads(p.read_text())
    if data.get("schema") != LEDGER_SCHEMA:
        raise ValueError(f"{p}: expected schema {LEDGER_SCHEMA!r}, found {data.get('schema')!r}")
    return data


def record_run(
    path: str | os.PathLike[str],
    *,
    board_id: str,
    config_id: str,
    component: str,
    run_id: str,
    mode: str,
    planned_per_cell: int,
    completed: int,
    incomplete: int,
    clock: Callable[[], float] = time.time,
) -> dict[str, Any]:
    """Upsert one run's counts into its cell and write the ledger atomically.

    Recording the same ``run_id`` again replaces that run's numbers; the cell
    totals are always the sum over its runs. Returns the updated cell.
    """
    ledger = load_ledger(path)
    key = cell_key(board_id, config_id, component)
    cell = ledger["cells"].setdefault(
        key,
        {"board_id": board_id, "config_id": config_id, "component": component, "runs": []},
    )
    cell["planned"] = planned_per_cell
    entry = {"run_id": run_id, "mode": mode, "completed": completed, "incomplete": incomplete, "at": clock()}
    runs = cell["runs"]
    for i, run in enumerate(runs):
        if run["run_id"] == run_id:
            runs[i] = entry
            break
    else:
        runs.append(entry)
    cell["completed"] = sum(r["completed"] for r in runs)
    cell["incomplete"] = sum(r["incomplete"] for r in runs)
    write_json(path, ledger)
    return cell


def record_removal(
    path: str | os.PathLike[str],
    *,
    board_id: str,
    config_id: str,
    component: str,
    ok: bool,
    skill: str,
    info: dict[str, Any],
    clock: Callable[[], float] = time.time,
) -> dict[str, Any]:
    """Write the outcome of the automatic version's skill removal as the cell's ``removal``; a retry replaces it."""
    ledger = load_ledger(path)
    cell = ledger["cells"].setdefault(
        cell_key(board_id, config_id, component),
        {"board_id": board_id, "config_id": config_id, "component": component, "runs": []},
    )
    cell["removal"] = {"ok": ok, "skill": skill, "info": info, "at": clock()}
    write_json(path, ledger)
    return cell


def remaining(ledger: dict[str, Any], key: str, planned_per_cell: int) -> int:
    """Completed excursions still owed to a cell, never below zero."""
    done = ledger["cells"].get(key, {}).get("completed", 0)
    return max(0, planned_per_cell - done)

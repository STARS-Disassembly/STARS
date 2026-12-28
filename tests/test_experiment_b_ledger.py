# tests/test_experiment_b_ledger.py
import json, pytest
from frontier_disassembly import experiment_b_ledger as L

def test_ledger_upserts_cells_and_replaces_a_rerun(tmp_path):
    p = tmp_path / L.LEDGER_NAME
    assert L.load_ledger(p) == {"schema": L.LEDGER_SCHEMA, "cells": {}}
    L.record_run(p, board_id="boardA", config_id="p01", component="ram", run_id="r1", mode="approach", planned_per_cell=150, completed=40, incomplete=2, clock=lambda: 1.0)
    L.record_run(p, board_id="boardA", config_id="p01", component="ram", run_id="r2", mode="approach", planned_per_cell=150, completed=50, incomplete=0, clock=lambda: 2.0)
    cell = L.record_run(p, board_id="boardA", config_id="p01", component="ram", run_id="r2", mode="approach", planned_per_cell=150, completed=55, incomplete=1, clock=lambda: 3.0)
    assert cell["completed"] == 95 and cell["incomplete"] == 3 and [r["run_id"] for r in cell["runs"]] == ["r1", "r2"]
    led = L.load_ledger(p)
    assert L.remaining(led, L.cell_key("boardA", "p01", "ram"), 150) == 55 and L.remaining(led, "boardB|p01|ram", 150) == 150

def test_wrong_schema_is_refused(tmp_path):
    p = tmp_path / L.LEDGER_NAME; p.write_text(json.dumps({"schema": "other", "cells": {}}))
    with pytest.raises(ValueError): L.load_ledger(p)

def test_record_removal_writes_the_cell_removal_and_keeps_the_run_counts(tmp_path):
    p = tmp_path / L.LEDGER_NAME
    L.record_run(p, board_id="boardA", config_id="p01", component="ram", run_id="r1", mode="approach", planned_per_cell=300, completed=300, incomplete=0, clock=lambda: 1.0)
    cell = L.record_removal(p, board_id="boardA", config_id="p01", component="ram", ok=False, skill="ram", info={"grasp_verified": False, "grasp_actual": 231}, clock=lambda: 2.0)
    assert cell["removal"] == {"ok": False, "skill": "ram", "info": {"grasp_verified": False, "grasp_actual": 231}, "at": 2.0}
    L.record_removal(p, board_id="boardA", config_id="p01", component="ram", ok=True, skill="ram", info={"grasp_verified": True}, clock=lambda: 3.0)
    led = L.load_ledger(p)
    cell = led["cells"]["boardA|p01|ram"]
    assert cell["removal"]["ok"] is True and cell["removal"]["at"] == 3.0 and cell["completed"] == 300 and L.remaining(led, "boardA|p01|ram", 300) == 0

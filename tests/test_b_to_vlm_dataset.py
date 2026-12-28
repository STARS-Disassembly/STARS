import json
from pathlib import Path

import pytest
from PIL import Image

from frontier_disassembly import b_to_vlm_dataset as v

CFG = {
    "schema_version": "experiment_b.v2",
    "components": {
        "cpu_fan": {"intervals_mm": {"x": [-5.0, 5.0], "y": [-8.0, 8.0], "z": [0.0, 0.0]}},
        "ram": {"strip": {"long_axis_tool": "y", "half_length_mm": 30.0, "half_width_mm": 5.0, "z_mm": [0.0, 0.0]}},
    },
}


@pytest.fixture
def cfg_path(tmp_path):
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps(CFG))
    return p


def bounds(comp):
    return v.region_bounds(CFG, comp)


def err(x, y, z):
    return {"x": x, "y": y, "z": z}


def test_ready_inside_box():
    assert v.label(err(1.0, -2.0, 0.0), bounds("cpu_fan"), 0.5) == "READY"


@pytest.mark.parametrize("e,expected", [
    (err(6.0, 0.0, 0.0), "NOT_READY <10mm +x"),
    (err(0.0, -15.0, 0.0), "NOT_READY 10-20mm -y"),
    (err(-25.0, 3.0, 0.0), "NOT_READY 20-40mm -x"),
    (err(0.0, 45.0, 0.0), "NOT_READY >40mm +y"),
    (err(0.0, 9.0, 7.0), "NOT_READY 10-20mm +y up"),
    (err(0.0, 9.0, 5.0), "NOT_READY 10-20mm +y"),  # up only when z > 5
])
def test_not_ready_bins_directions_up(e, expected):
    assert v.label(e, bounds("cpu_fan"), 0.5) == expected


def test_ram_strip_region():
    b = bounds("ram")
    assert v.label(err(1.0, 25.0, 0.0), b, 0.5) == "READY"  # along the long axis
    assert v.label(err(1.0, 35.0, 0.0), b, 0.5) == "NOT_READY 20-40mm +y"
    assert v.label(err(7.0, 0.0, 0.0), b, 0.5) == "NOT_READY <10mm +x"  # across the strip


def test_region_tolerance_absorbs_measurement_noise():
    assert v.label(err(0.0, 0.0, -0.05), bounds("cpu_fan"), 0.5) == "READY"
    assert v.label(err(0.0, 0.0, -1.0), bounds("cpu_fan"), 0.5) == "NOT_READY <10mm +x"
    assert v.label(err(0.0, 0.0, -0.05), bounds("cpu_fan"), 0.0) == "NOT_READY <10mm +x"


def png(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (4, 4)).save(path)


def record(i, component, e, *, world_mode="live", images=True):
    r = {
        "schema_version": "judge_capture.v1", "sample_id": f"s_kf{i:04d}", "component": component, "board_id": "boardA",
        "phase": "b_hold_at_goal", "settled": True, "moving": False, "timestamp": 1000.0 + i,
        "images": {f"{view}_native": {"path": f"native/frame_{i:04d}_{view}.png"} for view in ("wrist", "base")},
        "geometry": {"error_mm_tool": e} if e is not None else {},
        "provenance": {"world_mode": world_mode},
    }
    return r


def make_episode(root, config_id, component, records, *, missing=()):
    ep = root / config_id / f"collect_20000101_000000_{component}_e0000" / component / "episode_0101_000000"
    ep.mkdir(parents=True)
    for i, r in enumerate(records):
        for view in ("wrist", "base"):
            if (i, view) not in missing:
                png(ep / r["images"][f"{view}_native"]["path"])
    (ep / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    return ep


@pytest.fixture
def raw(tmp_path):
    root = tmp_path / "b_raw"
    make_episode(root, "config_001", "cpu_fan", [
        record(0, "cpu_fan", err(1.0, 1.0, 0.0)),
        record(1, "cpu_fan", err(0.0, -15.0, 0.0)),
        record(2, "cpu_fan", err(0.0, 0.0, 0.0)),  # base image missing
        record(3, "cpu_fan", None),  # no geometry
        record(4, "cpu_fan", err(0.0, 0.0, 0.0), world_mode="sim"),
    ], missing={(2, "base")})
    make_episode(root, "config_002", "ram", [
        record(0, "ram", err(1.0, 25.0, 0.0)),
        record(1, "ram", err(0.0, 0.0, 12.0)),
    ])
    return root


def run(raw, cfg_path, out, *extra):
    assert v.main(["--root", str(raw), "--config", str(cfg_path), "--out", str(out), *extra]) == 0
    return json.loads((out / "report.json").read_text())


def read_jsonl(p):
    return [json.loads(line) for line in p.read_text().splitlines()]


def test_export_split_rows_and_report(raw, cfg_path, tmp_path):
    out = tmp_path / "out"
    rep = run(raw, cfg_path, out)
    train, val, infer = (read_jsonl(out / n) for n in ("train.jsonl", "val.jsonl", "infer_val.jsonl"))
    assert [r["messages"][1]["content"] for r in train] == ["READY", "NOT_READY 10-20mm -y"]
    assert [r["messages"][1]["content"] for r in val] == ["READY", "NOT_READY 10-20mm +x up"]
    assert {r["meta"]["config_id"] for r in train} == {"config_001"} and {r["meta"]["config_id"] for r in val} == {"config_002"}
    for r in train + val:
        user = r["messages"][0]
        assert user["role"] == "user" and user["content"].count("<image>") == 2
        assert user["content"].startswith("<image><image>Component: ")
        assert len(r["images"]) == 2 and all(Path(p).is_absolute() and Path(p).is_file() for p in r["images"])
        assert r["images"][0].endswith("_base.png") and r["images"][1].endswith("_wrist.png")
        assert set(r["meta"]) == {"component", "config_id", "board_id", "phase", "settled", "moving", "distance_mm", "error_mm_tool", "sample_id", "timestamp"}
    assert train[1]["meta"]["distance_mm"] == 15.0
    assert len(infer) == len(val)
    for r, full in zip(infer, val):
        assert r["messages"] == [full["messages"][0]] and r["images"] == full["images"]
    assert rep["rows"] == {"train": 2, "val": 2, "total": 4}
    assert rep["skipped"] == {"missing_image": 1, "missing_geometry": 1, "not_live": 1}
    assert rep["counts"]["val"]["ram"] == {"READY": 1, "NOT_READY 10-20mm +x up": 1}
    assert rep["image_order"] == ["base_native", "wrist_native"]
    assert rep["val_configs"] == ["config_002"] and "created_at" in rep and rep["config"] == str(cfg_path)


def test_val_configs_override(raw, cfg_path, tmp_path):
    rep = run(raw, cfg_path, tmp_path / "out", "--val-configs", "config_001")
    assert rep["rows"] == {"train": 2, "val": 2, "total": 4}
    assert set(rep["counts"]["val"]) == {"cpu_fan"} and set(rep["counts"]["train"]) == {"ram"}


def test_dry_run_writes_only_report(raw, cfg_path, tmp_path):
    out = tmp_path / "out"
    rep = run(raw, cfg_path, out, "--dry-run")
    assert sorted(p.name for p in out.iterdir()) == ["report.json"]
    assert rep["dry_run"] is True and rep["rows"]["total"] == 4


def test_limit(raw, cfg_path, tmp_path):
    rep = run(raw, cfg_path, tmp_path / "out", "--limit", "1")
    assert rep["rows"]["total"] == 1

# tests/test_experiment_b_keyframes.py
import hashlib, time
import numpy as np, pytest
from PIL import Image
from frontier_disassembly import experiment_b_keyframes as K

def _frame(seed=0): return np.random.default_rng(seed).integers(0, 255, size=(720, 1280, 3), dtype=np.uint8)

@pytest.mark.parametrize("fmt,ext", [("png", ".png"), ("jpeg95", ".jpg")])
def test_encode_writes_file_and_returns_its_sha(tmp_path, fmt, ext):
    path = tmp_path / f"frame_0000_wrist{ext}"; sha = K.encode_native(_frame(), path, fmt)
    with Image.open(path) as img:
        assert sha == hashlib.sha256(path.read_bytes()).hexdigest() and img.size == (1280, 720)
        if fmt == "png": assert np.array_equal(np.asarray(img), _frame())

def test_encode_refuses_non_native_shapes(tmp_path):
    with pytest.raises(ValueError): K.encode_native(np.zeros((480, 640, 3), np.uint8), tmp_path / "x.png", "png")

def test_policy_picks_per_hold_instants_and_a_cadence_on_moves():
    pol = K.KeyframePolicy(per_hold=3, every_s=0.5)
    pol.start_segment("hold", 1.0, t0=100.0)
    picks = [t for t in np.arange(100.0, 101.0, 1 / 30) if pol.is_keyframe(float(t))]
    assert len(picks) == 3 and picks[0] >= 100.0 + 1 / 6 and picks[1] >= 100.5 and picks[2] >= 100.0 + 5 / 6
    pol.start_segment("move", None, t0=200.0)
    picks = [t for t in np.arange(200.0, 202.0, 1 / 30) if pol.is_keyframe(float(t))]
    assert len(picks) == 4 and picks[0] == 200.0 and all(b - a >= 0.5 - 1e-9 for a, b in zip(picks, picks[1:]))

def test_writer_runs_off_thread_pairs_files_and_keeps_state(tmp_path):
    w = K.KeyframeWriter("png", tmp_path / "staging"); w.start()
    for i in (4, 9): w.submit(i, 1000.0 + i / 30, _frame(i), _frame(100 + i), {"joint_positions": [i] * 6, "gripper_pos": 141})
    out = w.finish()
    assert out["written"] == 2 and out["failed"] == 0 and [f["index"] for f in out["files"]] == [4, 9]
    f = out["files"][0]; assert f["wrist_file"] == "frame_0004_wrist.png" and f["base_file"] == "frame_0004_base.png" and f["state"]["gripper_pos"] == 141
    assert np.array_equal(np.asarray(Image.open(tmp_path / "staging" / f["wrist_file"])), _frame(4))
    ep = tmp_path / "episode"; ep.mkdir(); assert w.move_into(ep) == ep / "native" and len(list((ep / "native").glob("*.png"))) == 4

def test_queue_overflow_and_unwritable_target_are_counted_failures(tmp_path):
    w = K.KeyframeWriter("png", tmp_path / "s", queue_max=1)          # not started: nothing drains
    t0 = time.monotonic()
    for i in range(4): w.submit(i, float(i), _frame(), _frame(), {})
    assert time.monotonic() - t0 < 1.0 and w.failed == 3
    w.start(); out = w.finish(); assert out["failed"] == 3 and out["written"] == 1
    bad = tmp_path / "file"; bad.write_text("x")
    w2 = K.KeyframeWriter("png", bad / "staging"); w2.start(); w2.submit(0, 0.0, _frame(), _frame(), {}); assert w2.finish()["failed"] == 1

def test_join_timeout_is_a_counted_failure(tmp_path, monkeypatch):
    real = K.encode_native
    monkeypatch.setattr(K, "encode_native", lambda *a: (time.sleep(0.5), real(*a))[1])
    w = K.KeyframeWriter("png", tmp_path / "s"); w.start(); w.submit(0, 0.0, _frame(), _frame(), {})
    assert w.finish(timeout_s=0.05)["failed"] == 1

def test_hold_frame_passing_several_instants_fires_once():
    pol = K.KeyframePolicy(per_hold=3, every_s=0.5); pol.start_segment("hold", 1.0, t0=0.0)
    assert [pol.is_keyframe(t) for t in (0.0, 0.6, 0.7, 0.9, 5.0)] == [False, True, False, True, False]

def test_move_into_works_with_no_pair_written(tmp_path):
    w = K.KeyframeWriter("png", tmp_path / "s"); w.start(); assert w.finish()["written"] == 0
    ep = tmp_path / "episode"; ep.mkdir(); assert w.move_into(ep).is_dir()

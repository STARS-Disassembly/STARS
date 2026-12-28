"""Fixed same-frame wrist ROI (experiment B third view). CPU only."""
from __future__ import annotations

import hashlib

import numpy as np
import pytest
from PIL import Image

from frontier_disassembly import experiment_b_roi as R


def native_frame(h: int = 720, w: int = 1280, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, size=(h, w, 3), dtype=np.uint8)


def test_constants_match_operator_corners():
    assert R.WRIST_ROI_BBOX_XYXY == (555, 95, 1180, 450)
    assert set(R.WRIST_ROI_CORNERS_XY) == {(555, 95), (555, 450), (1180, 95), (1180, 450)}
    assert R.WRIST_ROI_SLICE == "wrist[95:450,555:1180]"
    assert R.ORIGINAL_VIEW_ORDER == ("base", "wrist") and R.THIRD_VIEW_ORDER_INDEX == 2


def test_1280x720_gives_625x355_equal_to_the_slice_with_full_meta():
    f = native_frame()
    crop, meta = R.crop_wrist_roi(f)
    assert crop.shape == (355, 625, 3) and crop.dtype == np.uint8
    assert np.array_equal(crop, f[95:450, 555:1180])
    assert meta == {
        "bbox_xyxy": [555, 95, 1180, 450],
        "slice": "wrist[95:450,555:1180]",
        "native_shape": [720, 1280, 3],
        "out_shape": [355, 625],
        "source": "same_native_wrist_frame",
        "resize": "none",
        "corners": [[555, 95], [555, 450], [1180, 95], [1180, 450]],
    }


def test_corner_pixels_map_exactly_with_half_open_bounds():
    f = np.zeros((720, 1280, 3), dtype=np.uint8)
    f[95, 555] = (1, 2, 3)      # top-left, inside
    f[449, 1179] = (4, 5, 6)    # bottom-right, last inside pixel
    f[95, 1179] = (7, 8, 9)
    f[449, 555] = (10, 11, 12)
    f[450, 1180] = (200, 200, 200)  # the corner coordinate itself is EXCLUDED (half-open)
    f[94, 555] = (201, 0, 0)
    f[95, 554] = (0, 201, 0)
    crop, _ = R.crop_wrist_roi(f)
    assert tuple(crop[0, 0]) == (1, 2, 3) and tuple(crop[354, 624]) == (4, 5, 6)
    assert tuple(crop[0, 624]) == (7, 8, 9) and tuple(crop[354, 0]) == (10, 11, 12)
    assert crop.max() <= 12  # nothing outside the rectangle leaked in


@pytest.mark.parametrize("shape", [(1080, 1920, 3), (721, 1280, 3), (720, 1281, 3), (450, 1180, 3)])
def test_any_native_shape_other_than_1280x720_is_refused_no_scaling(shape):
    with pytest.raises(ValueError, match="declared native 1280x720"):
        R.crop_wrist_roi(np.zeros(shape, dtype=np.uint8))


@pytest.mark.parametrize("shape", [(449, 1280, 3), (720, 1179, 3), (480, 640, 3), (256, 256, 3), (0, 0, 3)])
def test_frame_that_cannot_contain_the_rectangle_is_refused_not_padded(shape):
    with pytest.raises(ValueError, match="cannot contain the full ROI"):
        R.crop_wrist_roi(np.zeros(shape, dtype=np.uint8))


@pytest.mark.parametrize(
    "arr",
    [np.zeros((720, 1280), dtype=np.uint8), np.zeros((720, 1280, 4), dtype=np.uint8), np.zeros((720, 1280, 3), dtype=np.float32), np.zeros((720, 1280, 3), dtype=np.uint16), np.zeros((1, 720, 1280, 3), dtype=np.uint8)],
)
def test_wrong_shape_or_dtype_is_refused(arr):
    with pytest.raises(ValueError):
        R.crop_wrist_roi(arr)


def test_input_array_is_not_modified_and_crop_is_an_independent_copy():
    f = native_frame(seed=5)
    before = f.copy()
    crop, _ = R.crop_wrist_roi(f)
    crop[:] = 0
    assert np.array_equal(f, before)


def test_png_round_trips_byte_exactly_and_sha_matches(tmp_path):
    f = native_frame(seed=7)
    out = tmp_path / "images" / "native" / "s0001__wrist_roi.png"
    rec = R.save_wrist_roi_png(f, out, tmp_path)
    assert rec["path"] == "images/native/s0001__wrist_roi.png"
    assert (rec["width"], rec["height"]) == (625, 355)
    assert rec["sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    back = np.asarray(Image.open(out))
    assert back.shape == (355, 625, 3) and np.array_equal(back, f[95:450, 555:1180])
    assert rec["bbox_xyxy"] == [555, 95, 1180, 450] and rec["resize"] == "none" and rec["source"] == "same_native_wrist_frame"


def test_png_save_of_a_too_small_frame_writes_nothing(tmp_path):
    out = tmp_path / "x.png"
    with pytest.raises(ValueError):
        R.save_wrist_roi_png(np.zeros((480, 640, 3), dtype=np.uint8), out, tmp_path)
    assert not out.exists()


def test_third_view_description_is_consistent_with_constants():
    d = R.third_view_description()
    assert d["name"] == "wrist_roi" and d["order_index"] == 2 and d["original_view_order"] == ["base", "wrist"]
    assert d["bbox_xyxy"] == [555, 95, 1180, 450] and d["out_shape_hw"] == [355, 625] and d["native_shape_required"] == [720, 1280, 3]
    assert d["stored_shape_hw"] == [256, 256] and d["resize"].startswith("the crop is resized to stored_shape_hw (PIL LANCZOS")
    assert "run_collection.py FrameRecorder._build_frame" in d["taken_at"]
    assert "frozen A VLA" in d["scope"]


def test_the_stored_roi_is_the_export_resize_of_the_crop_and_resizing_it_again_changes_nothing():
    """A collected frame stores the third view at the policy size. The training pixels must be what they were when the
    export resized the 355x625 crop, and the export's own resize must be the identity on a frame already stored at 256x256."""
    rng = np.random.default_rng(0)
    native = rng.integers(0, 256, size=(720, 1280, 3), dtype=np.uint8)
    crop, _ = R.crop_wrist_roi(native)
    stored = R.resize_wrist_roi(crop)
    export = lambda a: np.array(Image.fromarray(a).resize((256, 256), Image.LANCZOS))  # noqa: E731 - b_to_lerobot.to_frame's call
    assert stored.shape == (256, 256, 3) == (*R.WRIST_ROI_STORED_SHAPE, 3) and stored.dtype == np.uint8
    assert np.array_equal(stored, export(crop)) and np.array_equal(export(stored), stored)
    assert stored.nbytes / crop.nbytes < 0.30  # 196,608 of 665,625 bytes


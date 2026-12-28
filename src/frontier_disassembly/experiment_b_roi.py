"""The ONE fixed same-frame wrist ROI for experiment B (third input view).

Corners (x, y): (555, 95), (555, 450), (1180, 95), (1180, 450), i.e.
``bbox_xyxy = (555, 95, 1180, 450)`` and, with half-open array slicing,
``wrist[95:450, 555:1180]`` = 355 rows x 625 columns.

Rules: the crop is taken from the SAME native wrist frame, BEFORE any
resize; no square crop, no recentering, no edge shifting, no scaling. A frame
that cannot contain the full rectangle is refused, never padded or clamped.
The crop is appended as the THIRD view after the original (base, wrist) pair.
It is for B data / new local models only and is never passed to A's frozen VLA.

Original two-view order (authenticated in the donor sources):
  base first, wrist second -
  collection-runtime/src/agents/vla_agent.py
      {'observation/image': base_img, 'observation/wrist_image': wrist_img, ...}
  SEA-VLA/scripts/convert_to_lerobot.py (FEATURES base_rgb, wrist_rgb).
Native wrist exists before the resize in the original recorder seam
  SEA-VLA/scripts/run_collection.py FrameRecorder._build_frame: ``w_img`` is
  still the native 1280x720 frame and is resized to 256x256 only later
  (``"wrist_rgb": _resize_rgb(w_img)``). Crop ``w_img`` there, at the same ``w_ts``.

Resolution is strict: the corners are defined on the declared 1280x720
native frame, so any other native shape is refused (no scaling, no padding).
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

WRIST_ROI_BBOX_XYXY: tuple[int, int, int, int] = (555, 95, 1180, 450)
WRIST_ROI_CORNERS_XY: tuple[tuple[int, int], ...] = ((555, 95), (555, 450), (1180, 95), (1180, 450))
WRIST_ROI_SLICE = "wrist[95:450,555:1180]"
WRIST_ROI_OUT_SHAPE: tuple[int, int] = (355, 625)  # (height, width)
# A collected frame stores the third view at the size the policy consumes, not the
# 355x625 crop (which was 63% of every frame file). Full-size images are kept for keyframes only (experiment_b_keyframes: the natives).
WRIST_ROI_STORED_SHAPE: tuple[int, int] = (256, 256)  # (height, width)
WRIST_ROI_NATIVE_SHAPE: tuple[int, int, int] = (720, 1280, 3)  # declared native wrist frame the corners refer to
WRIST_ROI_SOURCE = "same_native_wrist_frame"
WRIST_ROI_VIEW_NAME = "wrist_roi"
ORIGINAL_VIEW_ORDER: tuple[str, ...] = ("base", "wrist")  # authenticated, see module docstring
THIRD_VIEW_ORDER_INDEX = 2


def wrist_roi_meta(native_shape: tuple[int, ...]) -> dict[str, Any]:
    return {
        "bbox_xyxy": list(WRIST_ROI_BBOX_XYXY),
        "slice": WRIST_ROI_SLICE,
        "native_shape": [int(v) for v in native_shape],
        "out_shape": list(WRIST_ROI_OUT_SHAPE),
        "source": WRIST_ROI_SOURCE,
        "resize": "none",
        "corners": [list(c) for c in WRIST_ROI_CORNERS_XY],
    }


def crop_wrist_roi(native_wrist: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Return (crop, meta): exactly ``native_wrist[95:450, 555:1180]`` (a copy; input untouched)."""
    a = np.asarray(native_wrist)
    if a.ndim != 3 or a.shape[2] != 3:
        raise ValueError(f"wrist ROI needs an HxWx3 native wrist frame, got shape {a.shape}")
    if a.dtype != np.uint8:
        raise ValueError(f"wrist ROI needs a uint8 native wrist frame, got dtype {a.dtype}")
    x0, y0, x1, y1 = WRIST_ROI_BBOX_XYXY
    h, w = a.shape[:2]
    if h < y1 or w < x1:
        raise ValueError(f"native wrist frame {w}x{h} cannot contain the full ROI rectangle x[{x0},{x1}) y[{y0},{y1}) (needs at least {x1}x{y1}); refusing to pad, shift or scale")
    if tuple(a.shape) != WRIST_ROI_NATIVE_SHAPE:
        raise ValueError(f"wrist ROI corners are defined on the declared native {WRIST_ROI_NATIVE_SHAPE[1]}x{WRIST_ROI_NATIVE_SHAPE[0]} frame; got {w}x{h}; refusing (no scaling or coordinate remapping)")
    crop = a[y0:y1, x0:x1].copy()
    assert crop.shape == (*WRIST_ROI_OUT_SHAPE, 3)
    return crop, wrist_roi_meta(a.shape)


def resize_wrist_roi(crop: np.ndarray) -> np.ndarray:
    """The ROI crop at WRIST_ROI_STORED_SHAPE: the one resize (PIL LANCZOS) between the crop and the policy input. Collection stores this
    (experiment_b); the export applies it again, where it changes nothing (a PIL resize to the same size is a copy), so frames stored
    with the 355x625 crop and frames stored at the policy's size give the same training pixels."""
    h, w = WRIST_ROI_STORED_SHAPE
    return np.array(Image.fromarray(np.asarray(crop)).resize((w, h), Image.LANCZOS))


def save_wrist_roi_png(native_wrist: np.ndarray, path: Path, rel_root: Path) -> dict[str, Any]:
    """Lossless PNG of exactly the ROI crop. Returns meta + path relative to ``rel_root`` + sha256 + size."""
    crop, meta = crop_wrist_roi(native_wrist)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(crop).save(path, format="PNG", compress_level=1)
    return {
        **meta,
        "path": str(path.relative_to(Path(rel_root))),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "width": int(crop.shape[1]),
        "height": int(crop.shape[0]),
    }


def third_view_description() -> dict[str, Any]:
    """Manifest description of the appended third view (same wording for collection/export/training inputs)."""
    return {
        "name": WRIST_ROI_VIEW_NAME,
        "order_index": THIRD_VIEW_ORDER_INDEX,
        "original_view_order": list(ORIGINAL_VIEW_ORDER),
        "source": WRIST_ROI_SOURCE,
        "taken_at": "SEA-VLA scripts/run_collection.py FrameRecorder._build_frame, from native w_img before _resize_rgb, same w_ts",
        "native_shape_required": list(WRIST_ROI_NATIVE_SHAPE),
        "bbox_xyxy": list(WRIST_ROI_BBOX_XYXY),
        "slice": WRIST_ROI_SLICE,
        "out_shape_hw": list(WRIST_ROI_OUT_SHAPE),
        "stored_shape_hw": list(WRIST_ROI_STORED_SHAPE),
        "resize": "the crop is resized to stored_shape_hw (PIL LANCZOS, resize_wrist_roi) when the frame is recorded; earlier frames stored the crop itself",
        "scope": "B data / new local models only; never an input of the frozen A VLA",
    }

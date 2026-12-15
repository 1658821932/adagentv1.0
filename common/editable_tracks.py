"""Fast stdlib-only discovery of 3DGS-movable existing vehicle tracks in NavTrain scenes.

A recorded vehicle can only be moved visually in WorldEngine's MTGS renderer if it is:
1. Present as a ``vehicle`` across all frames of ``metadata/frames.json`` (full 24-frame track), AND
2. Reconstructed as an independent rigid Gaussian submodel (``rigid_object_<track_token>``)
   inside ``source_asset/background/*.ckpt``.

We inspect the PyTorch ZIP archive's ``data.pkl`` opcodes via ``pickletools.genops`` without
deserializing any tensors (~2-15 ms per scene, zero torch/numpy dependency).
"""
from __future__ import annotations

from functools import lru_cache
import json
import math
import pickletools
from pathlib import Path
import zipfile

_HEX_CHARS = frozenset("0123456789abcdef")


def _is_16hex(value: str) -> bool:
    return len(value) == 16 and all(ch in _HEX_CHARS for ch in value)


@lru_cache(maxsize=512)
def _cached_ckpt_tokens(ckpt_str: str, mtime_ns: int, size_bytes: int) -> frozenset[str]:
    del mtime_ns, size_bytes
    ckpt_path = Path(ckpt_str)
    tokens: set[str] = set()
    try:
        with zipfile.ZipFile(ckpt_path) as zf:
            data_pkl = next((name for name in zf.namelist() if name.endswith("data.pkl")), None)
            if not data_pkl:
                return frozenset()
            raw = zf.read(data_pkl)
    except (OSError, zipfile.BadZipFile):
        return frozenset()

    for _, arg, _ in pickletools.genops(raw):
        if isinstance(arg, str) and arg.startswith("rigid_object_"):
            suffix = arg.rsplit("_", 1)[-1]
            if _is_16hex(suffix):
                tokens.add(suffix)
    return frozenset(tokens)


def ckpt_rigid_vehicle_tokens(sample_root: str | Path | None) -> set[str] | None:
    """Return the set of 16-hex track tokens with rigid 3DGS submodels, or None if no ckpt exists."""
    if not sample_root:
        return None
    root = Path(sample_root)
    bg_dir = root / "source_asset" / "background"
    if not bg_dir.is_dir():
        return None
    ckpts = sorted(bg_dir.glob("*.ckpt"))
    if not ckpts:
        return None
    ckpt = ckpts[0]
    try:
        st = ckpt.stat()
    except OSError:
        return None
    return set(_cached_ckpt_tokens(str(ckpt.resolve()), st.st_mtime_ns, st.st_size))


def _mat4_mul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    return [
        [sum(float(a[r][k]) * float(b[k][c]) for k in range(4)) for c in range(4)]
        for r in range(4)
    ]


def has_supported_initial_motion(
    frames: list[dict],
    track_token: str,
    *,
    reverse_tolerance_mps: float = 0.05,
    lateral_slip_mps: float = 0.30,
    max_steering_rad: float = 0.55,
) -> bool:
    """Pure-stdlib precheck matching Tool 05 `vehicle_initial_state.initial_state` at t=0.

    Returns False if the vehicle's recorded t0->t1 motion is reversing, has excessive lateral slip,
    or exceeds bicycle steering range. Conservatively returns True on incomplete mock fixtures.
    """
    if not isinstance(frames, list) or len(frames) < 2:
        return True
    f0, f1 = frames[0], frames[1]
    if not isinstance(f0, dict) or not isinstance(f1, dict):
        return True
    t0_us, t1_us = f0.get("timestamp"), f1.get("timestamp")
    e0, e1 = f0.get("ego2global"), f1.get("ego2global")
    l0, l1 = f0.get("lidar2ego"), f1.get("lidar2ego")
    a0, a1 = f0.get("anns"), f1.get("anns")
    if not (
        isinstance(t0_us, (int, float))
        and isinstance(t1_us, (int, float))
        and isinstance(e0, list) and len(e0) == 4
        and isinstance(e1, list) and len(e1) == 4
        and isinstance(l0, list) and len(l0) == 4
        and isinstance(l1, list) and len(l1) == 4
        and isinstance(a0, dict) and isinstance(a1, dict)
    ):
        return True
    span = (float(t1_us) - float(t0_us)) / 1_000_000.0
    if span <= 1e-4:
        return True
    toks0 = [str(t) for t in (a0.get("track_tokens") or ())]
    toks1 = [str(t) for t in (a1.get("track_tokens") or ())]
    boxes0 = a0.get("gt_boxes") or ()
    boxes1 = a1.get("gt_boxes") or ()
    if track_token not in toks0 or track_token not in toks1:
        return False
    i0, i1 = toks0.index(track_token), toks1.index(track_token)
    if i0 >= len(boxes0) or i1 >= len(boxes1):
        return True
    b0, b1 = boxes0[i0], boxes1[i1]
    if not (isinstance(b0, (list, tuple)) and len(b0) >= 7 and isinstance(b1, (list, tuple)) and len(b1) >= 7):
        return True

    l2g0 = _mat4_mul(e0, l0)
    l2g1 = _mat4_mul(e1, l1)
    bx0, by0, bz0, length0 = float(b0[0]), float(b0[1]), float(b0[2]), float(b0[3])
    bx1, by1, bz1 = float(b1[0]), float(b1[1]), float(b1[2])
    if length0 <= 0.1:
        return True
    x0 = l2g0[0][0] * bx0 + l2g0[0][1] * by0 + l2g0[0][2] * bz0 + l2g0[0][3]
    y0 = l2g0[1][0] * bx0 + l2g0[1][1] * by0 + l2g0[1][2] * bz0 + l2g0[1][3]
    yaw0 = float(b0[6]) + math.atan2(l2g0[1][0], l2g0[0][0])

    x1 = l2g1[0][0] * bx1 + l2g1[0][1] * by1 + l2g1[0][2] * bz1 + l2g1[0][3]
    y1 = l2g1[1][0] * bx1 + l2g1[1][1] * by1 + l2g1[1][2] * bz1 + l2g1[1][3]
    yaw1 = float(b1[6]) + math.atan2(l2g1[1][0], l2g1[0][0])

    wheelbase = 0.6 * length0
    dyaw = math.atan2(math.sin(yaw1 - yaw0), math.cos(yaw1 - yaw0))
    yaw_rate = dyaw / span
    r0x = x0 - 0.5 * wheelbase * math.cos(yaw0)
    r0y = y0 - 0.5 * wheelbase * math.sin(yaw0)
    r1x = x1 - 0.5 * wheelbase * math.cos(yaw1)
    r1y = y1 - 0.5 * wheelbase * math.sin(yaw1)
    rvx = (r1x - r0x) / span
    rvy = (r1y - r0y) / span
    mid_a = yaw0 + 0.5 * dyaw
    raw_speed = rvx * math.cos(mid_a) + rvy * math.sin(mid_a)
    sinc_inv = (0.5 * dyaw) / math.sin(0.5 * dyaw) if 1e-4 < abs(dyaw) < 1.5 else 1.0
    speed = raw_speed * sinc_inv
    slip = -rvx * math.sin(mid_a) + rvy * math.cos(mid_a)

    if speed < -float(reverse_tolerance_mps):
        return False
    if abs(slip) > float(lateral_slip_mps):
        return False
    steering = math.atan(wheelbase * yaw_rate / max(speed, 0.1))
    if abs(steering) > float(max_steering_rad):
        return False
    return True


def fully_observed_vehicle_tracks(frames: list[dict], *, require_supported_initial_motion: bool = True) -> set[str]:
    """Return track tokens observed as ``vehicle`` across every frame in ``frames``."""
    if not frames:
        return set()
    common: set[str] | None = None
    for frame in frames:
        anns = frame.get("anns") if isinstance(frame, dict) else None
        if not isinstance(anns, dict):
            return set()
        tokens = anns.get("track_tokens") or ()
        names = anns.get("gt_names") or ()
        cur = {str(t) for t, n in zip(tokens, names) if n == "vehicle"}
        common = cur if common is None else (common & cur)
        if not common:
            return set()
    candidates = common or set()
    if require_supported_initial_motion and candidates:
        candidates = {tok for tok in candidates if has_supported_initial_motion(frames, tok)}
    return candidates


def editable_existing_vehicle_tracks(
    sample_root: str | Path | None,
    frames_path: str | Path | None = None,
) -> set[str] | None:
    """Return tracks that are both fully observed across all frames and movable in 3DGS.

    Returns ``None`` if neither a real checkpoint nor frames can be inspected (e.g. mock tests).
    """
    ckpt_tokens = ckpt_rigid_vehicle_tokens(sample_root)
    fp: Path | None = Path(frames_path) if frames_path else None
    if fp is None and sample_root:
        cand = Path(sample_root) / "metadata" / "frames.json"
        if cand.is_file():
            fp = cand
    if fp is None or not fp.is_file():
        return ckpt_tokens
    try:
        frames = json.loads(fp.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ckpt_tokens
    common = fully_observed_vehicle_tracks(frames)
    if ckpt_tokens is None:
        return common
    return common & ckpt_tokens

"""Projection presets and aspect-ratio-accurate FOV geometry for ffmpeg v360."""

import math
from typing import Dict, Optional, Tuple

PROJECTION_PRESETS: Dict[str, Dict[str, object]] = {
    "linear": {
        "v360": "flat",
        "default_fov": 100.0,
        "min_fov": 15.0,
        "max_fov": 140.0,
        "description": "Rectilinear projection with straight lines preserved (16:9 / 9:16 standard).",
    },
    "wide": {
        "v360": "pannini",
        "default_fov": 125.0,
        "min_fov": 30.0,
        "max_fov": 170.0,
        "description": "ActionView-like ultra-wide projection with reduced corner stretching.",
    },
    "fisheye": {
        "v360": "fisheye",
        "default_fov": 150.0,
        "min_fov": 30.0,
        "max_fov": 220.0,
        "description": "Equidistant fisheye action-camera projection.",
    },
    "tiny_planet": {
        "v360": "sg",
        "default_fov": 280.0,
        "min_fov": 60.0,
        "max_fov": 345.0,
        "description": "Stereographic projection for Tiny Planet (pitch=-90), Crystal Ball, and Rabbit Hole (pitch=+90).",
    },
}

_ALIASES = {
    "flat": "linear",
    "rectilinear": "linear",
    "dewarp": "linear",
    "pannini": "wide",
    "ultrawide": "wide",
    "sg": "tiny_planet",
    "stereographic": "tiny_planet",
    "little_planet": "tiny_planet",
    "crystal_ball": "tiny_planet",
}


def resolve_projection(name: Optional[str]) -> str:
    """Normalize a projection name or alias into a canonical preset key."""
    if not name:
        return "linear"
    key = str(name).strip().lower()
    key = _ALIASES.get(key, key)
    if key not in PROJECTION_PRESETS:
        valid = ", ".join(PROJECTION_PRESETS.keys())
        raise ValueError(f"Unknown projection '{name}'. Supported projections: {valid}")
    return key


def v360_projection_name(projection: str) -> str:
    """Return the ffmpeg v360 output projection name for a canonical preset."""
    return str(PROJECTION_PRESETS[resolve_projection(projection)]["v360"])


def clamp_fov(projection: str, fov: float) -> float:
    """Clamp horizontal FOV to safe numerical bounds for a projection."""
    preset = PROJECTION_PRESETS[resolve_projection(projection)]
    return max(float(preset["min_fov"]), min(float(preset["max_fov"]), float(fov)))


def compute_hv_fov(
    projection: str,
    width: int,
    height: int,
    fov: Optional[float] = None,
    h_fov: Optional[float] = None,
    v_fov: Optional[float] = None,
) -> Tuple[float, float]:
    """Compute aspect-ratio-matched (h_fov, v_fov) in degrees for ffmpeg v360.

    If both explicit h_fov and v_fov are provided (Phase 1 style), they are preserved
    within projection limits. Otherwise horizontal FOV derives vertical FOV using
    the exact projection mapping so circles stay round on 16:9, 9:16, and 3:4 frames.
    """
    proj = resolve_projection(projection)
    preset = PROJECTION_PRESETS[proj]
    aspect = max(height, 1) / max(width, 1)

    if h_fov is not None and v_fov is not None and fov is None:
        return (
            clamp_fov(proj, float(h_fov)),
            max(10.0, min(float(preset["max_fov"]), float(v_fov))),
        )

    base_h = float(fov if fov is not None else (h_fov if h_fov is not None else preset["default_fov"]))
    hf = clamp_fov(proj, base_h)

    if proj == "linear":
        half_h = math.radians(hf) * 0.5
        vf = math.degrees(2.0 * math.atan(math.tan(half_h) * aspect))
        vf = max(10.0, min(145.0, vf))
    elif proj == "tiny_planet":
        quarter_h = math.radians(hf) * 0.25
        vf = math.degrees(4.0 * math.atan(math.tan(quarter_h) * aspect))
        vf = max(15.0, min(345.0, vf))
    elif proj == "fisheye":
        vf = max(15.0, min(220.0, hf * aspect))
    else:  # wide / pannini
        half_h = math.radians(min(hf, 168.0)) * 0.5
        vf = math.degrees(2.0 * math.atan(math.tan(half_h) * aspect))
        vf = max(15.0, min(160.0, vf))

    return round(hf, 3), round(vf, 3)


def equivalent_fov_for_projection(fov_deg: float, from_proj: str, to_proj: str) -> float:
    """Match center focal scale when cross-blending between projections (e.g. sg <-> flat).

    For small angles, flat uses r = f * tan(theta) while stereographic uses r = 2f * tan(theta/2).
    Matching the half-width scale tan(h_flat/2) == 2*tan(h_sg/4) keeps the center subject
    at the exact same apparent size across the blend boundary.
    """
    src = resolve_projection(from_proj)
    dst = resolve_projection(to_proj)
    if src == dst:
        return clamp_fov(dst, fov_deg)

    if src == "tiny_planet" and dst == "linear":
        # Match stereographic edge radius 2*tan(hf/4) to rectilinear tan(hf'/2)
        scale = 2.0 * math.tan(math.radians(clamp_fov(src, fov_deg)) * 0.25)
        mapped = math.degrees(2.0 * math.atan(scale))
        return clamp_fov(dst, mapped)

    if src == "linear" and dst == "tiny_planet":
        scale = math.tan(math.radians(clamp_fov(src, fov_deg)) * 0.5)
        mapped = math.degrees(4.0 * math.atan(scale * 0.5))
        return clamp_fov(dst, mapped)

    return clamp_fov(dst, fov_deg)

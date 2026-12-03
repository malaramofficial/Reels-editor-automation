#!/usr/bin/env python3
"""
Modular FFmpeg VFX, Speed Ramping, Transitions, and Color Grading Library
for Android Termux (9:16 1080x1920 @ 30fps, yuv420p).
"""

FPS = 30
TARGET_WIDTH = 1080
TARGET_HEIGHT = 1920

# Speed presets mapped to FFmpeg setpts multipliers
# fast = ~1.8x speed (0.55 * PTS), slow = 0.5x speed (2.0 * PTS)
SPEED_PRESETS = {
    "normal": {"multiplier": 1.0, "filter": None},
    "fast": {"multiplier": 0.55, "filter": "setpts=0.55*PTS"},
    "slow": {"multiplier": 2.0, "filter": "setpts=2.0*PTS"},
}

# VFX filter dictionary (all dimensions/crops strictly even for yuv420p safety)
VFX_FILTERS = {
    "none": None,
    "beat_zoom": (
        f"zoompan=z='if(lte(on,14),1+0.15*sin(on*PI/14),1)':"
        f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
        f"d=1:s={TARGET_WIDTH}x{TARGET_HEIGHT}:fps={FPS}"
    ),
    "camera_shake": (
        "scale=1140:2026:flags=bilinear,"
        f"crop={TARGET_WIDTH}:{TARGET_HEIGHT}:"
        "x='2*trunc((if(lte(t,0.25),30+24*sin(t*55)*(1-t/0.25),30))/2)':"
        "y='2*trunc((if(lte(t,0.25),52+24*cos(t*63)*(1-t/0.25),52))/2)',"
        "setsar=1"
    ),
    "rgb_glitch": (
        "format=gbrp,"
        "rgbashift=rh=-6:bh=6:enable='lte(t,0.20)',"
        "format=yuv420p"
    ),
    "white_flash": "eq=brightness=0.35:contrast=1.2:enable='lte(n,2)'",
    "vignette_glow": "vignette=PI/4",
    "film_grain": "noise=alls=12:allf=t+u",
}

# Color grading presets
COLOR_GRADES = {
    "natural": None,
    "warm_vibrant": (
        "eq=saturation=1.22:contrast=1.06:brightness=0.02,"
        "colorbalance=rs=0.05:gs=0.02:bs=-0.05"
    ),
    "moody_dark": (
        "eq=saturation=0.82:contrast=1.16:brightness=-0.06,"
        "colorbalance=rs=-0.03:gs=0.0:bs=0.06"
    ),
    "high_contrast_teal_orange": (
        "eq=contrast=1.20:saturation=1.18,"
        "colorbalance=rs=-0.06:gs=-0.01:bs=0.09:rh=0.09:gh=0.02:bh=-0.08"
    ),
}

# Supported xfade transitions + hard_cut
XFADE_TRANSITIONS = {
    "slideleft",
    "wipeup",
    "smoothleft",
    "circleopen",
    "fade",
}
ALLOWED_TRANSITIONS = XFADE_TRANSITIONS | {"hard_cut"}
ALLOWED_SPEEDS = set(SPEED_PRESETS.keys())
ALLOWED_VFX = set(VFX_FILTERS.keys())
ALLOWED_COLOR_GRADES = set(COLOR_GRADES.keys())


def normalize_effect_tags(
    speed: str | None = None,
    vfx: str | None = None,
    transition: str | None = None,
    color_grade: str | None = None,
    default_color_grade: str = "natural",
) -> dict[str, str]:
    s = str(speed or "normal").strip().lower()
    if s not in ALLOWED_SPEEDS:
        s = "normal"

    v = str(vfx or "none").strip().lower()
    # Map legacy aliases gracefully
    alias_map = {
        "normal": "none",
        "zoom_in": "beat_zoom",
        "flash": "white_flash",
        "shake": "camera_shake",
    }
    v = alias_map.get(v, v)
    if v not in ALLOWED_VFX:
        v = "none"

    t = str(transition or "hard_cut").strip().lower()
    if t not in ALLOWED_TRANSITIONS:
        t = "hard_cut"

    c = str(color_grade or default_color_grade).strip().lower()
    if c not in ALLOWED_COLOR_GRADES:
        c = default_color_grade if default_color_grade in ALLOWED_COLOR_GRADES else "natural"

    return {
        "speed": s,
        "vfx": v,
        "transition": t,
        "color_grade": c,
    }


def get_source_duration_needed(output_duration: float, speed: str) -> float:
    """Compute how many seconds of raw input video are needed to yield output_duration."""
    pts_mult = SPEED_PRESETS.get(speed, SPEED_PRESETS["normal"])["multiplier"]
    return output_duration / pts_mult


def build_segment_filter_graph(
    crop_mode: str = "center_crop",
    speed: str = "normal",
    vfx: str = "none",
    color_grade: str = "natural",
) -> str:
    """
    Build a complete, Termux-safe FFmpeg filter_complex graph for one segment:
    9:16 vertical crop/pad -> speed ramp -> 30fps CFR -> PTS reset -> color grade -> VFX -> yuv420p.
    """
    if crop_mode == "blur_pad":
        chain = [
            "[0:v]split[bg][fg]",
            (
                f"[bg]scale={TARGET_WIDTH}:{TARGET_HEIGHT}:force_original_aspect_ratio=increase,"
                f"crop={TARGET_WIDTH}:{TARGET_HEIGHT},boxblur=20:2[bg2]"
            ),
            (
                f"[fg]scale={TARGET_WIDTH}:{TARGET_HEIGHT}:"
                f"force_original_aspect_ratio=decrease:force_divisible_by=2[fg2]"
            ),
            "[bg2][fg2]overlay=(W-w)/2:(H-h)/2,setsar=1,setpts=PTS-STARTPTS",
        ]
        has_semicolon = True
    else:
        chain = [
            (
                f"[0:v]scale={TARGET_WIDTH}:{TARGET_HEIGHT}:force_original_aspect_ratio=increase,"
                f"crop={TARGET_WIDTH}:{TARGET_HEIGHT},setsar=1,setpts=PTS-STARTPTS"
            )
        ]
        has_semicolon = False

    tail_filters: list[str] = []

    # 1. Speed Ramp (must occur before fps=30 so frame rate normalizes cleanly)
    speed_filter = SPEED_PRESETS.get(speed, SPEED_PRESETS["normal"])["filter"]
    if speed_filter:
        tail_filters.append(speed_filter)

    # 2. Enforce constant 30fps & reset t=0.0 for time-based VFX
    tail_filters.append(f"fps={FPS}")
    tail_filters.append("setpts=PTS-STARTPTS")

    # 3. Color Grading
    grade_filter = COLOR_GRADES.get(color_grade)
    if grade_filter:
        tail_filters.append(grade_filter)

    # 4. Beat / Drop VFX
    vfx_filter = VFX_FILTERS.get(vfx)
    if vfx_filter:
        tail_filters.append(vfx_filter)

    # 5. Final pixel format lock
    tail_filters.append("format=yuv420p")

    tail_str = ",".join(tail_filters)
    if has_semicolon:
        prefix = ";".join(chain)
        return f"{prefix},{tail_str}[vout]"
    return f"{chain[0]},{tail_str}[vout]"


def build_xfade_filter(transition: str, duration_sec: float, offset_sec: float) -> str:
    """Build a syntax-verified two-input xfade filtergraph."""
    t_name = transition if transition in XFADE_TRANSITIONS else "fade"
    return (
        f"[0:v][1:v]xfade=transition={t_name}:"
        f"duration={duration_sec:.6f}:offset={offset_sec:.6f},"
        f"fps={FPS},format=yuv420p[vout]"
    )

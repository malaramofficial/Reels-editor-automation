#!/usr/bin/env python3
import gc
import json
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
import wave
from pathlib import Path

import numpy as np
import requests
from flask import Flask, jsonify, render_template, request, send_from_directory
from scipy import signal
from werkzeug.utils import secure_filename

from effects import (
    ALLOWED_COLOR_GRADES,
    ALLOWED_SPEEDS,
    ALLOWED_TRANSITIONS,
    ALLOWED_VFX,
    FPS,
    build_segment_filter_graph,
    build_xfade_filter,
    get_source_duration_needed,
    normalize_effect_tags,
)

try:
    import librosa  # type: ignore
    HAS_LIBROSA = True
except ImportError:
    librosa = None
    HAS_LIBROSA = False

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
WORK_DIR = BASE_DIR / "workdir"
TEMPLATE_DIR = BASE_DIR / "templates"
TRENDS_FILE = BASE_DIR / "trends.json"

for folder in (UPLOAD_DIR, OUTPUT_DIR, WORK_DIR, TEMPLATE_DIR):
    folder.mkdir(parents=True, exist_ok=True)

# Clean any leftover temp directories from an interrupted previous run
for temp_root in (UPLOAD_DIR, WORK_DIR):
    for child in temp_root.iterdir():
        if child.is_dir():
            shutil.rmtree(child, ignore_errors=True)
        else:
            try:
                child.unlink()
            except OSError:
                pass

VALID_CROP_MODES = {"center_crop", "blur_pad"}
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"
OLLAMA_TIMEOUT_SEC = 15
FFMPEG_THREADS = str(min(4, max(2, os.cpu_count() or 2)))

DEFAULT_TRENDS = [
    {
        "name": "Viral Velocity (Beat + Slow/Fast)",
        "description": "Fast 1.8x buildup clips snapping into 0.5x slow-motion bass drops with punchy beat zooms and flashes.",
        "speed_rule": {"low_buildup": "fast", "mid_groove": "normal", "high_drop": "slow"},
        "preferred_vfx": ["beat_zoom", "white_flash", "camera_shake", "rgb_glitch"],
        "preferred_transitions": ["hard_cut", "slideleft", "wipeup"],
        "color_grade": "warm_vibrant",
        "min_beat_gap": 0.45,
        "prompt_instruction": "Use 'fast' speed on low-energy buildup beats, switch to 'slow' motion on high-energy bass drops with 'white_flash' or 'rgb_glitch' VFX, and alternate 'hard_cut' with 'slideleft' or 'wipeup' transitions.",
    },
    {
        "name": "Desi / Folk Bass Hit",
        "description": "Hard-hitting dhol/bass drop cuts with camera shake, white flash, and warm saturated color grading.",
        "speed_rule": {"low_buildup": "fast", "mid_groove": "normal", "high_drop": "slow"},
        "preferred_vfx": ["camera_shake", "white_flash", "beat_zoom"],
        "preferred_transitions": ["hard_cut", "wipeup", "smoothleft"],
        "color_grade": "warm_vibrant",
        "min_beat_gap": 0.50,
        "prompt_instruction": "Emphasize heavy bass drops with 'camera_shake' and 'white_flash' plus 'slow' motion. Use 'fast' motion during buildup vocals and 'warm_vibrant' color grade.",
    },
    {
        "name": "Cinematic Emotional",
        "description": "Longer atmospheric cuts with slow-motion drops, vignette glow, subtle film grain, and moody tones.",
        "speed_rule": {"low_buildup": "normal", "mid_groove": "normal", "high_drop": "slow"},
        "preferred_vfx": ["vignette_glow", "film_grain", "beat_zoom"],
        "preferred_transitions": ["fade", "smoothleft", "circleopen"],
        "color_grade": "high_contrast_teal_orange",
        "min_beat_gap": 1.60,
        "prompt_instruction": "Keep cuts longer (>= 1.5s) and smooth. Use 'fade' or 'smoothleft' transitions, 'vignette_glow' or 'film_grain' VFX, 'slow' speed on emotional peaks, and 'high_contrast_teal_orange' or 'moody_dark' color grading.",
    },
    {
        "name": "High-Energy Action",
        "description": "Rapid beat-synced adrenaline cuts using fast velocity ramps, RGB glitches, and dynamic slides.",
        "speed_rule": {"low_buildup": "fast", "mid_groove": "fast", "high_drop": "slow"},
        "preferred_vfx": ["rgb_glitch", "camera_shake", "beat_zoom", "white_flash"],
        "preferred_transitions": ["slideleft", "circleopen", "hard_cut"],
        "color_grade": "high_contrast_teal_orange",
        "min_beat_gap": 0.40,
        "prompt_instruction": "Keep energy relentless with 'fast' speed on buildups and mid sections, brief 'slow' impact on drops, 'rgb_glitch' and 'camera_shake' VFX, and 'slideleft' or 'circleopen' transitions.",
    },
]

app = Flask(__name__, template_folder=str(TEMPLATE_DIR))
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024 * 1024  # 2 GB max upload

pipeline_lock = threading.Lock()
state_lock = threading.Lock()
trends_lock = threading.Lock()

job_state = {
    "job_id": None,
    "state": "idle",  # idle | running | completed | error
    "step": 0,
    "total_steps": 4,
    "progress": 0,
    "message": "Ready to create a 9:16 Auto-Reel.",
    "logs": [],
    "plan_source": None,
    "beats_count": 0,
    "drops_count": 0,
    "energy_summary": None,
    "duration": 0.0,
    "output_url": None,
    "download_url": None,
    "filename": None,
    "error": None,
}


def _sanitize_trend_item(raw: dict) -> dict | None:
    if not isinstance(raw, dict):
        return None
    name = str(raw.get("name", "")).strip()
    if not name:
        return None

    sr = raw.get("speed_rule")
    if not isinstance(sr, dict):
        sr = {}
    speed_rule = {
        "low_buildup": sr.get("low_buildup", "fast") if sr.get("low_buildup") in ALLOWED_SPEEDS else "fast",
        "mid_groove": sr.get("mid_groove", "normal") if sr.get("mid_groove") in ALLOWED_SPEEDS else "normal",
        "high_drop": sr.get("high_drop", "slow") if sr.get("high_drop") in ALLOWED_SPEEDS else "slow",
    }

    raw_vfx = raw.get("preferred_vfx", ["beat_zoom"])
    if not isinstance(raw_vfx, list):
        raw_vfx = ["beat_zoom"]
    vfx_list = [v for v in (str(x).strip().lower() for x in raw_vfx) if v in ALLOWED_VFX]
    if not vfx_list:
        vfx_list = ["beat_zoom"]

    raw_trans = raw.get("preferred_transitions", ["hard_cut"])
    if not isinstance(raw_trans, list):
        raw_trans = ["hard_cut"]
    trans_list = [t for t in (str(x).strip().lower() for x in raw_trans) if t in ALLOWED_TRANSITIONS]
    if not trans_list:
        trans_list = ["hard_cut"]

    grade = str(raw.get("color_grade", "natural")).strip().lower()
    if grade not in ALLOWED_COLOR_GRADES:
        grade = "natural"

    try:
        min_gap = max(0.35, min(4.0, float(raw.get("min_beat_gap", 0.50))))
    except (TypeError, ValueError):
        min_gap = 0.50

    return {
        "name": name,
        "description": str(raw.get("description", "")).strip() or f"Custom trend: {name}",
        "speed_rule": speed_rule,
        "preferred_vfx": vfx_list,
        "preferred_transitions": trans_list,
        "color_grade": grade,
        "min_beat_gap": round(min_gap, 2),
        "prompt_instruction": str(raw.get("prompt_instruction", "")).strip()
        or f"Follow the '{name}' editing style with beat-synced cuts and effects.",
    }


def load_trends() -> list[dict]:
    with trends_lock:
        if not TRENDS_FILE.exists():
            TRENDS_FILE.write_text(json.dumps({"trends": DEFAULT_TRENDS}, indent=2), encoding="utf-8")
            return list(DEFAULT_TRENDS)
        try:
            payload = json.loads(TRENDS_FILE.read_text(encoding="utf-8"))
            raw_list = payload.get("trends", payload) if isinstance(payload, dict) else payload
            if not isinstance(raw_list, list):
                raise ValueError("Trends JSON must be a list or object with 'trends' array.")
            cleaned = [t for t in (_sanitize_trend_item(item) for item in raw_list) if t is not None]
            return cleaned or list(DEFAULT_TRENDS)
        except Exception:
            return list(DEFAULT_TRENDS)


def save_trends(raw_payload) -> list[dict]:
    raw_list = raw_payload.get("trends", raw_payload) if isinstance(raw_payload, dict) else raw_payload
    if not isinstance(raw_list, list) or not raw_list:
        raise ValueError("JSON must contain a non-empty 'trends' array.")

    cleaned = [t for t in (_sanitize_trend_item(item) for item in raw_list) if t is not None]
    if not cleaned:
        raise ValueError("No valid trend entries found. Each trend needs a non-empty 'name'.")

    with trends_lock:
        tmp_file = TRENDS_FILE.with_suffix(".tmp")
        tmp_file.write_text(json.dumps({"trends": cleaned}, indent=2), encoding="utf-8")
        tmp_file.replace(TRENDS_FILE)
    return cleaned


def get_trend_by_name(style_name: str) -> dict:
    trends = load_trends()
    for t in trends:
        if t["name"] == style_name:
            return t
    return trends[0]


def update_status(
    *,
    state: str | None = None,
    step: int | None = None,
    progress: int | None = None,
    message: str | None = None,
    log: str | None = None,
    plan_source: str | None = None,
    beats_count: int | None = None,
    drops_count: int | None = None,
    energy_summary: str | None = None,
    duration: float | None = None,
    output_url: str | None = None,
    download_url: str | None = None,
    filename: str | None = None,
    error: str | None = None,
) -> None:
    with state_lock:
        if state is not None:
            job_state["state"] = state
        if step is not None:
            job_state["step"] = step
        if progress is not None:
            job_state["progress"] = max(0, min(100, progress))
        if message is not None:
            job_state["message"] = message
        if log is not None:
            timestamp = time.strftime("%H:%M:%S")
            job_state["logs"].append(f"[{timestamp}] {log}")
            if len(job_state["logs"]) > 60:
                job_state["logs"] = job_state["logs"][-60:]
        if plan_source is not None:
            job_state["plan_source"] = plan_source
        if beats_count is not None:
            job_state["beats_count"] = beats_count
        if drops_count is not None:
            job_state["drops_count"] = drops_count
        if energy_summary is not None:
            job_state["energy_summary"] = energy_summary
        if duration is not None:
            job_state["duration"] = round(float(duration), 2)
        if output_url is not None:
            job_state["output_url"] = output_url
        if download_url is not None:
            job_state["download_url"] = download_url
        if filename is not None:
            job_state["filename"] = filename
        if error is not None:
            job_state["error"] = error


def reset_status(job_id: str) -> None:
    with state_lock:
        job_state.update(
            {
                "job_id": job_id,
                "state": "running",
                "step": 1,
                "total_steps": 4,
                "progress": 5,
                "message": "Step 1/4: Inspecting uploaded media...",
                "logs": [f"[{time.strftime('%H:%M:%S')}] Job {job_id} initialized."],
                "plan_source": None,
                "beats_count": 0,
                "drops_count": 0,
                "energy_summary": None,
                "duration": 0.0,
                "output_url": None,
                "download_url": None,
                "filename": None,
                "error": None,
            }
        )


def make_safe_filename(raw_name: str, fallback_prefix: str, index: int = 0) -> str:
    ext = Path(raw_name).suffix.lower()
    if not re.match(r"^\.[a-z0-9]{1,8}$", ext):
        ext = ".mp4" if "clip" in fallback_prefix else ".mp3"
    cleaned = secure_filename(raw_name)
    if not cleaned or cleaned.startswith(".") or "." not in cleaned:
        return f"{fallback_prefix}_{index:02d}{ext}"
    return f"{index:02d}_{cleaned}"


def run_cmd(cmd: list[str], timeout: int = 300) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        cmd,
        shell=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "Unknown error").strip()[-600:]
        raise RuntimeError(f"Command failed ({Path(cmd[0]).name}): {err_tail}")
    return proc


def probe_media(file_path: Path) -> dict:
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(file_path),
    ]
    proc = run_cmd(cmd, timeout=25)
    data = json.loads(proc.stdout or "{}")
    streams = data.get("streams", [])
    fmt = data.get("format", {})

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    duration = 0.0
    for candidate in (
        fmt.get("duration"),
        video_stream.get("duration") if video_stream else None,
        audio_stream.get("duration") if audio_stream else None,
    ):
        if candidate is not None:
            try:
                val = float(candidate)
                if val > 0:
                    duration = val
                    break
            except (TypeError, ValueError):
                pass

    return {
        "path": file_path,
        "name": file_path.name,
        "duration": duration,
        "width": int(video_stream.get("width") or 0) if video_stream else 0,
        "height": int(video_stream.get("height") or 0) if video_stream else 0,
        "has_video": video_stream is not None,
        "has_audio": audio_stream is not None,
    }


def _build_energy_zones(
    rms_curve: np.ndarray, hop_sec: float, target_duration: float
) -> list[dict]:
    """Smooth RMS curve via SciPy and segment into low_buildup / mid_groove / high_drop."""
    if rms_curve.size < 4:
        return [{"start": 0.0, "end": round(target_duration, 2), "zone": "mid_groove"}]

    win_len = max(5, min(rms_curve.size if rms_curve.size % 2 == 1 else rms_curve.size - 1, 45))
    if win_len >= 5:
        smooth = signal.savgol_filter(rms_curve, window_length=win_len, polyorder=2)
        smooth = np.maximum(0.0, smooth)
    else:
        smooth = rms_curve

    low_th = float(np.percentile(smooth, 38))
    high_th = float(np.percentile(smooth, 72))

    # Avoid degenerate collapse on flat-volume audio
    if high_th - low_th < 1e-6:
        return [{"start": 0.0, "end": round(target_duration, 2), "zone": "mid_groove"}]

    labels = []
    for val in smooth:
        if val <= low_th:
            labels.append("low_buildup")
        elif val >= high_th:
            labels.append("high_drop")
        else:
            labels.append("mid_groove")

    zones = []
    start_idx = 0
    curr_label = labels[0]
    for i in range(1, len(labels)):
        if labels[i] != curr_label:
            s_t = round(start_idx * hop_sec, 2)
            e_t = round(min(target_duration, i * hop_sec), 2)
            if e_t - s_t >= 0.40:
                zones.append({"start": s_t, "end": e_t, "zone": curr_label})
                start_idx = i
            curr_label = labels[i]

    final_s = round(start_idx * hop_sec, 2)
    if target_duration - final_s > 0.05 or not zones:
        zones.append({"start": final_s, "end": round(target_duration, 2), "zone": curr_label})

    if zones:
        zones[0]["start"] = 0.0
        zones[-1]["end"] = round(target_duration, 2)

    return zones


def detect_beats_drops_and_energy(
    audio_path: Path, wav_path: Path, target_duration: float
) -> tuple[list[float], list[float], list[dict]]:
    extract_cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(audio_path),
        "-t",
        f"{target_duration:.3f}",
        "-vn",
        "-ac",
        "1",
        "-ar",
        "22050",
        "-acodec",
        "pcm_s16le",
        "-f",
        "wav",
        str(wav_path),
    ]
    run_cmd(extract_cmd, timeout=60)

    beats: list[float] = []
    drops: list[float] = []
    energy_zones: list[dict] = []

    try:
        if HAS_LIBROSA and librosa is not None:
            y, sr = librosa.load(str(wav_path), sr=22050, mono=True)
            if y.size > sr * 0.5:
                onset_env = librosa.onset.onset_strength(y=y, sr=sr)
                _, beat_frames = librosa.beat.beat_track(
                    onset_envelope=onset_env, sr=sr
                )
                raw_beats = librosa.frames_to_time(beat_frames, sr=sr).tolist()
                beats = [
                    round(float(t), 3)
                    for t in raw_beats
                    if 0.25 <= t <= target_duration - 0.25
                ]

                rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=512)[0]
                if rms.size > 0:
                    rms_times = librosa.frames_to_time(
                        np.arange(rms.size), sr=sr, hop_length=512
                    )
                    thresh = float(np.mean(rms) + 1.0 * np.std(rms))
                    for b in beats:
                        idx = int(np.argmin(np.abs(rms_times - b)))
                        if rms[idx] >= thresh:
                            drops.append(b)
                    energy_zones = _build_energy_zones(rms, 512 / sr, target_duration)
                del onset_env, beat_frames, rms
            del y
            gc.collect()

        if not beats or not energy_zones:
            with wave.open(str(wav_path), "rb") as wf:
                sr = wf.getframerate()
                n_frames = wf.getnframes()
                raw = wf.readframes(n_frames)
            samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            del raw

            win_size = 1024
            hop = 512
            if samples.size >= win_size * 4 and float(np.max(np.abs(samples))) > 1e-4:
                frames = np.lib.stride_tricks.sliding_window_view(samples, win_size)[
                    ::hop
                ]
                rms_curve = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
                if not energy_zones:
                    energy_zones = _build_energy_zones(rms_curve, hop / sr, target_duration)

                if not beats:
                    window = np.hanning(win_size).astype(np.float32)
                    spec = np.abs(np.fft.rfft(frames * window, axis=1))

                    bass_max_bin = max(3, int(220.0 * win_size / sr))
                    bass_energy = np.sqrt(
                        np.mean(spec[:, 1:bass_max_bin] ** 2, axis=1) + 1e-12
                    )
                    flux = np.sum(np.maximum(0.0, spec[1:] - spec[:-1]), axis=1)
                    flux = np.concatenate([np.zeros(1, dtype=np.float32), flux])

                    def _norm(arr: np.ndarray) -> np.ndarray:
                        hi = float(np.max(arr))
                        lo = float(np.min(arr))
                        if hi - lo < 1e-9:
                            return np.zeros_like(arr)
                        return (arr - lo) / (hi - lo)

                    onset_score = 0.65 * _norm(flux) + 0.35 * _norm(bass_energy)
                    min_dist = max(1, int(0.34 * sr / hop))
                    peaks, _ = signal.find_peaks(
                        onset_score,
                        height=0.24,
                        prominence=0.12,
                        distance=min_dist,
                    )

                    beats = [
                        round(float(p * hop / sr), 3)
                        for p in peaks
                        if 0.25 <= (p * hop / sr) <= target_duration - 0.25
                    ]

                    if peaks.size > 0:
                        peak_bass = bass_energy[peaks]
                        drop_thresh = float(
                            np.mean(bass_energy) + 1.05 * np.std(bass_energy)
                        )
                        beats_set = set(beats)
                        for p, b_val in zip(peaks, peak_bass):
                            t = round(float(p * hop / sr), 3)
                            if b_val >= drop_thresh and t in beats_set:
                                drops.append(t)

                    del window, spec, bass_energy, flux, onset_score, peaks
                del frames, rms_curve
            del samples
            gc.collect()
    finally:
        if wav_path.exists():
            try:
                wav_path.unlink()
            except OSError:
                pass

    if len(beats) < 2:
        step = 1.5 if target_duration >= 6.0 else max(0.5, target_duration / 3.0)
        beats = []
        t = step
        while t < target_duration - 0.35:
            beats.append(round(t, 3))
            t += step

    if not energy_zones:
        energy_zones = [{"start": 0.0, "end": round(target_duration, 2), "zone": "mid_groove"}]

    return sorted(set(beats)), sorted(set(drops)), energy_zones


def classify_time_zone(t: float, energy_zones: list[dict], drops: list[float]) -> str:
    if any(abs(t - d) <= 0.20 for d in drops):
        return "high_drop"
    for z in energy_zones:
        if z["start"] <= t <= z["end"]:
            return z["zone"]
    return "mid_groove"


def deterministic_beat_plan(
    beats: list[float],
    drops: list[float],
    energy_zones: list[dict],
    target_duration: float,
    num_clips: int,
    trend: dict,
) -> list[dict]:
    min_gap = float(trend.get("min_beat_gap", 0.45))
    speed_rule = trend.get("speed_rule", {})
    pref_vfx = trend.get("preferred_vfx", ["beat_zoom"])
    pref_trans = trend.get("preferred_transitions", ["hard_cut"])
    default_grade = trend.get("color_grade", "natural")

    selected_cuts = []
    last_t = 0.0
    for b in beats:
        is_drop = any(abs(b - d) <= 0.15 for d in drops)
        gap = min(min_gap, 0.45) if is_drop else min_gap
        if b - last_t >= gap and (target_duration - b) >= 0.45:
            selected_cuts.append(b)
            last_t = b

    if not selected_cuts and target_duration > 3.0:
        selected_cuts = [round(target_duration / 2.0, 3)]

    boundaries = [0.0] + selected_cuts + [target_duration]
    segments = []
    for idx in range(len(boundaries) - 1):
        start = boundaries[idx]
        end = boundaries[idx + 1]
        mid = (start + end) / 2.0
        zone = classify_time_zone(start, energy_zones, drops)
        if zone == "mid_groove":
            zone = classify_time_zone(mid, energy_zones, drops)

        speed = speed_rule.get(zone, "normal")
        if zone == "high_drop":
            # Prefer high-impact VFX on bass drops
            drop_choices = [v for v in pref_vfx if v in {"camera_shake", "white_flash", "rgb_glitch"}]
            vfx = drop_choices[idx % len(drop_choices)] if drop_choices else pref_vfx[idx % len(pref_vfx)]
        elif zone == "low_buildup":
            vfx = "beat_zoom" if "beat_zoom" in pref_vfx else (pref_vfx[0] if idx % 2 == 0 else "none")
        else:
            vfx = pref_vfx[idx % len(pref_vfx)] if idx % 2 == 0 else "none"

        transition = "hard_cut" if idx == len(boundaries) - 2 else pref_trans[idx % len(pref_trans)]

        segments.append(
            {
                "start": start,
                "end": end,
                "clip_index": idx % num_clips,
                "speed": speed,
                "vfx": vfx,
                "transition": transition,
                "color_grade": default_grade,
            }
        )

    return segments


def validate_and_normalize_plan(
    raw_segments: list,
    target_duration: float,
    num_clips: int,
    beats: list[float],
    drops: list[float],
    energy_zones: list[dict],
    trend: dict,
) -> list[dict]:
    if not isinstance(raw_segments, list) or not raw_segments:
        raise ValueError("Missing or empty 'segments' list.")

    default_grade = trend.get("color_grade", "natural")
    cleaned = []
    for i, item in enumerate(raw_segments):
        if not isinstance(item, dict):
            continue
        try:
            start = float(item["start"])
            end = float(item["end"])
            clip_idx = int(item.get("clip_index", i)) % num_clips
        except (KeyError, TypeError, ValueError):
            continue

        tags = normalize_effect_tags(
            speed=item.get("speed"),
            vfx=item.get("vfx") or item.get("effect"),
            transition=item.get("transition"),
            color_grade=item.get("color_grade"),
            default_color_grade=default_grade,
        )

        start = max(0.0, min(start, target_duration))
        end = max(0.0, min(end, target_duration))
        if end - start >= 0.35:
            cleaned.append(
                {
                    "start": start,
                    "end": end,
                    "clip_index": clip_idx,
                    **tags,
                }
            )

    if not cleaned:
        raise ValueError("No valid segments after sanitization.")

    cleaned.sort(key=lambda s: s["start"])

    # Snap cut boundaries to exact 30fps frame indices to prevent A/V drift
    total_frames = max(1, round(target_duration * FPS))
    min_frames = max(12, round(0.40 * FPS))  # >= 0.40s per segment for clean xfade

    normalized = []
    cursor_frame = 0

    for idx, seg in enumerate(cleaned):
        if cursor_frame >= total_frames:
            break
        desired_end_frame = round(seg["end"] * FPS)
        if idx == len(cleaned) - 1:
            end_frame = total_frames
        else:
            end_frame = max(cursor_frame + min_frames, desired_end_frame)
            if total_frames - end_frame < min_frames:
                end_frame = total_frames

        seg_frames = end_frame - cursor_frame
        if seg_frames <= 0:
            continue

        normalized.append(
            {
                "start": cursor_frame / FPS,
                "end": end_frame / FPS,
                "duration": seg_frames / FPS,
                "frames": seg_frames,
                "clip_index": seg["clip_index"],
                "speed": seg["speed"],
                "vfx": seg["vfx"],
                "transition": seg["transition"],
                "color_grade": seg["color_grade"],
            }
        )
        cursor_frame = end_frame

    if not normalized:
        return validate_and_normalize_plan(
            deterministic_beat_plan(beats, drops, energy_zones, target_duration, num_clips, trend),
            target_duration,
            num_clips,
            beats,
            drops,
            energy_zones,
            trend,
        )

    if cursor_frame < total_frames:
        last = normalized[-1]
        extra = total_frames - cursor_frame
        last["frames"] += extra
        last["end"] = total_frames / FPS
        last["duration"] = last["frames"] / FPS

    # Compute exact frame overlap for outgoing xfade transitions (0 frames on final segment)
    for i, seg in enumerate(normalized):
        if i == len(normalized) - 1 or seg["transition"] == "hard_cut":
            seg["transition"] = "hard_cut"
            seg["overlap_out_frames"] = 0
        else:
            max_safe_overlap = min(8, seg["frames"] // 3, normalized[i + 1]["frames"] // 3)
            if max_safe_overlap < 3:
                seg["transition"] = "hard_cut"
                seg["overlap_out_frames"] = 0
            else:
                seg["overlap_out_frames"] = max_safe_overlap

    return normalized


def consult_ollama_director(
    model_name: str,
    beats: list[float],
    drops: list[float],
    energy_zones: list[dict],
    target_duration: float,
    num_clips: int,
    trend: dict,
) -> tuple[list[dict], str]:
    beats_preview = [round(b, 2) for b in beats[:40]]
    drops_preview = [round(d, 2) for d in drops[:15]]
    zones_preview = energy_zones[:16]

    prompt = (
        "You are an automated viral vertical video editing director. "
        "Given audio duration, beats, bass drops, energy zones, video clip count, and trend rules, "
        "output STRICT JSON ONLY with key 'segments'.\n"
        "Schema:\n"
        '{"segments":[{"start":0.0,"end":1.2,"clip_index":0,"speed":"fast","vfx":"beat_zoom","transition":"slideleft","color_grade":"warm_vibrant"}]}\n'
        "Allowed enum values:\n"
        "- speed: normal, fast, slow (use 'fast' for low_buildup, 'slow' for high_drop)\n"
        "- vfx: none, beat_zoom, camera_shake, rgb_glitch, white_flash, vignette_glow, film_grain\n"
        "- transition: hard_cut, slideleft, wipeup, smoothleft, circleopen, fade\n"
        "- color_grade: natural, warm_vibrant, moody_dark, high_contrast_teal_orange\n"
        "Rules:\n"
        f"- Timeline MUST start at 0.0, be contiguous, and end at {round(target_duration, 2)}.\n"
        f"- clip_index must be integer 0..{num_clips - 1}; each segment >= 0.40s.\n"
        f"- Trend Name: {trend['name']}\n"
        f"- Trend Instruction: {trend['prompt_instruction']}\n"
        f"- Speed Rule: {trend['speed_rule']}\n"
        f"- Preferred VFX: {trend['preferred_vfx']}, Preferred Transitions: {trend['preferred_transitions']}, Color Grade: {trend['color_grade']}\n"
        f"- Beats (sec): {beats_preview}\n"
        f"- Bass Drops (sec): {drops_preview}\n"
        f"- RMS Energy Zones: {zones_preview}\n"
    )

    payload = {
        "model": model_name,
        "prompt": prompt,
        "format": "json",
        "stream": False,
        "options": {
            "temperature": 0.25,
            "num_predict": 1200,
        },
    }

    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=OLLAMA_TIMEOUT_SEC)
        resp.raise_for_status()
        body = resp.json()
        raw_text = str(body.get("response", "")).strip()
        raw_text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text, flags=re.IGNORECASE)
        parsed = json.loads(raw_text)
        raw_segments = parsed.get("segments", [])
        plan = validate_and_normalize_plan(
            raw_segments, target_duration, num_clips, beats, drops, energy_zones, trend
        )
        return plan, f"Ollama ({model_name})"
    except Exception as exc:
        update_status(
            log=f"Ollama unavailable/invalid ({exc}). Falling back to deterministic Beat-Sync planner."
        )
        fallback_raw = deterministic_beat_plan(
            beats, drops, energy_zones, target_duration, num_clips, trend
        )
        plan = validate_and_normalize_plan(
            fallback_raw, target_duration, num_clips, beats, drops, energy_zones, trend
        )
        return plan, "Deterministic Beat-Sync Fallback"


def render_segment(
    clip_info: dict,
    seek_offset: float,
    render_duration: float,
    render_frames: int,
    speed: str,
    vfx: str,
    color_grade: str,
    crop_mode: str,
    out_path: Path,
) -> None:
    clip_path = clip_info["path"]
    clip_dur = clip_info["duration"]
    needed_source_dur = get_source_duration_needed(render_duration, speed)
    filter_graph = build_segment_filter_graph(
        crop_mode=crop_mode,
        speed=speed,
        vfx=vfx,
        color_grade=color_grade,
    )

    cmd = ["ffmpeg", "-y", "-threads", FFMPEG_THREADS]
    if clip_dur >= needed_source_dur + 0.25:
        max_start = max(0.0, clip_dur - needed_source_dur - 0.20)
        safe_seek = seek_offset % max_start if max_start > 0.05 else 0.0
        cmd.extend(["-ss", f"{safe_seek:.3f}", "-i", str(clip_path)])
    else:
        cmd.extend(["-stream_loop", "-1", "-i", str(clip_path)])

    cmd.extend(
        [
            "-filter_complex",
            filter_graph,
            "-map",
            "[vout]",
            "-an",
            "-frames:v",
            str(render_frames),
            "-t",
            f"{render_duration:.6f}",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "18",
            "-g",
            str(FPS),
            "-keyint_min",
            str(FPS),
            "-pix_fmt",
            "yuv420p",
            "-r",
            str(FPS),
            "-video_track_timescale",
            "30000",
            str(out_path),
        ]
    )
    run_cmd(cmd, timeout=240)


def merge_nodes_pairwise_tree(nodes: list[dict], work_dir: Path) -> Path:
    """
    Anti-OOM sequential pairwise tree merge:
    Never opens more than 2 FFmpeg decoders at once while preserving exact beat offsets.
    """
    round_idx = 0
    while len(nodes) > 1:
        next_nodes: list[dict] = []
        pair_idx = 0
        i = 0
        while i < len(nodes):
            if i + 1 >= len(nodes):
                next_nodes.append(nodes[i])
                i += 1
                continue

            left = nodes[i]
            right = nodes[i + 1]
            merged_path = work_dir / f"merge_r{round_idx}_{pair_idx:03d}.mp4"
            merged_timeline_frames = left["timeline_frames"] + right["timeline_frames"]
            out_overlap = right["out_overlap_frames"]

            if left["out_overlap_frames"] == 0:
                pair_txt = work_dir / f"pair_r{round_idx}_{pair_idx:03d}.txt"
                with pair_txt.open("w", encoding="utf-8") as pf:
                    for p in (left["path"], right["path"]):
                        escaped = str(p).replace("'", "'\\''")
                        pf.write(f"file '{escaped}'\n")
                run_cmd(
                    [
                        "ffmpeg",
                        "-y",
                        "-f",
                        "concat",
                        "-safe",
                        "0",
                        "-i",
                        str(pair_txt),
                        "-c:v",
                        "copy",
                        str(merged_path),
                    ],
                    timeout=180,
                )
                try:
                    pair_txt.unlink()
                except OSError:
                    pass
            else:
                xfade_dur = left["out_overlap_frames"] / FPS
                xfade_offset = left["timeline_frames"] / FPS
                total_out_frames = merged_timeline_frames + out_overlap
                xfade_graph = build_xfade_filter(
                    transition=left["out_transition"],
                    duration_sec=xfade_dur,
                    offset_sec=xfade_offset,
                )
                run_cmd(
                    [
                        "ffmpeg",
                        "-y",
                        "-threads",
                        FFMPEG_THREADS,
                        "-i",
                        str(left["path"]),
                        "-i",
                        str(right["path"]),
                        "-filter_complex",
                        xfade_graph,
                        "-map",
                        "[vout]",
                        "-an",
                        "-frames:v",
                        str(total_out_frames),
                        "-c:v",
                        "libx264",
                        "-preset",
                        "ultrafast",
                        "-crf",
                        "18",
                        "-g",
                        str(FPS),
                        "-keyint_min",
                        str(FPS),
                        "-pix_fmt",
                        "yuv420p",
                        "-r",
                        str(FPS),
                        "-video_track_timescale",
                        "30000",
                        str(merged_path),
                    ],
                    timeout=240,
                )

            for old_path in (left["path"], right["path"]):
                try:
                    old_path.unlink()
                except OSError:
                    pass

            next_nodes.append(
                {
                    "path": merged_path,
                    "timeline_frames": merged_timeline_frames,
                    "out_transition": right["out_transition"],
                    "out_overlap_frames": out_overlap,
                }
            )
            gc.collect()
            pair_idx += 1
            i += 2

        nodes = next_nodes
        round_idx += 1

    return nodes[0]["path"]


def process_reel_job(
    job_id: str,
    job_upload_dir: Path,
    job_work_dir: Path,
    video_paths: list[Path],
    audio_path: Path,
    style: str,
    ollama_model: str,
    crop_mode: str,
    max_duration_sec: float,
) -> None:
    with pipeline_lock:
        try:
            trend = get_trend_by_name(style)

            # --------------------------------------------------------------
            # STEP 1: Media Inspection
            # --------------------------------------------------------------
            update_status(
                step=1,
                progress=10,
                message="Step 1/4: Inspecting video clips & audio...",
                log=f"Probing {len(video_paths)} video(s) and audio track via ffprobe.",
            )
            audio_info = probe_media(audio_path)
            if not audio_info["has_audio"] or audio_info["duration"] < 0.5:
                raise RuntimeError("Uploaded audio file has no valid audio stream.")

            video_infos = []
            for vp in video_paths:
                info = probe_media(vp)
                if info["has_video"] and info["duration"] >= 0.25:
                    video_infos.append(info)
                else:
                    update_status(log=f"Skipping invalid video file: {vp.name}")

            if not video_infos:
                raise RuntimeError("No valid video clips were found.")

            raw_audio_dur = audio_info["duration"]
            if max_duration_sec > 0:
                target_duration = min(raw_audio_dur, max_duration_sec)
            else:
                target_duration = raw_audio_dur

            total_frames = max(FPS, round(target_duration * FPS))
            target_duration = total_frames / FPS

            update_status(
                duration=target_duration,
                progress=20,
                log=(
                    f"Verified {len(video_infos)} clip(s); target = {target_duration:.2f}s "
                    f"({total_frames} frames @ {FPS}fps); trend = '{trend['name']}'."
                ),
            )
            gc.collect()

            # --------------------------------------------------------------
            # STEP 2: Beat, Drop & RMS Energy Curve Detection
            # --------------------------------------------------------------
            update_status(
                step=2,
                progress=30,
                message="Step 2/4: Detecting beats, bass drops & RMS energy curve...",
                log="Extracting mono 22.05kHz WAV for beat + buildup/drop energy analysis.",
            )
            wav_path = job_work_dir / "analysis_mono.wav"
            beats, drops, energy_zones = detect_beats_drops_and_energy(
                audio_path, wav_path, target_duration
            )
            buildup_count = sum(1 for z in energy_zones if z["zone"] == "low_buildup")
            drop_zone_count = sum(1 for z in energy_zones if z["zone"] == "high_drop")
            energy_summary = f"{buildup_count} fast buildup / {drop_zone_count} slow drop"
            update_status(
                beats_count=len(beats),
                drops_count=len(drops),
                energy_summary=energy_summary,
                progress=42,
                log=f"Detected {len(beats)} beat(s), {len(drops)} bass drop(s), and {len(energy_zones)} RMS energy zone(s).",
            )
            gc.collect()

            # --------------------------------------------------------------
            # STEP 3: Ollama Editing Director (with Deterministic Fallback)
            # --------------------------------------------------------------
            update_status(
                step=3,
                progress=48,
                message=f"Step 3/4: Directing speed ramps & VFX via {ollama_model}...",
                log=f"Requesting structured JSON plan (speed/vfx/transition/color_grade) from {ollama_model}.",
            )
            plan, plan_source = consult_ollama_director(
                model_name=ollama_model,
                beats=beats,
                drops=drops,
                energy_zones=energy_zones,
                target_duration=target_duration,
                num_clips=len(video_infos),
                trend=trend,
            )
            update_status(
                plan_source=plan_source,
                progress=54,
                log=f"Edit plan ready ({len(plan)} segments) via {plan_source}.",
            )
            gc.collect()

            # --------------------------------------------------------------
            # STEP 4: Sequential FFmpeg Rendering + Pairwise xfade Merge
            # --------------------------------------------------------------
            update_status(
                step=4,
                progress=56,
                message="Step 4/4: Rendering speed-ramped 9:16 segments...",
                log=f"Rendering {len(plan)} segments sequentially ({crop_mode}).",
            )

            clip_cursors = [0.0 for _ in video_infos]
            nodes: list[dict] = []
            total_segs = len(plan)

            for idx, seg in enumerate(plan):
                c_idx = seg["clip_index"]
                clip_info = video_infos[c_idx]
                seg_path = job_work_dir / f"seg_{idx:04d}.mp4"
                render_frames = seg["frames"] + seg["overlap_out_frames"]
                render_duration = render_frames / FPS

                pct = 56 + int(((idx + 1) / max(1, total_segs)) * 26)
                update_status(
                    progress=pct,
                    message=(
                        f"Step 4/4: Segment {idx + 1}/{total_segs} "
                        f"[{seg['speed']} | {seg['vfx']} | {seg['transition']}]"
                    ),
                )

                render_segment(
                    clip_info=clip_info,
                    seek_offset=clip_cursors[c_idx],
                    render_duration=render_duration,
                    render_frames=render_frames,
                    speed=seg["speed"],
                    vfx=seg["vfx"],
                    color_grade=seg["color_grade"],
                    crop_mode=crop_mode,
                    out_path=seg_path,
                )
                clip_cursors[c_idx] += get_source_duration_needed(render_duration, seg["speed"])
                nodes.append(
                    {
                        "path": seg_path,
                        "timeline_frames": seg["frames"],
                        "out_transition": seg["transition"],
                        "out_overlap_frames": seg["overlap_out_frames"],
                    }
                )
                gc.collect()

            update_status(
                progress=85,
                message="Step 4/4: Applying xfade transitions (pairwise anti-OOM merge)...",
                log="Stitching segments via pairwise tree merge with exact beat offsets.",
            )
            master_video = merge_nodes_pairwise_tree(nodes, job_work_dir)

            update_status(
                progress=93,
                message="Step 4/4: Normalizing audio & exporting final 9:16 MP4...",
                log="Merging loudnorm audio and encoding libx264 ultrafast (-crf 23).",
            )

            out_filename = f"AutoReel_{time.strftime('%Y%m%d_%H%M%S')}_{job_id[:6]}.mp4"
            final_output = OUTPUT_DIR / out_filename

            merge_cmd = [
                "ffmpeg",
                "-y",
                "-threads",
                FFMPEG_THREADS,
                "-i",
                str(master_video),
                "-i",
                str(audio_path),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-r",
                str(FPS),
                "-c:a",
                "aac",
                "-ac",
                "2",
                "-ar",
                "44100",
                "-b:a",
                "192k",
                "-af",
                "loudnorm=I=-14:TP=-1.5:LRA=11",
                "-t",
                f"{target_duration:.6f}",
                "-movflags",
                "+faststart",
                str(final_output),
            ]
            run_cmd(merge_cmd, timeout=300)

            update_status(
                state="completed",
                step=4,
                progress=100,
                message="Reel rendered successfully! Ready to preview & download.",
                log=f"Exported {out_filename} ({final_output.stat().st_size // 1024} KB).",
                output_url=f"/outputs/{out_filename}",
                download_url=f"/download/{out_filename}",
                filename=out_filename,
            )

        except Exception as exc:
            update_status(
                state="error",
                progress=0,
                message="Rendering failed.",
                log=f"ERROR: {exc}",
                error=str(exc),
            )
        finally:
            shutil.rmtree(job_work_dir, ignore_errors=True)
            shutil.rmtree(job_upload_dir, ignore_errors=True)
            gc.collect()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/trends", methods=["GET", "POST"])
def api_trends():
    if request.method == "GET":
        return jsonify({"trends": load_trends()})

    try:
        payload = request.get_json(force=True, silent=False)
        saved = save_trends(payload)
        return jsonify({"status": "saved", "count": len(saved), "trends": saved})
    except Exception as exc:
        return jsonify({"error": f"Invalid trends JSON: {exc}"}), 400


@app.route("/api/health", methods=["GET"])
def api_health():
    ffmpeg_ok = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
    ollama_ok = False
    models: list[str] = []
    try:
        r = requests.get(OLLAMA_TAGS_URL, timeout=2)
        if r.ok:
            ollama_ok = True
            models = [m.get("name", "") for m in r.json().get("models", []) if m.get("name")]
    except Exception:
        ollama_ok = False

    return jsonify(
        {
            "ffmpeg": ffmpeg_ok,
            "ollama": ollama_ok,
            "models": models,
            "librosa": HAS_LIBROSA,
        }
    )


@app.route("/api/generate", methods=["POST"])
def api_generate():
    if pipeline_lock.locked():
        return jsonify({"error": "A render job is already in progress."}), 409

    uploaded_videos = request.files.getlist("videos")
    uploaded_audio = request.files.get("audio")

    if not uploaded_videos or all(not f.filename for f in uploaded_videos):
        return jsonify({"error": "Please select at least one video clip."}), 400
    if not uploaded_audio or not uploaded_audio.filename:
        return jsonify({"error": "Please select an audio/music file."}), 400

    style = request.form.get("style", "").strip()
    if not style:
        style = load_trends()[0]["name"]

    crop_mode = request.form.get("crop_mode", "center_crop").strip()
    if crop_mode not in VALID_CROP_MODES:
        crop_mode = "center_crop"

    ollama_model = request.form.get("ollama_model", "qwen2.5-coder:3b").strip()
    if not ollama_model:
        ollama_model = "qwen2.5-coder:3b"

    try:
        max_duration_sec = float(request.form.get("max_duration", "45"))
    except ValueError:
        max_duration_sec = 45.0

    job_id = uuid.uuid4().hex[:12]
    job_upload_dir = UPLOAD_DIR / job_id
    job_work_dir = WORK_DIR / job_id
    job_upload_dir.mkdir(parents=True, exist_ok=True)
    job_work_dir.mkdir(parents=True, exist_ok=True)

    saved_videos: list[Path] = []
    try:
        for idx, vf in enumerate(uploaded_videos):
            if not vf.filename:
                continue
            safe_v = make_safe_filename(vf.filename, "clip", idx)
            dest = job_upload_dir / safe_v
            vf.save(str(dest))
            saved_videos.append(dest)

        safe_a = make_safe_filename(uploaded_audio.filename, "audio", 0)
        saved_audio = job_upload_dir / safe_a
        uploaded_audio.save(str(saved_audio))
    except Exception as exc:
        shutil.rmtree(job_upload_dir, ignore_errors=True)
        shutil.rmtree(job_work_dir, ignore_errors=True)
        return jsonify({"error": f"Failed to save uploads: {exc}"}), 500

    if not saved_videos:
        shutil.rmtree(job_upload_dir, ignore_errors=True)
        shutil.rmtree(job_work_dir, ignore_errors=True)
        return jsonify({"error": "No valid video files uploaded."}), 400

    reset_status(job_id)

    worker = threading.Thread(
        target=process_reel_job,
        args=(
            job_id,
            job_upload_dir,
            job_work_dir,
            saved_videos,
            saved_audio,
            style,
            ollama_model,
            crop_mode,
            max_duration_sec,
        ),
        daemon=True,
    )
    worker.start()

    return jsonify({"job_id": job_id, "status": "started"})


@app.route("/status", methods=["GET"])
@app.route("/api/status", methods=["GET"])
def api_status():
    with state_lock:
        return jsonify(dict(job_state))


@app.route("/outputs/<path:filename>", methods=["GET"])
def serve_output(filename: str):
    safe_name = secure_filename(filename)
    return send_from_directory(str(OUTPUT_DIR), safe_name, conditional=True)


@app.route("/download/<path:filename>", methods=["GET"])
def download_output(filename: str):
    safe_name = secure_filename(filename)
    return send_from_directory(str(OUTPUT_DIR), safe_name, as_attachment=True)


if __name__ == "__main__":
    load_trends()
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)

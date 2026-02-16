import os
import csv
import subprocess
import shutil
from pathlib import Path

# =========================
# USER CONFIG
# =========================

CSV_PATH = r"C:\Users\HP\Documents\Social Psychology\Small Talk\final_scene_timestamp.csv"            # scene timestamp CSV
INPUT_FOLDER = r"C:\Users\HP\Documents\Social Psychology\Small Talk\all videos"       # folder containing input video clips
OUTPUT_FOLDER = r"C:\Users\HP\Documents\Social Psychology\Small Talk\Trimmed Clips by Duration"    # output folder for trimmed clips

VIDEO_EXTENSIONS = (".mp4", ".mov", ".mkv", ".webm")

CRF = "16"
PRESET = "slow"
AUDIO_BITRATE = "192k"

# =========================
# INTERNAL HELPERS
# =========================

def run(cmd):
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

def get_fps(video_path):
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=avg_frame_rate",
        "-of", "default=noprint_wrappers=1:nokey=1",
        video_path
    ]
    out = subprocess.check_output(cmd).decode().strip()
    num, den = out.split("/")
    return float(num) / float(den)

def get_duration(video_path):
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        video_path
    ]
    return float(subprocess.check_output(cmd).decode().strip())

def trim_clip(src, out, duration):
    cmd = [
        "ffmpeg", "-y",
        "-ss", "0",
        "-to", f"{duration:.6f}",
        "-i", src,
        "-map", "0:v:0",
        "-map", "0:a:0?",
        "-c:v", "libx264",
        "-preset", PRESET,
        "-crf", CRF,
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", AUDIO_BITRATE,
        "-movflags", "+faststart",
        out
    ]
    run(cmd)

# =========================
# LOAD SCENE CSV
# =========================

scenes = []
with open(CSV_PATH, newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        scenes.append({
            "scene": int(row["scene"]),
            "start": float(row["scene_start_time"]),
            "end": float(row["scene_end_time"])
        })

scenes.sort(key=lambda x: x["scene"])

# =========================
# LOAD INPUT CLIPS
# =========================

clips = sorted([
    f for f in os.listdir(INPUT_FOLDER)
    if f.lower().endswith(VIDEO_EXTENSIONS)
])

if len(clips) < len(scenes):
    raise RuntimeError("Not enough input clips for scene count")

# =========================
# MAIN PROCESSING LOOP
# =========================

Path(OUTPUT_FOLDER).mkdir(parents=True, exist_ok=True)

actual_total_time = 0.0

print("\n===== PRECISION TRIMMING STARTED =====\n")

for i, scene in enumerate(scenes):
    src_clip = os.path.join(INPUT_FOLDER, clips[i])
    out_clip = os.path.join(OUTPUT_FOLDER, f"scene_{scene['scene']:04d}.mp4")

    expected_duration = scene["end"] - scene["start"]

    fps = get_fps(src_clip)
    frame_time = 1.0 / fps
    threshold = 0.5 * frame_time

    temp_out = out_clip + ".tmp.mp4"

    # ---- Normal Trim (round) ----
    trim_clip(src_clip, temp_out, expected_duration)
    actual_duration = get_duration(temp_out)

    new_total = actual_total_time + actual_duration
    expected_total = scene["end"]

    deviation = expected_total - new_total

    # ---- Correction Decision ----
    if deviation > threshold:
        target_frames = int((expected_duration * fps) + 1)
        corrected_duration = target_frames / fps
        os.remove(temp_out)
        trim_clip(src_clip, temp_out, corrected_duration)
        actual_duration = get_duration(temp_out)

    elif deviation < -threshold:
        target_frames = int((expected_duration * fps) - 1)
        corrected_duration = max(target_frames / fps, 0)
        os.remove(temp_out)
        trim_clip(src_clip, temp_out, corrected_duration)
        actual_duration = get_duration(temp_out)

    shutil.move(temp_out, out_clip)

    actual_total_time += actual_duration
    deviation = scene["end"] - actual_total_time

    print(
        f"Scene {scene['scene']:03d} | "
        f"FPS: {fps:.3f} | "
        f"Expected: {expected_duration:.4f}s | "
        f"Actual: {actual_duration:.4f}s | "
        f"Deviation: {deviation * 1000:.2f} ms"
    )

print("\n===== TRIMMING COMPLETE =====")
print(f"Final total deviation: {deviation * 1000:.3f} ms\n")

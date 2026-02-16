import os
import cv2
import json
import subprocess
import numpy as np
import pandas as pd
from tqdm import tqdm

# ---------------- USER CONFIG ----------------

INPUT_CSV = r"C:\Users\HP\Documents\Social Psychology\Small Talk\final_scene_timestamp.csv"
VIDEO_FOLDER = r"C:\Users\HP\Documents\Social Psychology\Small Talk\Trimmed Clips"
OUTPUT_FOLDER = r"C:\Users\HP\Documents\Social Psychology\Small Talk\Adjusted Clips"
LUT_FOLDER = r"C:/Users/HP/Documents/Video Psychology/Channel/LUTs"

PROCESSED_VIDEO_FOLDER = os.path.join(OUTPUT_FOLDER, "processed_videos")
REPORT_CSV = os.path.join(OUTPUT_FOLDER, "visual_audit_report.csv")
CACHE_FILE = os.path.join(OUTPUT_FOLDER, "visual_cache.json")

os.makedirs(PROCESSED_VIDEO_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ---------------- CACHE ----------------

if os.path.exists(CACHE_FILE):
    with open(CACHE_FILE, "r") as f:
        CACHE = json.load(f)
else:
    CACHE = {}

def save_cache():
    with open(CACHE_FILE, "w") as f:
        json.dump(CACHE, f, indent=2)

# ---------------- EMOTION → LUT MAP ----------------

EMOTION_LUT_MAP = {
    "excited":     "FG_CineVibrant.cube",
    "happy":       "FG_CineWarm.cube",
    "calm":        "Faded 47.CUBE",
    "sad":         "FG_CineCold.cube",
    "tense":       "FG_CineDrama.cube",
    "confident":   "FG_CineBright.cube",
    "curious":     "Fusion 88.CUBE",
    "reflective":  "Reeve 38.CUBE",
    "respectful":  "FG_CineBasic.cube",
    "warm":        "MagicHour.cube",
    "neutral":     "NaturalBoost.cube",
}

# ---------------- VIDEO ANALYSIS ----------------

def analyze_video_metrics(video_path, sample_every=15):
    cap = cv2.VideoCapture(video_path)
    brightness_vals, contrast_vals, saturation_vals = [], [], []
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        if frame_count % sample_every != 0:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness_vals.append(np.mean(gray))
        contrast_vals.append(np.std(gray))

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        saturation_vals.append(np.mean(hsv[..., 1]))

    cap.release()

    return (
        float(np.mean(brightness_vals)),
        float(np.mean(contrast_vals)),
        float(np.mean(saturation_vals)),
    )

def compute_laplacian_variance(video_path, sample_every=20, max_frames=80):
    cap = cv2.VideoCapture(video_path)
    values = []
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        if frame_count % sample_every != 0:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        values.append(cv2.Laplacian(gray, cv2.CV_64F).var())

        if len(values) >= max_frames:
            break

    cap.release()
    return float(np.mean(values)) if values else 0.0

# ---------------- SEVERITY ----------------

def clamp(v, lo=0.0, hi=1.0):
    return max(lo, min(hi, v))

def compute_dark_severity(b, c):
    return max(clamp((80 - b) / 80), clamp((35 - c) / 35))

def compute_bright_severity(b):
    return clamp((b - 180) / 75)

def compute_flat_severity(c):
    return clamp((30 - c) / 30)

def compute_oversat_severity(s):
    return clamp((s - 140) / 115)

# ---------------- CORRECTION LOGIC ----------------

def decide_correction(b, c, s):
    dark = compute_dark_severity(b, c)
    bright = compute_bright_severity(b)
    flat = compute_flat_severity(c)
    oversat = compute_oversat_severity(s)

    if dark > 0.25: return "dark_broken", dark
    if bright > 0.25: return "bright_broken", bright
    if flat > 0.25: return "flat", flat
    if oversat > 0.25: return "oversaturated", oversat

    return None, 0

# ---------------- FFmpeg ----------------

def build_filter_chain(corr, sev, edge, emotion):

    chain_parts = []

    # LUT (only if NOT broken)
    if corr is None:
        lut_name = EMOTION_LUT_MAP.get(emotion, EMOTION_LUT_MAP["neutral"])
        lut_path = os.path.join(LUT_FOLDER, lut_name)
        if os.path.exists(lut_path):
            chain_parts.append(f"lut3d='{lut_path}'")

    # Emotional micro grading
    EMO_EQ = {
        "excited":     "brightness=0.03:contrast=1.18:saturation=1.18",
        "happy":       "brightness=0.03:contrast=1.12:saturation=1.12",
        "calm":        "brightness=-0.01:contrast=0.95:saturation=0.95",
        "sad":         "brightness=-0.05:contrast=1.10:saturation=0.80",
        "tense":       "brightness=-0.04:contrast=1.25:saturation=0.90",
        "confident":   "brightness=0.02:contrast=1.15:saturation=1.05",
        "curious":     "brightness=0.01:contrast=1.08:saturation=1.10",
        "reflective":  "brightness=-0.02:contrast=1.00:saturation=0.90",
        "respectful":  "brightness=0.00:contrast=1.05:saturation=1.00",
        "warm":        "brightness=0.02:contrast=1.05:saturation=1.08",
        "neutral":     "brightness=0:contrast=1:saturation=1"
    }

    chain_parts.append(f"eq={EMO_EQ.get(emotion, EMO_EQ['neutral'])}")

    # Perceptual sharpening
    sharp = 0.12 if edge < 80 else 0.08
    chain_parts.append(f"unsharp=luma_msize_x=7:luma_msize_y=7:luma_amount={sharp:.4f}")

    return ",".join(chain_parts)

# ---------------- PROCESS ----------------

def process_video(inp, out, chain):
    temp_out = out + ".tmp.mp4"
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", inp,
        "-vf", chain,
        "-c:v", "libx264", "-preset", "slow", "-crf", "16",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "-c:a", "copy",
        temp_out
    ]
    subprocess.run(cmd, check=True)
    os.replace(temp_out, out)

# ---------------- MAIN ----------------

def main():
    df = pd.read_csv(INPUT_CSV)
    rows = []

    print("\n🎬 STARTING EMOTIONAL CINEMATIC PROCESSING\n")

    for _, row in tqdm(df.iterrows(), total=len(df)):
        scene = int(row["scene"])
        emotion = row["emotion"].lower()

        name = f"scene_{scene:04d}.mp4"
        inp = os.path.join(VIDEO_FOLDER, name)
        out = os.path.join(PROCESSED_VIDEO_FOLDER, name)

        b1, c1, s1 = analyze_video_metrics(inp)
        edge = compute_laplacian_variance(inp)

        corr, sev = decide_correction(b1, c1, s1)
        chain = build_filter_chain(corr, sev, edge, emotion)

        process_video(inp, out, chain)

        b2, c2, s2 = analyze_video_metrics(out)

        rows.append({
            "scene": scene,
            "emotion": emotion,
            "brightness_before": round(b1,2),
            "contrast_before": round(c1,2),
            "saturation_before": round(s1,2),
            "brightness_after": round(b2,2),
            "contrast_after": round(c2,2),
            "saturation_after": round(s2,2),
            "correction": corr,
            "ffmpeg_chain": chain
        })

    pd.DataFrame(rows).to_csv(REPORT_CSV, index=False)
    save_cache()

    print("\n🔥 CINEMATIC EMOTIONAL ENHANCEMENT COMPLETE")
    print("Output:", PROCESSED_VIDEO_FOLDER)

if __name__ == "__main__":
    main()
import os, csv, math, subprocess, json, random
from pathlib import Path
import cv2
import numpy as np

# =========================================================
# ---------- YOUR INPUTS ----------------------------------
# =========================================================

INPUT_FOLDER  = r"C:\Users\HP\Youtube_Project\No_Try_At_Work\all videos"
CSV_FILE      = r"C:\Users\HP\Youtube_Project\No_Try_At_Work\final_scene_timestamp.csv"
OUTPUT_FOLDER = r"C:\Users\HP\Youtube_Project\No_Try_At_Work\tansitioned_clips"

# =========================================================
# CONFIG
# =========================================================

MIN_TRANSITION_SEC = 0.15   # minimum visible transition
CRF = "18"
PRESET = "medium"
AUDIO_BITRATE = "192k"

Path(OUTPUT_FOLDER).mkdir(parents=True, exist_ok=True)

# =========================================================
# FFPROBE HELPERS
# =========================================================

def ffprobe_json(path):
    cmd = ["ffprobe","-v","error","-print_format","json",
           "-show_streams","-show_format",path]
    return json.loads(subprocess.check_output(cmd))

def get_fps(path):
    info = ffprobe_json(path)
    for s in info["streams"]:
        if s["codec_type"]=="video":
            n,d = s["r_frame_rate"].split("/")
            return float(n)/float(d)
    raise RuntimeError("FPS not detected")

def get_duration(path):
    return float(ffprobe_json(path)["format"]["duration"])

# =========================================================
# READ CSV → get s_n (scene durations in seconds)
# =========================================================

scenes = []
with open(CSV_FILE, newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        scenes.append({
            "scene": int(row["scene"]),
            "start": float(row["scene_start_time"]),
            "end": float(row["scene_end_time"])
        })

scenes.sort(key=lambda x: x["scene"])

# =========================================================
# LOAD ORIGINAL CLIPS
# =========================================================

clips = sorted([
    f for f in os.listdir(INPUT_FOLDER)
    if f.lower().endswith((".mp4",".mov",".mkv",".webm"))
])

if len(clips) < len(scenes):
    raise RuntimeError("Not enough clips for scenes")

clip_paths = [os.path.join(INPUT_FOLDER, c) for c in clips[:len(scenes)]]

# =========================================================
# STEP 1 — COMPUTE s_n AND c_n IN FRAMES
# =========================================================

FPS = get_fps(clip_paths[0])
MIN_T_FRAMES = int(round(MIN_TRANSITION_SEC * FPS))

scene_frames = []
clip_frames = []

print("\n===== COMPUTING FRAME COUNTS =====\n")

for i,p in enumerate(clip_paths):
    s_sec = scenes[i]["end"] - scenes[i]["start"]
    sf = int(round(s_sec * FPS))
    cf = int(round(get_duration(p) * FPS))
    scene_frames.append(sf)
    clip_frames.append(cf)

    print(f"Scene {scenes[i]['scene']:03d}:  s_n = {sf} frames,  c_n = {cf} frames")

N = len(clip_paths)

# =========================================================
# STEP 2 — COMPUTE t_n
# =========================================================

t = [0]*(N+1)
print("\n===== COMPUTING t_n (10% rule + 0.15s floor) =====\n")

for i in range(1, N):
    raw = int(round(0.10 * min(scene_frames[i-1], scene_frames[i])))
    t[i] = max(raw, MIN_T_FRAMES)
    print(f"t_{i} = {t[i]} frames")

t[0] = 0
t[N] = 0

# =========================================================
# STEP 3 — COMPUTE u_n
# =========================================================

u = [scene_frames[i] - t[i] - t[i-1] for i in range(N)]

print("\n===== COMPUTING u_n =====\n")
for i in range(N):
    print(f"u_{i+1} = {u[i]} frames")

# =========================================================
# HELPER: pairwise duplication
# =========================================================

def duplicate_pairwise(frames):
    out = []
    for f in frames:
        out.append(f)
        out.append(f)
    return out

# =========================================================
# TRANSITION FUNCTIONS
# =========================================================

def fade_transition(A, B, alpha):
    return cv2.addWeighted(A, 1-alpha, B, alpha, 0)

def slide_transition(A, B, alpha):
    h, w, _ = A.shape
    shift = int(alpha * w)

    out = A.copy()
    out[:, :shift] = B[:, :shift]  # B slides in from left
    return out

def wipe_transition(A, B, alpha):
    h, w, _ = A.shape
    mask_x = int(alpha * w)

    out = A.copy()
    out[:, :mask_x] = B[:, :mask_x]
    return out

def slide_right(A, B, alpha):
    h, w, _ = A.shape
    shift = int(alpha * w)
    out = A.copy()
    out[:, w-shift:] = B[:, w-shift:]
    return out

def slide_down(A, B, alpha):
    h, w, _ = A.shape
    shift = int(alpha * h)
    out = A.copy()
    out[:shift, :] = B[:shift, :]
    return out

def slide_up(A, B, alpha):
    h, w, _ = A.shape
    shift = int(alpha * h)
    out = A.copy()
    out[h-shift:, :] = B[h-shift:, :]
    return out

def circle_wipe(A, B, alpha):
    h, w, _ = A.shape
    cx, cy = w//2, h//2
    radius = int(alpha * min(w, h)//2)

    out = A.copy()
    for y in range(h):
        for x in range(w):
            if (x-cx)**2 + (y-cy)**2 <= radius**2:
                out[y, x] = B[y, x]
    return out

def diamond_wipe(A, B, alpha):
    h, w, _ = A.shape
    cx, cy = w//2, h//2
    limit = int(alpha * min(w, h))

    out = A.copy()
    for y in range(h):
        for x in range(w):
            if abs(x-cx) + abs(y-cy) <= limit:
                out[y, x] = B[y, x]
    return out

def diagonal_wipe(A, B, alpha):
    h, w, _ = A.shape
    limit = int(alpha * (w + h))

    out = A.copy()
    for y in range(h):
        for x in range(w):
            if x + y <= limit:
                out[y, x] = B[y, x]
    return out

def diagonal_wipe_rev(A, B, alpha):
    h, w, _ = A.shape
    limit = int(alpha * (w + h))

    out = A.copy()
    for y in range(h):
        for x in range(w):
            if (w-x) + y <= limit:
                out[y, x] = B[y, x]
    return out

def vertical_split(A, B, alpha):
    h, w, _ = A.shape
    split = int(alpha * w/2)

    out = A.copy()
    out[:, :split] = B[:, :split]
    out[:, w-split:] = B[:, w-split:]
    return out

def horizontal_split(A, B, alpha):
    h, w, _ = A.shape
    split = int(alpha * h/2)

    out = A.copy()
    out[:split, :] = B[:split, :]
    out[h-split:, :] = B[h-split:, :]
    return out

def zoom_in(A, B, alpha):
    h, w, _ = A.shape
    scale = max(1, int((1-alpha) * min(h, w)))

    out = A.copy()
    B_small = cv2.resize(B, (scale, scale))
    y0 = (h-scale)//2
    x0 = (w-scale)//2
    out[y0:y0+scale, x0:x0+scale] = B_small
    return out

def zoom_out(A, B, alpha):
    h, w, _ = A.shape
    scale = max(1, int(alpha * min(h, w)))

    out = B.copy()
    A_small = cv2.resize(A, (scale, scale))
    y0 = (h-scale)//2
    x0 = (w-scale)//2
    out[y0:y0+scale, x0:x0+scale] = A_small
    return out

def cross_wipe(A, B, alpha):
    h, w, _ = A.shape
    mid_h, mid_w = int(alpha*h), int(alpha*w)

    out = A.copy()
    out[:mid_h, :] = B[:mid_h, :]
    out[:, :mid_w] = B[:, :mid_w]
    return out

def checker_wipe(A, B, alpha):
    h, w, _ = A.shape
    block = max(1, int((1-alpha)*20))

    out = A.copy()
    for y in range(0, h, block):
        for x in range(0, w, block):
            if (x//block + y//block) % 2 == 0:
                out[y:y+block, x:x+block] = B[y:y+block, x:x+block]
    return out

def random_dissolve(A, B, alpha):
    mask = np.random.rand(*A.shape[:2]) < alpha
    out = A.copy()
    out[mask] = B[mask]
    return out

def spiral_wipe(A, B, alpha):
    h, w, _ = A.shape
    cx, cy = w//2, h//2
    max_r = int(alpha * min(h, w)//2)

    out = A.copy()
    for y in range(h):
        for x in range(w):
            r = int(((x-cx)**2 + (y-cy)**2)**0.5)
            if r <= max_r:
                out[y, x] = B[y, x]
    return out

def pixelate_transition(A, B, alpha):
    h, w, _ = A.shape
    block = max(1, int((1-alpha)*40))

    small = cv2.resize(B, (w//block, h//block))
    return cv2.resize(small, (w, h))

def blur_dissolve(A, B, alpha):
    blur = int(alpha*50)
    if blur % 2 == 0: blur += 1
    A_blur = cv2.GaussianBlur(A, (blur, blur), 0)
    return cv2.addWeighted(A_blur, 1-alpha, B, alpha, 0)

def ripple_transition(A, B, alpha):
    h, w, _ = A.shape
    out = A.copy()
    for x in range(w):
        offset = int(10 * np.sin(alpha*10 + x/20))
        out[:, x] = B[:, (x+offset) % w]
    return out

def push_pull(A, B, alpha):
    h, w, _ = A.shape
    shift = int(alpha * w)

    out = np.zeros_like(A)
    out[:, :w-shift] = A[:, shift:]
    out[:, w-shift:] = B[:, :shift]
    return out

def soft_mask(A, B, alpha):
    h, w, _ = A.shape
    gradient = np.linspace(0, 1, w)
    mask = np.tile(gradient, (h,1)) * alpha
    out = (A*(1-mask[...,None]) + B*mask[...,None]).astype(np.uint8)
    return out

def curtain_center(A, B, alpha):
    h, w, _ = A.shape
    x = int(alpha * w // 2)
    out = A.copy()
    out[:, w//2-x:w//2+x] = B[:, w//2-x:w//2+x]
    return out

def venetian_blinds(A, B, alpha):
    h, w, _ = A.shape
    stripe = max(1, int(30*(1-alpha)))
    out = A.copy()
    for x in range(0, w, stripe*2):
        out[:, x:x+stripe] = B[:, x:x+stripe]
    return out

def venetian_horizontal(A, B, alpha):
    h, w, _ = A.shape
    stripe = max(1, int(30*(1-alpha)))
    out = A.copy()
    for y in range(0, h, stripe*2):
        out[y:y+stripe, :] = B[y:y+stripe, :]
    return out

def kaleidoscope(A, B, alpha):
    h, w, _ = A.shape
    out = A.copy()
    k = max(1, int(alpha * 8))
    small = cv2.resize(B, (w//k, h//k))
    tiled = cv2.resize(small, (w, h))
    return cv2.addWeighted(out, 1-alpha, tiled, alpha, 0)

def burn_film(A, B, alpha):
    gray = cv2.cvtColor(A, cv2.COLOR_BGR2GRAY)
    mask = gray / 255.0 < alpha
    out = A.copy()
    out[mask] = B[mask]
    return out

def tv_static(A, B, alpha):
    noise = np.random.randint(0, 256, A.shape, dtype=np.uint8)
    mixed = cv2.addWeighted(A, 1-alpha, noise, alpha, 0)
    return cv2.addWeighted(mixed, 1-alpha, B, alpha, 0)

def spotlight(A, B, alpha):
    h, w, _ = A.shape
    cx, cy = w//2, h//2
    r = int(alpha * min(h,w)//2)
    out = A.copy()
    for y in range(h):
        for x in range(w):
            if (x-cx)**2 + (y-cy)**2 <= r*r:
                out[y,x] = B[y,x]
    return out

def pinwheel(A, B, alpha):
    h, w, _ = A.shape
    cx, cy = w//2, h//2
    angle = alpha * 2*np.pi
    out = A.copy()
    for y in range(h):
        for x in range(w):
            a = np.arctan2(y-cy, x-cx)
            if a < angle:
                out[y,x] = B[y,x]
    return out

def puzzle_blocks(A, B, alpha):
    h, w, _ = A.shape
    block = max(1, int(40*(1-alpha)))
    out = A.copy()
    for y in range(0,h,block):
        for x in range(0,w,block):
            if np.random.rand() < alpha:
                out[y:y+block, x:x+block] = B[y:y+block, x:x+block]
    return out

def strip_tease(A, B, alpha):
    h, w, _ = A.shape
    step = int(alpha * w)
    out = A.copy()
    out[:, step:w-step] = B[:, step:w-step]
    return out

def ghost_fade(A, B, alpha):
    blurred = cv2.GaussianBlur(A, (31,31), 0)
    return cv2.addWeighted(blurred, 1-alpha, B, alpha, 0)

def push_down(A, B, alpha):
    h, w, _ = A.shape
    shift = int(alpha * h)
    out = np.zeros_like(A)
    out[shift:, :] = A[:h-shift, :]
    out[:shift, :] = B[:shift, :]
    return out

def push_up(A, B, alpha):
    h, w, _ = A.shape
    shift = int(alpha * h)
    out = np.zeros_like(A)
    out[:h-shift, :] = A[shift:, :]
    out[h-shift:, :] = B[h-shift:, :]
    return out

def push_left(A, B, alpha):
    h, w, _ = A.shape
    shift = int(alpha * w)
    out = np.zeros_like(A)
    out[:, :w-shift] = A[:, shift:]
    out[:, w-shift:] = B[:, :shift]
    return out

def push_right(A, B, alpha):
    h, w, _ = A.shape
    shift = int(alpha * w)
    out = np.zeros_like(A)
    out[:, shift:] = A[:, :w-shift]
    out[:, :shift] = B[:, w-shift:]
    return out

def checker_fade(A, B, alpha):
    h, w, _ = A.shape
    block = max(1, int(20*(1-alpha)))
    out = A.copy()
    for y in range(0,h,block):
        for x in range(0,w,block):
            if (x//block + y//block) % 2 == 0:
                out[y:y+block, x:x+block] = cv2.addWeighted(
                    A[y:y+block, x:x+block], 1-alpha,
                    B[y:y+block, x:x+block], alpha, 0)
    return out

def radial_push(A, B, alpha):
    h, w, _ = A.shape
    cx, cy = w//2, h//2
    out = A.copy()
    for y in range(h):
        for x in range(w):
            dx, dy = x-cx, y-cy
            r = np.sqrt(dx*dx + dy*dy)
            if r < alpha * min(h,w)/2:
                out[y,x] = B[y,x]
    return out

def split_vertical_mirror(A, B, alpha):
    h, w, _ = A.shape
    mid = w//2
    x = int(alpha * mid)
    out = A.copy()
    out[:, mid-x:mid+x] = B[:, mid-x:mid+x]
    return out

def rolling_shutter(A, B, alpha):
    h, w, _ = A.shape
    out = A.copy()
    for y in range(h):
        if y < int(alpha*h):
            out[y] = B[y]
    return out

def scanline(A, B, alpha):
    h, w, _ = A.shape
    out = A.copy()
    for y in range(h):
        if (y % max(1,int(10*(1-alpha)))) == 0:
            out[y] = B[y]
    return out

def dissolve_vertical(A, B, alpha):
    mask = np.random.rand(*A.shape[:2]) < alpha
    out = A.copy()
    for x in range(A.shape[1]):
        out[:,x][mask[:,x]] = B[:,x][mask[:,x]]
    return out

def dissolve_horizontal(A, B, alpha):
    mask = np.random.rand(*A.shape[:2]) < alpha
    out = A.copy()
    for y in range(A.shape[0]):
        out[y,:][mask[y,:]] = B[y,:][mask[y,:]]
    return out

def tunnel_in(A, B, alpha):
    h, w, _ = A.shape
    scale = max(1, int((1-alpha)*min(h,w)))
    small = cv2.resize(B, (scale, scale))
    out = A.copy()
    y0, x0 = (h-scale)//2, (w-scale)//2
    out[y0:y0+scale, x0:x0+scale] = small
    return out

def tunnel_out(A, B, alpha):
    h, w, _ = A.shape
    scale = max(1, int(alpha*min(h,w)))
    small = cv2.resize(A, (scale, scale))
    out = B.copy()
    y0, x0 = (h-scale)//2, (w-scale)//2
    out[y0:y0+scale, x0:x0+scale] = small
    return out

def tilt_wipe(A, B, alpha):
    h, w, _ = A.shape
    slope = alpha * h / w
    out = A.copy()
    for y in range(h):
        for x in range(w):
            if y < slope * x:
                out[y,x] = B[y,x]
    return out

def melt_diagonal(A, B, alpha):
    h, w, _ = A.shape
    limit = int(alpha*(h+w))
    out = A.copy()
    for y in range(h):
        for x in range(w):
            if x+y < limit:
                out[y,x] = B[y,x]
    return out

def rain_wipe(A, B, alpha):
    h, w, _ = A.shape
    out = A.copy()
    for x in range(w):
        if np.random.rand() < alpha:
            out[:,x] = B[:,x]
    return out

def soft_radial_blur(A, B, alpha):
    blur = int(alpha*30)
    if blur % 2 == 0: blur += 1
    blurred = cv2.GaussianBlur(A, (blur,blur), 0)
    return cv2.addWeighted(blurred, 1-alpha, B, alpha, 0)

def curtain_diagonal(A, B, alpha):
    h, w, _ = A.shape
    limit = int(alpha * min(h,w))
    out = A.copy()
    out[:limit, :limit] = B[:limit, :limit]
    out[h-limit:h, w-limit:w] = B[h-limit:h, w-limit:w]
    return out


TRANSITIONS = {
    "fade": fade_transition,
    "slide": slide_transition,
    "wipe": wipe_transition,
    "slide_right": slide_right,
    "slide_down": slide_down,
    "slide_up": slide_up,
    "circle": circle_wipe,
    "diamond": diamond_wipe,
    "diag": diagonal_wipe,
    "diag_rev": diagonal_wipe_rev,
    "v_split": vertical_split,
    "h_split": horizontal_split,
    "zoom_in": zoom_in,
    "zoom_out": zoom_out,
    "cross": cross_wipe,
    "checker": checker_wipe,
    "random": random_dissolve,
    "spiral": spiral_wipe,
    "pixelate": pixelate_transition,
    "blur": blur_dissolve,
    "ripple": ripple_transition,
    "push_pull": push_pull,
    "soft_mask": soft_mask,
    "curtain_center": curtain_center,
    "venetian_v": venetian_blinds,
    "venetian_h": venetian_horizontal,
    "kaleido": kaleidoscope,
    "burn": burn_film,
    "static": tv_static,
    "spotlight": spotlight,
    "pinwheel": pinwheel,
    "puzzle": puzzle_blocks,
    "strip": strip_tease,
    "ghost": ghost_fade,
    "push_down": push_down,
    "push_up": push_up,
    "push_left": push_left,
    "push_right": push_right,
    "checker_fade": checker_fade,
    "radial_push": radial_push,
    "v_mirror": split_vertical_mirror,
    "rolling": rolling_shutter,
    "scanline": scanline,
    "dissolve_v": dissolve_vertical,
    "dissolve_h": dissolve_horizontal,
    "tunnel_in": tunnel_in,
    "tunnel_out": tunnel_out,
    "tilt": tilt_wipe,
    "melt_diag": melt_diagonal,
    "rain": rain_wipe,
    "soft_radial": soft_radial_blur,
    "curtain_diag": curtain_diagonal
}


# =========================================================
# STEP 4 — READ ALL CLIPS INTO MEMORY
# =========================================================

all_frames = []

print("\n===== READING CLIPS INTO MEMORY =====\n")

for p in clip_paths:
    cap = cv2.VideoCapture(p)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    all_frames.append(frames)

# =========================================================
# STEP 4A — FORCE ALL FRAMES TO SAME SIZE (CRITICAL FIX)
# =========================================================

TARGET_H, TARGET_W = all_frames[0][0].shape[:2]

for i in range(len(all_frames)):
    all_frames[i] = [
        cv2.resize(f, (TARGET_W, TARGET_H))
        for f in all_frames[i]
    ]

print(f"\nAll clips normalized to: {TARGET_W}x{TARGET_H}\n")

# =========================================================
# STEP 5 — BUILD FINAL VIDEO + TRACK DUPLICATION
# =========================================================

FINAL_FRAMES = []
duplication_log = []

print("\n===== APPLYING TRANSITIONS & SMART DUPLICATION =====\n")

for n in range(N):

    Cn = all_frames[n]
    original_len = len(Cn)

    needed = 2*t[n-1] + u[n] + 2*t[n]

    duplicated = False
    dup_factor = 1

    # ---- SMART DUPLICATION: ONLY FOR t_n FRAMES ----
    if len(Cn) < needed:

        duplicated = True
        dup_part = duplicate_pairwise(Cn[u[n]:u[n]+t[n]])
        Cn = Cn[:u[n]] + dup_part + Cn[u[n]+t[n]:]
        dup_factor = 2

        print(f"⚠️  DUPLICATION in Scene {scenes[n]['scene']:03d}: "
              f"duplicated ONLY last t_{n} frames")

    else:
        print(f"Scene {scenes[n]['scene']:03d}: no duplication needed")

    duplication_log.append({
        "scene": scenes[n]["scene"],
        "original_frames": original_len,
        "needed_frames": needed,
        "after_duplication": len(Cn),
        "duplicated": duplicated,
        "duplication_factor": dup_factor
    })

    ptr = 0

    # --- take u_n clean frames ---
    FINAL_FRAMES.extend(Cn[ptr:ptr+u[n]])
    ptr += u[n]

    # --- transition to next clip ---
    if n < N-1:

        Cnext = all_frames[n+1]

        A_part = Cn[ptr:ptr+2*t[n]]
        B_part = Cnext[0:2*t[n]]

        transition_name = random.choice(list(TRANSITIONS.keys()))
        transition_fn = TRANSITIONS[transition_name]

        print(f"➡️ Transition {n+1} → {n+2}: using '{transition_name}'")

        for i in range(2*t[n]):
            alpha = i / (2*t[n])
            FINAL_FRAMES.append(
                transition_fn(A_part[i], B_part[i], alpha)
            )

        ptr += 2*t[n]

print(f"\nFinal frame count = {len(FINAL_FRAMES)}")

# =========================================================
# STEP 6 — WRITE FINAL VIDEO
# =========================================================

FINAL_PATH = os.path.join(OUTPUT_FOLDER, "final_output.mp4")

h, w, _ = FINAL_FRAMES[0].shape
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(FINAL_PATH, fourcc, FPS, (w, h))

for f in FINAL_FRAMES:
    out.write(f)

out.release()

print("\n✅ FINAL VIDEO CREATED:")
print(FINAL_PATH)

# =========================================================
# STEP 7 — WRITE DUPLICATION REPORT CSV
# =========================================================

report_path = os.path.join(OUTPUT_FOLDER, "duplication_report.csv")

with open(report_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "scene",
            "original_frames",
            "needed_frames",
            "after_duplication",
            "duplicated",
            "duplication_factor"
        ]
    )
    writer.writeheader()
    for row in duplication_log:
        writer.writerow(row)

print("\n📄 Duplication report saved to:")
print(report_path)

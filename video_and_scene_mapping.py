import os
import shutil
import cv2
import numpy as np
from tqdm import tqdm
import re

# ============ CONFIG ============

IMAGES_DIR = r"C:\Users\HP\Youtube_Project\Reset_Brain\scenes\scenes_0061_to_0119\images\Whisk Downloads"
VIDEOS_DIR = r"C:\Users\HP\Youtube_Project\Reset_Brain\scenes\scenes_0061_to_0119\videos"

UNMATCHED_DIR = r"C:\Users\HP\Youtube_Project\Reset_Brain\scenes\scenes_0061_to_0119\unmatched videos"
UNMATCHED_IMAGES_DIR = r"C:\Users\HP\Youtube_Project\Reset_Brain\scenes\scenes_0061_to_0119\unmatched images"
FRAME_TIMES = [0.2, 0.5, 0.8, 1.2, 1.5]
RESIZE = (256, 256)
THRESHOLD = 0.90   # 90% similarity

# ===============================


def preprocess(img):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, RESIZE)
    return img


def similarity(img1, img2):
    diff = cv2.absdiff(img1, img2)
    score = 1 - (np.mean(diff) / 255.0)
    return score


def extract_frames(video_path):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)

    frames = []
    if fps == 0:
        return frames

    for t in FRAME_TIMES:
        frame_no = int(fps * t)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
        ret, frame = cap.read()
        if ret:
            frames.append(preprocess(frame))

    cap.release()
    return frames


def extract_scene_number(name):
    match = re.search(r'(\d+)', name)
    if not match:
        return None
    return int(match.group(1))


def format_scene_name(num):
    return f"scene {num:03d}.mp4"


def main():
    os.makedirs(UNMATCHED_DIR, exist_ok=True)
    os.makedirs(UNMATCHED_IMAGES_DIR, exist_ok=True)

    image_files = sorted(os.listdir(IMAGES_DIR))
    video_files = sorted(os.listdir(VIDEOS_DIR))

    print(f"Images: {len(image_files)}")
    print(f"Videos: {len(video_files)}")

    print("\n🔹 Preprocessing images...")
    images = {}
    for img_file in tqdm(image_files):
        img_path = os.path.join(IMAGES_DIR, img_file)
        img = cv2.imread(img_path)
        if img is None:
            continue
        images[img_file] = preprocess(img)

    print("\n🔹 Extracting video frames...")
    video_frames = {}
    for vid_file in tqdm(video_files):
        vid_path = os.path.join(VIDEOS_DIR, vid_file)
        frames = extract_frames(vid_path)
        if frames:
            video_frames[vid_file] = frames

    used_videos = set()
    used_images = set()
    matches = 0
    missing = 0

    print("\n🔹 Matching images → videos...\n")

    for img_file, img in tqdm(images.items()):
        best_video = None
        best_score = 0

        for vid_file, frames in video_frames.items():
            if vid_file in used_videos:
                continue

            for frame in frames:
                score = similarity(img, frame)
                if score > best_score:
                    best_score = score
                    best_video = vid_file

        if best_score >= THRESHOLD:
            scene_num = extract_scene_number(img_file)
            if scene_num is None:
                print(f"⚠️ Could not extract scene number from {img_file}")
                continue

            new_name = format_scene_name(scene_num)

            src_path = os.path.join(VIDEOS_DIR, best_video)
            dst_path = os.path.join(VIDEOS_DIR, new_name)

            if os.path.exists(dst_path):
                print(f"⚠️ Already exists, skipping: {dst_path}")
                continue

            os.rename(src_path, dst_path)

            used_images.add(img_file)
            used_videos.add(best_video)
            matches += 1

        else:
            print(f"⚠️ No strong match for {img_file} → best {best_score:.3f}")
            missing += 1

    print("\n🔹 Moving unmatched videos...")

    for vid_file in video_files:
        if vid_file not in used_videos:
            src = os.path.join(VIDEOS_DIR, vid_file)
            dst = os.path.join(UNMATCHED_DIR, vid_file)
            if os.path.exists(src):
                shutil.move(src, dst)

    print("\n🔹 Copying unmatched images")

    for img_file in image_files:
        if img_file not in used_images:
            src = os.path.join(IMAGES_DIR, img_file)
            dst = os.path.join(UNMATCHED_IMAGES_DIR, img_file)
            if os.path.exists(src):
                shutil.copy2(src, dst)

    print("\n=========== SUMMARY ===========")
    print(f"Images matched  : {matches}/{len(images)}")
    print(f"Missing images : {missing}")
    print(f"Renamed videos : {VIDEOS_DIR}")
    print(f"Unmatched vids : {UNMATCHED_DIR}")
    print(f"Unmatched imgs : {UNMATCHED_IMAGES_DIR}")
    print("==============================\n")


if __name__ == "__main__":
    main()
import os
import random
import math
from moviepy import ImageClip

# ------------------------
# SETTINGS
# ------------------------
IMAGE_FOLDER = r"C:\Users\HP\Youtube_Project\No_Try_At_Work\all images"
OUTPUT_FOLDER = r"C:\Users\HP\Youtube_Project\No_Try_At_Work\all videos"

DURATION = 5.2
FPS = 24

STYLES = [
    "push_in",
    "push_out",
    "pan_left",
    "pan_right",
    "diagonal",
    "vertical",
    "float",
    "arc"
]

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ------------------------
# ANIMATION FUNCTION
# ------------------------
def animate_image(image_path, style):
    base_clip = ImageClip(image_path)
    ORIG_W, ORIG_H = base_clip.size

    internal_scale = 2.0
    clip = base_clip.resized(internal_scale)

    zoom_buffer = 1.15
    clip = clip.resized(zoom_buffer).with_duration(DURATION)

    BUF_W, BUF_H = clip.size
    target_w = int(ORIG_W * internal_scale)
    target_h = int(ORIG_H * internal_scale)

    max_shift_x = BUF_W - target_w
    max_shift_y = BUF_H - target_h

    def camera_motion(get_frame, t):
        progress = t / DURATION
        ease = 0.5 - 0.5 * math.cos(math.pi * progress)

        if style == "push_in":
            x = int(max_shift_x * ease / 2)
            y = int(max_shift_y * ease / 2)

        elif style == "push_out":
            x = int(max_shift_x * (1 - ease) / 2)
            y = int(max_shift_y * (1 - ease) / 2)

        elif style == "pan_left":
            x = int(max_shift_x * ease)
            y = int(max_shift_y / 2)

        elif style == "pan_right":
            x = int(max_shift_x * (1 - ease))
            y = int(max_shift_y / 2)

        elif style == "diagonal":
            x = int(max_shift_x * ease)
            y = int(max_shift_y * ease)

        elif style == "vertical":
            x = int(max_shift_x / 2)
            y = int(max_shift_y * ease)

        elif style == "float":
            x = int(max_shift_x / 2 + 20 * math.sin(t * 1.5))
            y = int(max_shift_y / 2 + 20 * math.cos(t * 1.2))

        elif style == "arc":
            x = int(max_shift_x / 2 + 30 * math.sin(t * 1.2))
            y = int(max_shift_y * ease)

        else:
            x = int(max_shift_x / 2)
            y = int(max_shift_y / 2)

        frame = get_frame(t)
        return frame[y:y+target_h, x:x+target_w]

    animated = clip.transform(camera_motion)

    final = animated.resized((ORIG_W, ORIG_H))

    return final


# ------------------------
# PROCESS IMAGES
# ------------------------
images = sorted([
    f for f in os.listdir(IMAGE_FOLDER)
    if f.lower().endswith((".png", ".jpg", ".jpeg"))
])

previous_style = None

for idx, img in enumerate(images):
    image_path = os.path.join(IMAGE_FOLDER, img)

    available_styles = [s for s in STYLES if s != previous_style]
    style = random.choice(available_styles)
    previous_style = style

    print(f"Creating video for {img} with style: {style}")

    clip = animate_image(image_path, style)

    output_path = os.path.join(
        OUTPUT_FOLDER,
        f"{os.path.splitext(img)[0]}.mp4"
    )

    clip.write_videofile(
        output_path,
        fps=FPS,
        codec="libx264",
        bitrate="8000k",
        audio=False,
        preset="slow"
    )

print("✅ All videos created successfully.")

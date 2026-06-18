
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import os

# Manual connections for drawing if drawing_utils is missing
POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), 
    (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28)
]

def draw_skeleton(frame, landmarks, width, height):
    # Uniform visual style for all landmarks and connections
    radius = 3
    thickness = 3
    
    # landmarks is a list of NormalizedLandmark objects
    points = {}
    for i, lm in enumerate(landmarks):
        cx, cy = int(lm.x * width), int(lm.y * height)
        points[i] = (cx, cy)
    
    # 1. Draw connections FIRST so they are behind the landmarks
    for start, end in POSE_CONNECTIONS:
        if start in points and end in points:
            cv2.line(frame, points[start], points[end], (255, 0, 0), thickness)

    # 2. Draw landmarks ON TOP of the connections
    for cx, cy in points.values():
        cv2.circle(frame, (cx, cy), radius, (0, 255, 0), -1)

def process_video_with_tasks(input_path, output_filename, model_path):
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO
    )
    landmarker = vision.PoseLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(input_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Force uniform resolution (HD 720p)
    TARGET_W, TARGET_H = 1280, 720
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_filename, fourcc, fps, (TARGET_W, TARGET_H))

    frame_count = 0
    preview_frames = [0, total_frames // 2, total_frames - 1]
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Resize BEFORE everything else
        frame = cv2.resize(frame, (TARGET_W, TARGET_H))
        
        timestamp_ms = int(frame_count * 1000 / fps)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        results = landmarker.detect_for_video(mp_image, timestamp_ms)

        if results.pose_landmarks:
            for landmarks in results.pose_landmarks:
                draw_skeleton(frame, landmarks, TARGET_W, TARGET_H)

        out.write(frame)
        
        if frame_count in preview_frames:
            preview_name = output_filename.replace('.mp4', f'_f{frame_count}.jpg')
            cv2.imwrite(preview_name, frame)
            print(f"Saved preview: {preview_name}")

        frame_count += 1

    cap.release()
    out.release()
    landmarker.close()
    print(f"Finished: {output_filename}")

# Configuration
model_path = "/home/lee/bcnn/utils/pose_landmarker_heavy.task"
targets = {
    "good": "/home/lee/bcnn/extracted_good/summaries/urOSaROmTIk_end/urOSaROmTIk_rep21.mp4",
    "bad": "/home/lee/bcnn/extracted_bad/summaries/JDNMjvidw7g_end_false/JDNMjvidw7g_rep48.mp4",
    "unknown": "/home/lee/bcnn/extracted_unknown/videos/unknown_v2_seg_295.mp4"
}

output_dir = "/home/lee/bcnn/visuals"
os.makedirs(output_dir, exist_ok=True)

for key, path in targets.items():
    output_path = os.path.join(output_dir, f"{key}_skeleton.mp4")
    process_video_with_tasks(path, output_path, model_path)

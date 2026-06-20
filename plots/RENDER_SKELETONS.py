
import cv2
import mediapipe as mp
import numpy as np
import os

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)

def process_video(input_path, output_filename):
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"Error opening video {input_path}")
        return

    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Output writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_filename, fourcc, fps, (width, height))

    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Convert to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb_frame)

        # Draw skeleton
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=2)
            )

        out.write(frame)
        frame_count += 1
        
        # Save a mid-frame as an image for quick preview
        if frame_count == total_frames // 2:
            preview_filename = output_filename.replace('.mp4', '_preview.jpg')
            cv2.imwrite(preview_filename, frame)
            print(f"Saved preview to {preview_filename}")

    cap.release()
    out.release()
    print(f"Finished processing {output_filename}")

# Paths
targets = {
    "good": "/home/lee/bcnn/extracted_good/summaries/urOSaROmTIk_end/urOSaROmTIk_rep45.mp4",
    "bad": "/home/lee/bcnn/extracted_bad/summaries/JDNMjvidw7g_end_false/JDNMjvidw7g_rep48.mp4",
    "unknown": "/home/lee/bcnn/extracted_unknown/videos/unknown_seg_088.mp4"
}

output_dir = "/home/lee/bcnn/visuals"
os.makedirs(output_dir, exist_ok=True)

for key, path in targets.items():
    output_path = os.path.join(output_dir, f"{key}_skeleton.mp4")
    process_video(path, output_path)

pose.close()

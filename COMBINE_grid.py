
import cv2
import numpy as np
import os

def combine_videos():
    paths = {
        "Good": "/home/lee/bcnn/visuals/good_skeleton.mp4",
        "Bad": "/home/lee/bcnn/visuals/bad_skeleton.mp4",
        "Unknown": "/home/lee/bcnn/visuals/unknown_skeleton.mp4"
    }
    
    caps = {k: cv2.VideoCapture(v) for k, v in paths.items()}
    
    # Target size for each panel
    panel_w, panel_h = 1280, 720
    
    output_path = "/home/lee/bcnn/visuals/comparison_grid.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, 15.0, (panel_w * 3, panel_h))
    
    # Text settings
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.5
    font_thickness = 3
    
    while True:
        frames = []
        for label, cap in caps.items():
            ret, frame = cap.read()
            if not ret:
                # If one video ends, we can either loop or just put a black frame
                # Let's loop for the comparison
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = cap.read()
            
            # Resize
            frame = cv2.resize(frame, (panel_w, panel_h))
            
            # Add label
            cv2.putText(frame, label, (50, 80), font, font_scale, (255, 255, 255), font_thickness + 2)
            cv2.putText(frame, label, (50, 80), font, font_scale, (0, 0, 0), font_thickness)
            
            frames.append(frame)
        
        # Combine horizontally
        grid = np.hstack(frames)
        out.write(grid)
        
        # Limit to reasonable length (e.g., 200 frames / 15 fps ~ 13 sec)
        if caps["Good"].get(cv2.CAP_PROP_POS_FRAMES) >= 200:
            break
            
        # Also break if we've processed a fair amount
        if grid is None: break

    for cap in caps.values(): cap.release()
    out.release()
    print(f"Combined video saved to {output_path}")

if __name__ == "__main__":
    combine_videos()

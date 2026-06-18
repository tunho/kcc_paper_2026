import cv2
import mediapipe as mp
import numpy as np
import os
from tqdm import tqdm
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from collections import deque

class BadSquatProcessor:
    def __init__(self, model_path=None):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        default_path = os.path.join(script_dir, "pose_landmarker_heavy.task")
        final_path = model_path if model_path else default_path
        
        base_options = python.BaseOptions(
            model_asset_path=final_path,
            delegate=python.BaseOptions.Delegate.GPU
        )
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            output_segmentation_masks=True
        )
        self.landmarker = vision.PoseLandmarker.create_from_options(options)

    def calculate_angle(self, a, b, c):
        ba = np.array(a) - np.array(b)
        bc = np.array(c) - np.array(b)
        cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
        return np.degrees(np.arccos(np.clip(cosine_angle, -1.0, 1.0)))

    def extract_bad_squats(self, video_path, output_dir="extracted_bad_squats", max_squats=1000):
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        video_frame_dir, video_pose_dir, video_summary_dir = [os.path.join(output_dir, d, video_name) if d != "summaries" else os.path.join(output_dir, "summaries") for d in ["frames", "pose_data", "summaries"]]
        for d in [video_frame_dir, video_pose_dir, video_summary_dir]:
            if not os.path.exists(d): os.makedirs(d)
                
        cap = cv2.VideoCapture(video_path)
        fps, width, height, total_frames = [int(cap.get(prop)) for prop in [cv2.CAP_PROP_FPS, cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FRAME_COUNT]]
        
        LIMIT_Torso = 0.30 
        
        print(f"\n--- FAST PASS 1: Analyzing complete motion sequence ---")
        raw_angles = []
        pose_data_list = []
        last_valid_angle = 180.0
        
        with tqdm(total=total_frames, desc="Extracting Poses") as pbar:
            for frame_idx in range(total_frames):
                ret, frame = cap.read()
                if not ret: break
                
                timestamp_ms = int(frame_idx * 1000 / fps)
                results = self.landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), timestamp_ms)
                
                angle = last_valid_angle
                pose_data = np.zeros((33, 4))
                
                if results.pose_landmarks:
                    landmarks = results.pose_landmarks[0]
                    key_v = [landmarks[i].visibility for i in range(23, 29)]
                    if any(v >= LIMIT_Torso for v in key_v): 
                        l_coords = [[landmarks[i].x, landmarks[i].y] for i in [23, 25, 27]]
                        r_coords = [[landmarks[i].x, landmarks[i].y] for i in [24, 26, 28]]
                        angle = min(self.calculate_angle(*l_coords), self.calculate_angle(*r_coords))
                        pose_data = np.array([[lm.x, lm.y, lm.z, lm.visibility] for lm in landmarks])
                        last_valid_angle = angle
                        
                raw_angles.append(angle)
                pose_data_list.append(pose_data)
                pbar.update(1)
        cap.release()
        
        if not raw_angles:
            return
            
        print(f"\n--- PASS 2: Mathematically splitting perfectly isolated sequences ---")
        raw_angles = np.array(raw_angles)
        
        from scipy.signal import savgol_filter, find_peaks
        window_size = int(fps * 0.5)
        if window_size % 2 == 0: window_size += 1
        window_size = max(5, window_size) # ensure it's at least 5
        smoothed_angles = savgol_filter(raw_angles, window_length=window_size, polyorder=2)
        
        # Find Valleys (Squats) - Even a tiny 5-degree dip is separated!
        valleys, _ = find_peaks(-smoothed_angles, prominence=5.0, distance=int(fps*1.0)) 
        
        sequences = []
        for i, v in enumerate(valleys):
            # Strict boundaries to ensure we NEVER cross into another squat
            bound_L = valleys[i-1] if i > 0 else 0
            bound_R = valleys[i+1] if i < len(valleys)-1 else len(smoothed_angles)
            
            # Find the absolute tallest standing height before and after THIS specific valley
            MAX_L = np.max(smoothed_angles[bound_L:v])
            MAX_R = np.max(smoothed_angles[v:bound_R])
            
            # 1. Start exactly at the LAST frame they were standing tall (cuts out long resting)
            start_rel_indices = np.where(smoothed_angles[bound_L:v] >= MAX_L - 1.0)[0]
            start_idx = bound_L + start_rel_indices[-1] if len(start_rel_indices) > 0 else bound_L
            
            # 2. End exactly at the FIRST frame they finish standing up (no excess tail movements)
            end_rel_indices = np.where(smoothed_angles[v:bound_R] >= MAX_R - 1.0)[0]
            end_idx = v + end_rel_indices[0] if len(end_rel_indices) > 0 else bound_R - 1
            
            # Ensure it's a real motion (at least 0.5 seconds long)
            if end_idx > start_idx + fps * 0.5:
                sequences.append((int(start_idx), int(v), int(end_idx)))
                
        if not sequences:
            print("No valid bad squats found.")
            return

        cap = cv2.VideoCapture(video_path)
        completed_squats = 0
        
        for seq_i, (start_idx, nadir_idx, end_idx) in enumerate(sequences):
            if completed_squats >= max_squats: break
            
            min_a = smoothed_angles[nadir_idx]
            if min_a > 172.0: continue # Was just shaking a leg, not a squat
            
            completed_squats += 1
            rep_name = f"{video_name}_bad_rep{completed_squats}"
            rep_video_dir = os.path.join(video_summary_dir, video_name)
            os.makedirs(rep_video_dir, exist_ok=True)
            
            rep_frame_dir = os.path.join(video_frame_dir, video_name, f"rep{completed_squats}")
            rep_pose_dir = os.path.join(video_pose_dir, video_name, f"rep{completed_squats}")
            os.makedirs(rep_frame_dir, exist_ok=True)
            os.makedirs(rep_pose_dir, exist_ok=True)
            
            rep_video_path = os.path.join(rep_video_dir, f"{rep_name}.mp4")
            rep_out = cv2.VideoWriter(rep_video_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
            
            # ZERO artificial padding. We cut perfectly from Peak to Peak.
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)
            for i in range(start_idx, end_idx + 1):
                ret, frame = cap.read()
                if not ret: break
                rep_out.write(frame)
                cv2.imwrite(os.path.join(rep_frame_dir, f"frame_{(i - start_idx):04d}.jpg"), frame)
                np.save(os.path.join(rep_pose_dir, f"pose_{(i - start_idx):04d}.npy"), pose_data_list[i])
                
            rep_out.release()
            tqdm.write(f" [⚠️] BAD SQUAT {completed_squats} (Frames: {start_idx}->{end_idx}, Depth: {min_a:.1f})")
            
        cap.release()
        print(f"\nFinal bad squat video saved.")

if __name__ == "__main__":
    import argparse
    import re
    parser = argparse.ArgumentParser()
    parser.add_argument("video_paths", nargs="+", help="One or more video paths or YouTube URLs")
    parser.add_argument("--max_squats", type=int, default=100)
    args = parser.parse_args()
    
    for path in args.video_paths:
        v_id = os.path.splitext(os.path.basename(path))[0]
        v_path = path

        if os.path.exists(path):
            v_id = os.path.splitext(os.path.basename(path))[0]
            v_path = path
        elif path.startswith("http"):
            match = re.search(r"(?:v=|\/)([0-9A-Za-z_-]{11})", path)
            v_id = match.group(1) if match else "yt_video"
            
            import yt_dlp
            temp_dir = "temp_video"
            os.makedirs(temp_dir, exist_ok=True)
            temp_name = os.path.join(temp_dir, f"{v_id}.mp4")
            
            if os.path.exists(temp_name):
                print(f"\n[+] Found cached video: {temp_name}. Skipping download.")
                v_path = temp_name
            else:
                ydl_opts = {
                    'format': 'bestvideo[vcodec^=avc1]+bestaudio[ext=m4a]/best[vcodec^=avc1]/best',
                    'outtmpl': temp_name,
                    'extractor_args': {'youtube': {'player_client': ['android', 'ios']}},
                    'quiet': True,
                    'no_warnings': True
                }
                try:
                    print(f"\n[+] Downloading YouTube ID: {v_id}...")
                    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                        ydl.download([path])
                    v_path = temp_name
                except Exception as e:
                    print(f" [!] Error downloading {path}: {e}")
                    continue
        
        print(f"\n[⚠️] Processing Bad Squats: {v_id}")
        # RE-INITIALIZE Processor to reset MediaPipe's internal timestamp for each NEW video
        processor = BadSquatProcessor()
        try:
            processor.extract_bad_squats(v_path, max_squats=args.max_squats)
        except Exception as e:
            print(f" [!] Error processing {v_id}: {e}")
        finally:
            # Clean up the landmarker properly
            processor.landmarker.close()

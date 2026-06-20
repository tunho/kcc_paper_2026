import cv2
import mediapipe as mp
import numpy as np
import os
from tqdm import tqdm
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import re
import yt_dlp

class UnknownProcessor:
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

    def extract_unknown_chunks(self, video_path, output_dir="extracted_unknown", duration_sec=2.5, max_chunks=1000):
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        # Match user's directory structure: extracted_unknown/pose_data and extracted_unknown/videos or frames
        pose_output_dir = os.path.join(output_dir, "pose_data", video_name)
        video_output_dir = os.path.join(output_dir, "videos", video_name)
        
        for d in [pose_output_dir, video_output_dir]:
            if not os.path.exists(d): os.makedirs(d)
                
        cap = cv2.VideoCapture(video_path)
        fps, width, height, total_frames = [int(cap.get(prop)) for prop in [cv2.CAP_PROP_FPS, cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FRAME_COUNT]]
        
        frames_per_chunk = int(fps * duration_sec)
        num_chunks = total_frames // frames_per_chunk
        
        print(f"\n--- EXTRACTING UNKNOWN DATA (Fixed {duration_sec}s chunks) ---")
        print(f"Total Frames: {total_frames}, FPS: {fps}, Chunks: {num_chunks}")
        
        chunk_idx = 0
        with tqdm(total=num_chunks * frames_per_chunk, desc="Processing Frames") as pbar:
            for c_idx in range(num_chunks):
                if chunk_idx >= max_chunks: break
                
                chunk_name = f"{video_name}_chunk{c_idx+1}"
                chunk_pose_dir = os.path.join(pose_output_dir, f"chunk{c_idx+1}")
                os.makedirs(chunk_pose_dir, exist_ok=True)
                
                chunk_video_path = os.path.join(video_output_dir, f"{chunk_name}.mp4")
                out = cv2.VideoWriter(chunk_video_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
                
                for f_in_chunk in range(frames_per_chunk):
                    ret, frame = cap.read()
                    if not ret: break
                    
                    frame_global_idx = c_idx * frames_per_chunk + f_in_chunk
                    timestamp_ms = int(frame_global_idx * 1000 / fps)
                    results = self.landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), timestamp_ms)
                    
                    pose_data = np.zeros((33, 4))
                    if results.pose_landmarks:
                        landmarks = results.pose_landmarks[0]
                        pose_data = np.array([[lm.x, lm.y, lm.z, lm.visibility] for lm in landmarks])
                    
                    # Save pose data and frame video
                    out.write(frame)
                    np.save(os.path.join(chunk_pose_dir, f"pose_{f_in_chunk:04d}.npy"), pose_data)
                    pbar.update(1)
                
                out.release()
                chunk_idx += 1
                tqdm.write(f" [✅] UNKNOWN CHUNK {chunk_idx} SAVED")
                
        cap.release()
        print(f"\nFinished extracting {chunk_idx} unknown chunks.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("video_paths", nargs="+", help="One or more video paths or YouTube URLs")
    parser.add_argument("--duration", type=float, default=2.5)
    parser.add_argument("--max_chunks", type=int, default=1000)
    args = parser.parse_args()
    
    temp_dir = "temp_video"
    os.makedirs(temp_dir, exist_ok=True)

    for path in args.video_paths:
        v_id = os.path.splitext(os.path.basename(path))[0]
        v_path = path

        if path.startswith("http"):
            match = re.search(r"(?:v=|\/|shorts\/)([0-9A-Za-z_-]{11})", path)
            v_id = match.group(1) if match else "yt_video"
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
                    print(f"\n[+] Downloading YouTube: {path}...")
                    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                        ydl.download([path])
                    v_path = temp_name
                except Exception as e:
                    print(f" [!] Error downloading {path}: {e}")
                    continue
        
        print(f"\n[🚀] Processing UNKNOWN: {v_id}")
        processor = UnknownProcessor()
        try:
            processor.extract_unknown_chunks(v_path, duration_sec=args.duration, max_chunks=args.max_chunks)
        except Exception as e:
            print(f" [!] Error processing {v_id}: {e}")
        finally:
            processor.landmarker.close()

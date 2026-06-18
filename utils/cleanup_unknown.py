import os
import shutil
import glob

def cleanup_unknown_data(root_dir="extracted_unknown"):
    videos_dir = os.path.join(root_dir, "videos")
    pose_dir = os.path.join(root_dir, "pose_data")
    
    valid_pose_dirs = set()
    
    # 1. Collect all valid pose paths from existing video files
    video_files = glob.glob(os.path.join(videos_dir, "**/*.mp4"), recursive=True)
    
    for v_path in video_files:
        rel_v_path = os.path.relpath(v_path, videos_dir)
        v_parts = rel_v_path.split(os.sep)
        
        if len(v_parts) == 1:
            # Standalone: unknown_seg_010.mp4 -> pose_data/unknown_seg_010/
            v_name = os.path.splitext(v_parts[0])[0]
            valid_pose_dirs.add(os.path.join(pose_dir, v_name))
        elif len(v_parts) == 2:
            # Nested: VdpSfZ4d7Q0/VdpSfZ4d7Q0_chunk13.mp4 -> pose_data/VdpSfZ4d7Q0/chunk13/
            folder_name = v_parts[0]
            file_name = os.path.splitext(v_parts[1])[0]
            # Match "VdpSfZ4d7Q0_chunk13" -> "chunk13"
            if file_name.startswith(folder_name + "_"):
                chunk_id = file_name[len(folder_name)+1:]
                valid_pose_dirs.add(os.path.join(pose_dir, folder_name, chunk_id))
            else:
                # Fallback just in case
                valid_pose_dirs.add(os.path.join(pose_dir, folder_name, file_name))
    
    print(f"Total Valid Video Chunks: {len(valid_pose_dirs)}")
    
    # 2. Identify and remove invalid pose directories
    # We walk pose_data and find leaf directories (those with .npy files)
    all_pose_dirs = []
    for root, dirs, files in os.walk(pose_dir):
        if any(f.endswith(".npy") for f in files):
            all_pose_dirs.append(root)
            
    removed_count = 0
    for p_dir in all_pose_dirs:
        if p_dir not in valid_pose_dirs:
            # Check if it's a parent or child? No, the leaf should match exactly.
            # print(f"Removing invalid pose dir: {p_dir}")
            shutil.rmtree(p_dir)
            removed_count += 1
            
    # Clean up empty parent directories in pose_data
    for folder in os.listdir(pose_dir):
        f_path = os.path.join(pose_dir, folder)
        if os.path.isdir(f_path):
            if not os.listdir(f_path):
                os.rmdir(f_path)
                
    print(f"Removed {removed_count} pose directories without matching videos.")
    print(f"Final Count of Synchronized Unknown Data: {len(valid_pose_dirs) - removed_count if removed_count < 0 else len(valid_pose_dirs)}") # Wait, logic
    
    # Recalculate final count
    final_count = 0
    for root, dirs, files in os.walk(pose_dir):
        if any(f.endswith(".npy") for f in files):
            final_count += 1
    return final_count

if __name__ == "__main__":
    count = cleanup_unknown_data()
    print(f"\n[SUCCESS] Final count of synchronized unknown videos: {count}")

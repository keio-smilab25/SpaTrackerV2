import argparse
import os
import sys
import glob
import requests
import time
from pathlib import Path
from tqdm import tqdm
from typing import Optional, List, Set

# --- Configuration ---
CHUNK_SIZE = 500  # 1回にサーバーに投げる動画数 (87000件なら174回に分割)

def get_mp4_files(input_dir: str) -> list[str]:
    """Get all mp4 files."""
    # globは大量ファイルだと遅いのでscandirを使う手もありますが、
    # 87kならglobでも数秒です。
    pattern = os.path.join(input_dir, "*.mp4")
    files = sorted(glob.glob(pattern))
    return files

def check_server_health(server_url: str) -> bool:
    try:
        response = requests.get(f"{server_url}/health", timeout=5)
        return response.status_code == 200
    except:
        return False

def submit_chunk(
    videos: List[dict],
    output_dir: str,
    server_url: str,
    args
) -> str:
    """Submit a small chunk of videos."""
    endpoint = f"{server_url}/batch_inference_async"
    
    payload = {
        "videos": videos,
        "output_dir": output_dir,
        "data_type": args.data_type,
        "track_mode": args.track_mode,
        "grid_size": args.grid_size,
        "vo_points": args.vo_points,
        "fps": args.fps,
        "visualize_every": args.viz_every,
        "mask_path": args.mask,
        "max_frames": args.max_frames
    }
    
    try:
        response = requests.post(endpoint, json=payload, timeout=60) # Timeout少し長めに
        response.raise_for_status()
        return response.json().get("batch_id")
    except Exception as e:
        print(f"\n❌ Submission failed: {e}")
        if hasattr(e, 'response') and e.response is not None:
            print(f"Server response: {e.response.text}")
        sys.exit(1)

def monitor_chunk_progress(target_files: Set[str], output_dir: str, pbar: tqdm):
    """
    Monitor specific files for the current chunk.
    Updates the global progress bar.
    Checks for both .npz (completed) and .skipped (skipped due to too few frames) files.
    """
    completed_in_chunk = set()
    target_count = len(target_files)
    
    stale_counter = 0
    
    while len(completed_in_chunk) < target_count:
        # Check output dir for both .npz and .skipped files
        # 87000件あるフォルダのglobは重くなるので、
        # 未完了のファイルだけをピンポイントで存在確認する方が高速です
        
        just_finished = set()
        for fname in target_files:
            if fname in completed_in_chunk:
                continue
            
            # Check for .npz (normal completion)
            if os.path.exists(os.path.join(output_dir, fname)):
                just_finished.add(fname)
            # Check for .skipped (video was skipped due to too few frames)
            elif os.path.exists(os.path.join(output_dir, fname.replace(".npz", ".skipped"))):
                just_finished.add(fname)
        
        if just_finished:
            count = len(just_finished)
            pbar.update(count)
            completed_in_chunk.update(just_finished)
            stale_counter = 0
        else:
            stale_counter += 1
            if stale_counter >= 150: # 5 mins no movement
                 pbar.set_postfix_str("⚠️ Server Stalled?")
        
        if len(completed_in_chunk) < target_count:
            time.sleep(2)

def main():
    parser = argparse.ArgumentParser(description="Massive Batch Client for SpaTrackerV2")
    parser.add_argument("input_dir", type=str)
    parser.add_argument("--output-suffix", type=str, default="_3dflow")
    parser.add_argument("--server", "-s", type=str, default="http://localhost:8003")
    
    # Model Params
    parser.add_argument("--track-mode", type=str, default="offline")
    parser.add_argument("--fps", type=int, default=0)
    parser.add_argument("--viz-every", type=int, default=1000)
    parser.add_argument("--mask", type=str, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--grid-size", type=int, default=10)
    parser.add_argument("--vo-points", type=int, default=756)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--data-type", type=str, default="RGB")
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE, help="Videos per request")

    args = parser.parse_args()
    
    # 1. Setup
    input_dir = os.path.abspath(args.input_dir)
    output_dir = input_dir.rstrip("/") + args.output_suffix
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"📂 Scanning files in {input_dir}...")
    all_mp4_files = get_mp4_files(input_dir)
    total_files = len(all_mp4_files)
    print(f"found {total_files} videos.")

    # 2. Filter Existing
    queue_items = []
    skipped_count = 0
    
    print("🔎 Checking existing outputs...")
    for mp4_path in all_mp4_files:
        video_name = Path(mp4_path).stem
        output_name = f"{video_name}.npz"
        skipped_name = f"{video_name}.skipped"
        
        if args.skip_existing:
            # Skip if .npz exists (completed) or .skipped exists (skipped due to too few frames)
            if os.path.exists(os.path.join(output_dir, output_name)) or \
               os.path.exists(os.path.join(output_dir, skipped_name)):
                skipped_count += 1
                continue
            
        queue_items.append({
            "video_path": mp4_path,
            "output_name": video_name,
            "filename": output_name # Used for monitoring
        })
    
    print(f"⏭️ Skipped {skipped_count} existing files.")
    print(f"🚀 Processing {len(queue_items)} videos in chunks of {args.chunk_size}.")
    
    if not queue_items:
        print("Done.")
        sys.exit(0)

    if not check_server_health(args.server):
        print("❌ Server unreachable.")
        sys.exit(1)

    # 3. Process in Chunks
    total_to_process = len(queue_items)
    global_pbar = tqdm(total=total_to_process, unit="vid", desc="Total Progress")
    
    # Split list into chunks
    chunks = [queue_items[i:i + args.chunk_size] for i in range(0, total_to_process, args.chunk_size)]
    
    for i, chunk in enumerate(chunks):
        chunk_targets = {item["filename"] for item in chunk}
        
        # Prepare payload (remove extra keys needed for local logic)
        payload_videos = [
            {"video_path": item["video_path"], "output_name": item["output_name"]} 
            for item in chunk
        ]
        
        global_pbar.set_postfix_str(f"Submitting Batch {i+1}/{len(chunks)}")
        
        # Submit
        batch_id = submit_chunk(payload_videos, output_dir, args.server, args)
        
        # Monitor until this chunk is done
        monitor_chunk_progress(chunk_targets, output_dir, global_pbar)
        
        # Optional: Force garbage collection on server via separate endpoint if implemented,
        # but the server restarts workers per request so it should be fine.
    
    global_pbar.close()
    print("\n✅ All chunks completed!")

if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
SpaTrackerV2 Multi-Server Batch Processing Pipeline

Process multiple datasets in parallel using multiple servers.
Each dataset is assigned to a different server.
"""

import argparse
import os
import sys
import glob
import requests
import time
import threading
from pathlib import Path
from tqdm import tqdm
from typing import Optional, List
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass


@dataclass
class DatasetTask:
    """Represents a dataset to process."""
    input_dir: str
    output_dir: str
    server_url: str
    name: str


def get_mp4_files(input_dir: str) -> list[str]:
    """Get all mp4 files in the directory."""
    pattern = os.path.join(input_dir, "*.mp4")
    files = sorted(glob.glob(pattern))
    return files


def check_server_health(server_url: str) -> bool:
    """Check if server is healthy."""
    try:
        response = requests.get(f"{server_url}/health", timeout=10)
        if response.status_code == 200:
            data = response.json()
            return data.get("status") == "healthy"
        return False
    except:
        return False


def get_server_info(server_url: str) -> dict:
    """Get server health info."""
    try:
        response = requests.get(f"{server_url}/health", timeout=10)
        if response.status_code == 200:
            return response.json()
        return {}
    except:
        return {}


def send_batch_request(
    videos: List[dict],
    output_dir: str,
    server_url: str,
    data_type: str = "RGB",
    track_mode: str = "offline",
    grid_size: int = 10,
    vo_points: int = 756,
    fps: int = 0,
    max_frames: Optional[int] = None,
    visualize_every: int = 1000,
    timeout: int = 72000  # 20 hours
) -> dict:
    """Send a batch inference request to the server."""
    endpoint = f"{server_url}/batch_inference"
    
    payload = {
        "videos": videos,
        "output_dir": output_dir,
        "data_type": data_type,
        "track_mode": track_mode,
        "grid_size": grid_size,
        "vo_points": vo_points,
        "fps": fps,
        "visualize_every": visualize_every,
    }
    
    if max_frames is not None:
        payload["max_frames"] = max_frames
    
    response = requests.post(endpoint, json=payload, timeout=timeout)
    
    if response.status_code == 200:
        return response.json()
    else:
        raise Exception(f"Server error ({response.status_code}): {response.text}")


def process_dataset(
    task: DatasetTask,
    data_type: str,
    track_mode: str,
    grid_size: int,
    vo_points: int,
    fps: int,
    max_frames: Optional[int],
    visualize_every: int,
    skip_existing: bool,
    progress_callback=None
) -> dict:
    """Process a single dataset on a server."""
    
    start_time = time.time()
    
    # Get mp4 files
    mp4_files = get_mp4_files(task.input_dir)
    
    if not mp4_files:
        return {
            "dataset": task.name,
            "server": task.server_url,
            "success": True,
            "message": "No mp4 files found",
            "total": 0,
            "successful": 0,
            "failed": 0,
            "elapsed_time": 0
        }
    
    # Filter existing
    files_to_process = []
    for mp4_path in mp4_files:
        video_name = Path(mp4_path).stem
        output_npz = os.path.join(task.output_dir, f"{video_name}.npz")
        
        if skip_existing and os.path.exists(output_npz):
            continue
        else:
            files_to_process.append((mp4_path, video_name))
    
    if not files_to_process:
        return {
            "dataset": task.name,
            "server": task.server_url,
            "success": True,
            "message": "All files already processed",
            "total": len(mp4_files),
            "successful": len(mp4_files),
            "failed": 0,
            "elapsed_time": 0
        }
    
    # Create output directory
    os.makedirs(task.output_dir, exist_ok=True)
    
    # Prepare batch request
    videos = [
        {"video_path": mp4_path, "output_name": video_name}
        for mp4_path, video_name in files_to_process
    ]
    
    if progress_callback:
        progress_callback(task.name, f"Starting {len(videos)} videos on {task.server_url}")
    
    try:
        result = send_batch_request(
            videos=videos,
            output_dir=task.output_dir,
            server_url=task.server_url,
            data_type=data_type,
            track_mode=track_mode,
            grid_size=grid_size,
            vo_points=vo_points,
            fps=fps,
            max_frames=max_frames,
            visualize_every=visualize_every,
        )
        
        elapsed_time = time.time() - start_time
        
        return {
            "dataset": task.name,
            "server": task.server_url,
            "success": result.get("failed", 0) == 0,
            "message": "Completed",
            "total": result.get("total", len(files_to_process)),
            "successful": result.get("successful", 0),
            "failed": result.get("failed", 0),
            "elapsed_time": elapsed_time,
            "results": result.get("results", [])
        }
        
    except Exception as e:
        elapsed_time = time.time() - start_time
        return {
            "dataset": task.name,
            "server": task.server_url,
            "success": False,
            "message": str(e),
            "total": len(files_to_process),
            "successful": 0,
            "failed": len(files_to_process),
            "elapsed_time": elapsed_time
        }


def main():
    parser = argparse.ArgumentParser(
        description="Process multiple datasets in parallel using multiple servers",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process 2 datasets on 2 servers
  python batch_process_multi.py /data/dataset1 /data/dataset2 \\
      --servers http://localhost:8003 http://localhost:8004

  # Process 4 datasets on 2 servers (2 datasets per server, sequential)
  python batch_process_multi.py /data/d1 /data/d2 /data/d3 /data/d4 \\
      --servers http://localhost:8003 http://localhost:8004

  # Auto-detect servers on default ports
  python batch_process_multi.py /data/dataset1 /data/dataset2 --auto-servers
        """
    )
    
    parser.add_argument("input_dirs", nargs="+", type=str,
                        help="Directories containing mp4 files (one per dataset)")
    parser.add_argument("--servers", nargs="+", type=str, default=None,
                        help="Server URLs (e.g., http://localhost:8003 http://localhost:8004)")
    parser.add_argument("--auto-servers", action="store_true",
                        help="Auto-detect servers on ports 8003-8010")
    parser.add_argument("--output-suffix", type=str, default="_3dflow",
                        help="Suffix for output directories (default: _3dflow)")
    parser.add_argument("--data-type", type=str, default="RGB", choices=["RGB", "RGBD"],
                        help="Data type (default: RGB)")
    parser.add_argument("--track-mode", type=str, default="offline", choices=["offline", "online"],
                        help="Track mode (default: offline)")
    parser.add_argument("--grid-size", type=int, default=10,
                        help="Grid size (default: 10)")
    parser.add_argument("--vo-points", type=int, default=756,
                        help="VO points (default: 756)")
    parser.add_argument("--fps", type=int, default=0,
                        help="FPS sampling rate, 0=auto (default: 0)")
    parser.add_argument("--max-frames", type=int, default=None,
                        help="Maximum frames to process (default: auto)")
    parser.add_argument("--viz-every", type=int, default=1000,
                        help="Generate visualization every N videos (default: 1000)")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip files that already have output")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show assignment without processing")
    
    args = parser.parse_args()
    
    # Validate input directories
    input_dirs = [os.path.abspath(d) for d in args.input_dirs]
    for d in input_dirs:
        if not os.path.isdir(d):
            print(f"Error: Input directory not found: {d}")
            sys.exit(1)
    
    # Get servers
    if args.auto_servers:
        print("Auto-detecting servers...")
        servers = []
        for port in range(8003, 8011):
            url = f"http://localhost:{port}"
            if check_server_health(url):
                info = get_server_info(url)
                gpu_mem = info.get("gpu_memory_free", "N/A")
                print(f"  Found: {url} (GPU free: {gpu_mem})")
                servers.append(url)
        
        if not servers:
            print("Error: No servers found. Start servers first:")
            print("  docker compose -f docker-compose.multi.yml up -d")
            sys.exit(1)
    elif args.servers:
        servers = args.servers
    else:
        print("Error: Specify --servers or use --auto-servers")
        sys.exit(1)
    
    # Check all servers
    print(f"\nChecking {len(servers)} servers...")
    healthy_servers = []
    for server in servers:
        if check_server_health(server):
            healthy_servers.append(server)
            print(f"  ✓ {server}")
        else:
            print(f"  ✗ {server} (not responding)")
    
    if not healthy_servers:
        print("\nError: No healthy servers available")
        sys.exit(1)
    
    servers = healthy_servers
    print(f"\n{len(servers)} healthy servers available")
    
    # Create tasks - assign datasets to servers round-robin
    tasks = []
    for i, input_dir in enumerate(input_dirs):
        server = servers[i % len(servers)]
        output_dir = input_dir.rstrip("/") + args.output_suffix
        name = os.path.basename(input_dir)
        
        mp4_count = len(get_mp4_files(input_dir))
        
        tasks.append(DatasetTask(
            input_dir=input_dir,
            output_dir=output_dir,
            server_url=server,
            name=name
        ))
        
        print(f"\nDataset: {name}")
        print(f"  Input: {input_dir} ({mp4_count} mp4 files)")
        print(f"  Output: {output_dir}")
        print(f"  Server: {server}")
    
    if args.dry_run:
        print("\n[DRY RUN] Would process above assignments")
        sys.exit(0)
    
    # Process datasets in parallel
    print("\n" + "=" * 60)
    print("STARTING PARALLEL PROCESSING")
    print("=" * 60)
    print(f"Processing {len(tasks)} datasets on {len(servers)} servers")
    print("(Check server logs: docker compose -f docker-compose.multi.yml logs -f)")
    print()
    
    start_time = time.time()
    results = []
    
    # Progress tracking
    progress_lock = threading.Lock()
    
    def progress_callback(dataset_name, message):
        with progress_lock:
            print(f"[{dataset_name}] {message}")
    
    # Process tasks - group by server to avoid overloading
    server_tasks = {}
    for task in tasks:
        if task.server_url not in server_tasks:
            server_tasks[task.server_url] = []
        server_tasks[task.server_url].append(task)
    
    # Process each server's tasks in parallel
    with ThreadPoolExecutor(max_workers=len(servers)) as executor:
        futures = []
        
        for server_url, server_task_list in server_tasks.items():
            # For each server, process its tasks sequentially but servers run in parallel
            def process_server_tasks(tasks_list):
                server_results = []
                for task in tasks_list:
                    result = process_dataset(
                        task=task,
                        data_type=args.data_type,
                        track_mode=args.track_mode,
                        grid_size=args.grid_size,
                        vo_points=args.vo_points,
                        fps=args.fps,
                        max_frames=args.max_frames,
                        visualize_every=args.viz_every,
                        skip_existing=args.skip_existing,
                        progress_callback=progress_callback
                    )
                    server_results.append(result)
                    progress_callback(task.name, f"Completed: {result['successful']}/{result['total']} successful")
                return server_results
            
            future = executor.submit(process_server_tasks, server_task_list)
            futures.append(future)
        
        # Collect results
        for future in as_completed(futures):
            try:
                server_results = future.result()
                results.extend(server_results)
            except Exception as e:
                print(f"Error: {e}")
    
    total_time = time.time() - start_time
    
    # Print summary
    print("\n" + "=" * 60)
    print("MULTI-SERVER PROCESSING COMPLETE")
    print("=" * 60)
    
    total_videos = sum(r["total"] for r in results)
    total_successful = sum(r["successful"] for r in results)
    total_failed = sum(r["failed"] for r in results)
    
    print(f"  Total datasets: {len(results)}")
    print(f"  Total videos: {total_videos}")
    print(f"  Successful: {total_successful}")
    print(f"  Failed: {total_failed}")
    print(f"  Total time: {total_time:.1f}s")
    print()
    
    print("Per-dataset results:")
    for r in results:
        status = "✓" if r["success"] else "✗"
        print(f"  {status} {r['dataset']}: {r['successful']}/{r['total']} in {r['elapsed_time']:.1f}s ({r['server']})")
        if not r["success"] and r.get("message"):
            print(f"      Error: {r['message']}")


if __name__ == "__main__":
    main()





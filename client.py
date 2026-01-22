#!/usr/bin/env python3
"""
SpaTrackerV2 Inference Client

Simple client to send inference requests to the SpaTrackerV2 server.
"""

import argparse
import requests
import sys
from typing import Optional


def send_inference_request(
    video_path: str,
    output_dir: str,
    server_url: str = "http://localhost:8000",
    data_type: str = "RGB",
    track_mode: str = "offline",
    grid_size: int = 10,
    vo_points: int = 756,
    fps: int = 1,
    visualize: bool = True,
    mask_path: Optional[str] = None,
    timeout: int = 3600
) -> dict:
    """
    Send an inference request to the SpaTrackerV2 server.
    
    Args:
        video_path: Path to the video file (must be accessible from the server)
        output_dir: Directory to save results (must be accessible from the server)
        server_url: URL of the inference server
        data_type: "RGB" or "RGBD"
        track_mode: "offline" or "online"
        grid_size: Grid size for tracking points
        vo_points: Number of visual odometry points
        fps: Frame sampling rate
        visualize: Whether to generate visualization video
        mask_path: Optional path to mask image
        timeout: Request timeout in seconds (default: 3600 = 1 hour)
    
    Returns:
        Server response as dictionary
    """
    endpoint = f"{server_url}/inference"
    
    payload = {
        "video_path": video_path,
        "output_dir": output_dir,
        "data_type": data_type,
        "track_mode": track_mode,
        "grid_size": grid_size,
        "vo_points": vo_points,
        "fps": fps,
        "visualize": visualize,
    }
    
    if mask_path:
        payload["mask_path"] = mask_path
    
    # Long timeout for inference (default 1 hour)
    response = requests.post(endpoint, json=payload, timeout=timeout)
    
    if response.status_code == 200:
        return response.json()
    else:
        raise Exception(f"Server error ({response.status_code}): {response.text}")


def check_health(server_url: str = "http://localhost:8000") -> dict:
    """Check server health status."""
    response = requests.get(f"{server_url}/health")
    return response.json()


def main():
    parser = argparse.ArgumentParser(description="SpaTrackerV2 Inference Client")
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Inference command
    infer_parser = subparsers.add_parser("infer", help="Run inference on a video")
    infer_parser.add_argument("--video", "-v", type=str, required=True,
                              help="Path to video file (must be accessible from server)")
    infer_parser.add_argument("--output", "-o", type=str, required=True,
                              help="Output directory (must be accessible from server)")
    infer_parser.add_argument("--server", "-s", type=str, default="http://localhost:8000",
                              help="Server URL (default: http://localhost:8000)")
    infer_parser.add_argument("--data-type", type=str, default="RGB", choices=["RGB", "RGBD"],
                              help="Data type (default: RGB)")
    infer_parser.add_argument("--track-mode", type=str, default="offline", choices=["offline", "online"],
                              help="Track mode (default: offline)")
    infer_parser.add_argument("--grid-size", type=int, default=10,
                              help="Grid size (default: 10)")
    infer_parser.add_argument("--vo-points", type=int, default=756,
                              help="VO points (default: 756)")
    infer_parser.add_argument("--fps", type=int, default=1,
                              help="FPS sampling rate (default: 1)")
    infer_parser.add_argument("--no-viz", action="store_true",
                              help="Disable visualization")
    infer_parser.add_argument("--mask", type=str, default=None,
                              help="Path to mask image")
    
    # Health check command
    health_parser = subparsers.add_parser("health", help="Check server health")
    health_parser.add_argument("--server", "-s", type=str, default="http://localhost:8000",
                               help="Server URL (default: http://localhost:8000)")
    
    args = parser.parse_args()
    
    if args.command is None:
        parser.print_help()
        sys.exit(1)
    
    if args.command == "health":
        try:
            result = check_health(args.server)
            print("Server Health Check:")
            print(f"  Status: {result.get('status', 'unknown')}")
            print(f"  Models Loaded: {result.get('models_loaded', [])}")
            print(f"  CUDA Available: {result.get('cuda_available', False)}")
            print(f"  GPU Memory: {result.get('gpu_memory_allocated', 'N/A')}")
        except requests.exceptions.ConnectionError:
            print(f"Error: Cannot connect to server at {args.server}")
            sys.exit(1)
    
    elif args.command == "infer":
        print(f"Sending inference request to {args.server}...")
        print(f"  Video: {args.video}")
        print(f"  Output: {args.output}")
        print(f"  Data Type: {args.data_type}")
        print(f"  Track Mode: {args.track_mode}")
        print()
        print("⏳ Inference is running on the server...")
        print("   (Check server logs with: docker compose logs -f)")
        print()
        
        try:
            result = send_inference_request(
                video_path=args.video,
                output_dir=args.output,
                server_url=args.server,
                data_type=args.data_type,
                track_mode=args.track_mode,
                grid_size=args.grid_size,
                vo_points=args.vo_points,
                fps=args.fps,
                visualize=not args.no_viz,
                mask_path=args.mask,
                timeout=3600  # 1 hour timeout
            )
            
            if result.get("success"):
                elapsed = result.get('elapsed_time')
                elapsed_str = f" ({elapsed:.2f}s)" if elapsed else ""
                print(f"\n✓ Inference completed successfully!{elapsed_str}")
                print(f"  Output NPZ: {result.get('output_path')}")
                if result.get("video_path"):
                    print(f"  Output Video: {result.get('video_path')}")
            else:
                print(f"\n✗ Inference failed: {result.get('message')}")
                sys.exit(1)
                
        except requests.exceptions.ConnectionError:
            print(f"Error: Cannot connect to server at {args.server}")
            sys.exit(1)
        except Exception as e:
            print(f"Error: {e}")
            sys.exit(1)


if __name__ == "__main__":
    main()


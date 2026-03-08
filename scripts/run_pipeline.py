import argparse
import sys
import os
import open3d as o3d

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.pipeline.detection_pipeline import DetectionPipeline
from src.visualization.visualize_pointcloud import visualize_result

def main():
    parser = argparse.ArgumentParser(description="Run LiDAR Detection Pipeline")
    parser.add_argument("--input", type=str, required=True, help="Path to input .pcd or .bin file")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config file")
    parser.add_argument("--visualize", action="store_true", help="Display visualization after processing")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input):
        print(f"Error: Input file {args.input} not found.")
        return

    pipeline = DetectionPipeline(args.config)
    results = pipeline.run(args.input)
    
    if results:
        print(f"\nPipeline Results:")
        print(f"-----------------")
        print(f"Execution Time: {results['execution_time']:.2f} seconds")
        print(f"Objects Detected: {results['num_objects']}")
        
        pipeline.save_results(results)
        
        if args.visualize:
            print("Launching visualization...")
            geometries = [results['object_cloud'], results['ground_cloud']] + results['boxes']
            visualize_result(geometries)

if __name__ == "__main__":
    main()

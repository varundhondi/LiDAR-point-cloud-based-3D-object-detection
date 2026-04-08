import open3d as o3d
import yaml
import time
import logging
import os
from src.preprocessing.voxel_downsample import voxel_downsample
from src.segmentation.ransac_ground_plane import segment_ground
from src.clustering.dbscan_cluster import cluster_points
from src.detection.bounding_box import get_bounding_boxes
from src.visualization.visualize_pointcloud import colorize_clusters

def setup_logging(log_path='logs/pipeline.log'):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_path),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger("Pipeline")

class DetectionPipeline:
    def __init__(self, config_path):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        self.logger = setup_logging()

    def run(self, pcd_path, visualize=False):
        self.logger.info(f"Starting pipeline for: {pcd_path}")
        start_time = time.time()

        # 1. Load point cloud
        if pcd_path.endswith(".bin"):
            import numpy as np
            
            points = np.fromfile(pcd_path, dtype=np.float32).reshape(-1, 4)
            xyz = points[:, :3]

            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(xyz)

        else:
            pcd = o3d.io.read_point_cloud(pcd_path)

        if not pcd.has_points():
            self.logger.error("Failed to load point cloud or file is empty.")
            return None

        # 2. Voxel downsampling
        pcd_down = voxel_downsample(pcd, self.config['voxel_size'])

        # 3. Ground plane segmentation
        ground_cloud, object_cloud = segment_ground(
            pcd_down, 
            distance_threshold=self.config['ransac_distance_threshold'],
            ransac_n=self.config['ransac_n'],
            num_iterations=self.config['ransac_iterations']
        )

        # 4. Clustering
        labels = cluster_points(
            object_cloud, 
            eps=self.config['dbscan_eps'], 
            min_points=self.config['dbscan_min_points']
        )

        # 5. Bounding boxes
        boxes = get_bounding_boxes(
            object_cloud, 
            labels, 
            min_points=self.config['min_points'],
            max_points=self.config['max_points']
        )

        # Colorize result for visualization
        object_cloud = colorize_clusters(object_cloud, labels)

        pipeline_time = time.time() - start_time
        self.logger.info(f"Pipeline completed in {pipeline_time:.2f} seconds. Detected {len(boxes)} objects.")

        results = {
            "object_cloud": object_cloud,
            "ground_cloud": ground_cloud,
            "boxes": boxes,
            "execution_time": pipeline_time,
            "num_objects": len(boxes)
        }
        
        return results

    def save_results(self, results, output_dir='data/results'):
        os.makedirs(output_dir, exist_ok=True)
        o3d.io.write_point_cloud(os.path.join(output_dir, "object_cloud.pcd"), results['object_cloud'])
        o3d.io.write_point_cloud(os.path.join(output_dir, "ground_cloud.pcd"), results['ground_cloud'])
        self.logger.info(f"Results saved to {output_dir}")
        o3d.io.write_point_cloud(
            os.path.join(output_dir, "colored_objects.pcd"),
            results['object_cloud']
        )

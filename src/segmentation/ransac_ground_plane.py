import open3d as o3d
import logging

logger = logging.getLogger(__name__)

def segment_ground(pcd, distance_threshold=0.3, ransac_n=3, num_iterations=100):
    """
    Segment the ground plane using RANSAC.
    Returns the ground cloud and the cloud without the ground.
    """
    logger.info(f"Segmenting ground plane: distance_threshold={distance_threshold}, iterations={num_iterations}")
    plane_model, inliers = pcd.segment_plane(distance_threshold=distance_threshold,
                                             ransac_n=ransac_n,
                                             num_iterations=num_iterations)
    
    ground_cloud = pcd.select_by_index(inliers)
    non_ground_cloud = pcd.select_by_index(inliers, invert=True)
    
    logger.info(f"Ground points: {len(ground_cloud.points)}, Non-ground points: {len(non_ground_cloud.points)}")
    return ground_cloud, non_ground_cloud

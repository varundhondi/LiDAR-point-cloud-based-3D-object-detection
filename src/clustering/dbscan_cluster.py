import open3d as o3d
import numpy as np
import logging

logger = logging.getLogger(__name__)

def cluster_points(pcd, eps=0.5, min_points=10):
    """
    Cluster points using DBSCAN.
    Returns labels for each point.
    """
    logger.info(f"Clustering points: eps={eps}, min_points={min_points}")
    labels = np.array(pcd.cluster_dbscan(eps=eps, min_points=min_points, print_progress=False))
    
    if len(labels) > 0:
        max_label = labels.max()
        logger.info(f"Point cloud has {max_label + 1} clusters")
    else:
        logger.info("No clusters detected")
        
    return labels

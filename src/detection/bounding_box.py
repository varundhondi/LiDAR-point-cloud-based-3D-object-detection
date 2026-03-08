import open3d as o3d
import pandas as pd
import logging

logger = logging.getLogger(__name__)

def get_bounding_boxes(pcd, labels, min_points=10, max_points=1000):
    """
    Generate Axis Aligned Bounding Boxes for each cluster.
    """
    logger.info(f"Generating bounding boxes: min_points={min_points}, max_points={max_points}")
    obbs = []
    
    # Group indices by label
    label_series = pd.Series(range(len(labels)))
    clusters_indices = label_series.groupby(labels, sort=False).apply(list).tolist()
    
    unique_labels = np.unique(labels)
    cluster_count = 0
    
    for i, indices in enumerate(clusters_indices):
        # Skip noise (label -1)
        if i < len(unique_labels) and unique_labels[i] == -1:
            continue
            
        nb_pts = len(indices)
        if min_points < nb_pts < max_points:
            sub_cloud = pcd.select_by_index(indices)
            obb = sub_cloud.get_axis_aligned_bounding_box()
            obb.color = (0, 0, 1) # Blue boxes
            obbs.append(obb)
            cluster_count += 1
            
    logger.info(f"Generated {cluster_count} bounding boxes")
    return obbs

import numpy as np # Needed for unique

import open3d as o3d
import numpy as np
import matplotlib.pyplot as plt

def visualize_result(pcd_list, window_name="LiDAR Detection"):
    """
    Visualize a list of Open3D geometries.
    """
    o3d.visualization.draw_geometries(pcd_list, window_name=window_name)

def colorize_clusters(pcd, labels):
    """
    Colorize point cloud based on cluster labels.
    """
    max_label = labels.max()
    colors = plt.get_cmap("tab20")(labels / (max_label if max_label > 0 else 1))
    colors[labels < 0] = 0 # Noise is black
    pcd.colors = o3d.utility.Vector3dVector(colors[:, :3])
    return pcd

import open3d as o3d
import logging

logger = logging.getLogger(__name__)

def voxel_downsample(pcd, voxel_size):
    """
    Downsample the point cloud using a voxel grid filter.
    """
    logger.info(f"Voxel downsampling with voxel_size={voxel_size}")
    pcd_down = pcd.voxel_down_sample(voxel_size=voxel_size)
    logger.info(f"Downsampled from {len(pcd.points)} to {len(pcd_down.points)} points")
    return pcd_down

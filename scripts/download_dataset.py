import os
import urllib.request
import zipfile
import logging
import open3d as o3d

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Downloader")

def download_sample_data():
    raw_dir = 'data/raw'
    os.makedirs(raw_dir, exist_ok=True)
    
    logger.info("Downloading sample dataset via Open3D built-in dataset fetcher...")
    try:
        # Use Open3D's built-in dataset fetcher
        dataset = o3d.data.PCDPointCloud()
        target_path = os.path.join(raw_dir, "sample.pcd")
        
        # Copy the downloaded file to our raw data directory
        import shutil
        shutil.copy(dataset.path, target_path)
        
        logger.info(f"Sample data stored in {target_path}")
    except Exception as e:
        logger.error(f"Failed to download dataset: {e}")

if __name__ == "__main__":
    download_sample_data()

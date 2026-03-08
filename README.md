# LiDAR 3D Object Detection Pipeline

This project implements a clean, modular computer vision pipeline for 3D object detection from LiDAR point clouds using Open3D and Scikit-Learn.

## Project Overview

The system processes raw point cloud data (`.pcd`) to identify and locate objects (e.g., vehicles, pedestrians) in 3D space. It is designed for offline local execution and demonstration.

### Algorithms Used
1.  **Voxel Grid Downsampling**: Reduces point cloud density while preserving structure for faster processing.
2.  **RANSAC Plane Segmentation**: Identifies and removes the dominant ground plane from the scene.
3.  **DBSCAN Clustering**: Groups remaining non-ground points into distinct object clusters.
4.  **Axis-Aligned Bounding Box (AABB)**: Generates 3D bounding boxes around detected clusters for localization.

## Project Structure

```text
lidar_detection/
├── data/           # Raw and processed datasets
├── src/            # Modular source code
│   ├── preprocessing/
│   ├── segmentation/
│   ├── clustering/
│   ├── detection/
│   ├── pipeline/
│   └── visualization/
├── scripts/        # CLI runners and data utilities
├── configs/        # Parameter settings (YAML)
├── dashboard/      # Streamlit UI
├── logs/           # Pipeline logs
└── requirements.txt
```

## How to Run

### 1. Setup Environment
It is recommended to use a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\\Scripts\\activate
pip install -r requirements.txt
```

### 2. Download Sample Dataset
```bash
python scripts/download_dataset.py
```

### 3. Run CLI Pipeline
Process a sample file and visualize results:
```bash
python scripts/run_pipeline.py --input data/raw/sample.pcd --visualize
```

### 4. Launch Dashboard Demo
Run the interactive Streamlit app:
```bash
streamlit run dashboard/streamlit_app.py
```

## Algorithms Explanation
- **Voxel Downsampling**: Uses `o3d.geometry.PointCloud.voxel_down_sample`.
- **RANSAC**: Uses `o3d.geometry.PointCloud.segment_plane`.
- **DBSCAN**: Uses `o3d.geometry.PointCloud.cluster_dbscan`.
- **BBox**: Uses `o3d.geometry.PointCloud.get_axis_aligned_bounding_box`.

---
*Created for senior computer vision engineering requirements.*

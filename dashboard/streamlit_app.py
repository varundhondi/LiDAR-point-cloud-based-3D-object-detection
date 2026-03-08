import streamlit as st
import open3d as o3d
import numpy as np
import os
import sys
import time

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.pipeline.detection_pipeline import DetectionPipeline

st.set_page_config(page_title="LiDAR 3D Object Detection", layout="wide")

st.title("🚁 LiDAR 3D Object Detection Dashboard")
st.markdown("""
This dashboard provides a demo of the **Modular LiDAR Detection Pipeline**.
Upload a `.pcd` file to detect objects like cars, pedestrians, or obstacles.
""")

st.sidebar.header("Configuration")
voxel_size = st.sidebar.slider("Voxel size", 0.05, 0.5, 0.2)
ransac_dist = st.sidebar.slider("RANSAC Dist Threshold", 0.1, 1.0, 0.3)
dbscan_eps = st.sidebar.slider("DBSCAN EPS", 0.1, 2.0, 0.5)

uploaded_file = st.file_uploader("Choose a Point Cloud file (.pcd)", type=['pcd'])

if uploaded_file is not None:
    # Save uploaded file temporarily
    temp_path = os.path.join("data/raw", uploaded_file.name)
    os.makedirs("data/raw", exist_ok=True)
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    st.success(f"File uploaded: {uploaded_file.name}")
    
    if st.button("Run Detection Pipeline"):
        with st.spinner("Processing Point Cloud..."):
            pipeline = DetectionPipeline("configs/config.yaml")
            # Override config with UI params if needed
            pipeline.config['voxel_size'] = voxel_size
            pipeline.config['ransac_distance_threshold'] = ransac_dist
            pipeline.config['dbscan_eps'] = dbscan_eps
            
            results = pipeline.run(temp_path)
            
            if results:
                col1, col2 = st.columns(2)
                col1.metric("Objects Detected", results['num_objects'])
                col2.metric("Execution Time", f"{results['execution_time']:.2f}s")
                
                st.subheader("Processing Logs")
                with open("logs/pipeline.log", "r") as f:
                    logs = f.readlines()
                    st.text("".join(logs[-10:])) # Show last 10 lines
                
                st.info("Results saved to `data/results/`. Open Open3D for 3D visualization via CLI.")

else:
    st.info("Please upload a .pcd file to begin.")

import streamlit as st
import open3d as o3d
import numpy as np
import os
import sys
import time
import pandas as pd
import plotly.graph_objects as go

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.pipeline.detection_pipeline import DetectionPipeline

# Page Configuration
st.set_page_config(
    page_title="LiDAR 3D Object Detection", 
    page_icon="🚁",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Premium Look
st.markdown("""
    <style>
    .main {
        background: linear-gradient(135deg, #1e1e2f 0%, #121212 100%);
        color: white;
    }
    .stButton>button {
        background: linear-gradient(45deg, #00c6ff, #0072ff);
        color: white;
        border: none;
        padding: 10px 24px;
        border-radius: 8px;
        font-weight: bold;
        transition: 0.3s;
    }
    .stButton>button:hover {
        transform: scale(1.05);
        box-shadow: 0 4px 15px rgba(0,198,255,0.4);
    }
    .metric-card {
        background: rgba(255, 255, 255, 0.05);
        padding: 20px;
        border-radius: 12px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
    }
    </style>
    """, unsafe_allow_html=True)

st.title("🚁 LiDAR 3D Object Detection")
st.markdown("### Interactive Local Computer Vision Pipeline")
st.write("---")

# Sidebar
st.sidebar.image("https://raw.githubusercontent.com/isl-org/Open3D/master/docs/_static/open3d_logo_horizontal.png", width=200)
st.sidebar.header("🛠 Pipeline Configuration")
voxel_size = st.sidebar.slider("Voxel size (m)", 0.05, 0.5, 0.2, help="Lower values keep more detail but increase processing time.")
ransac_dist = st.sidebar.slider("RANSAC Dist Threshold", 0.1, 1.0, 0.3, help="Threshold for ground plane identification.")
dbscan_eps = st.sidebar.slider("DBSCAN EPS", 0.1, 2.0, 0.5, help="Distance between points to be considered in the same cluster.")
dbscan_min_pts = st.sidebar.slider("Min Cluster Points", 5, 50, 10)

st.sidebar.write("---")
st.sidebar.info("This system runs completely offline and modularly.")

def plot_3d_point_cloud(results):
    """
    Render 3D point cloud and bounding boxes using Plotly.
    """
    # Object Points
    obj_pcd = results['object_cloud']
    obj_pts = np.asarray(obj_pcd.points)
    obj_colors = np.asarray(obj_pcd.colors)
    
    # Ground Points (subsample for performance in browser)
    ground_pcd = results['ground_cloud']
    if len(ground_pcd.points) > 5000:
        ground_pcd = ground_pcd.random_down_sample(0.2)
    ground_pts = np.asarray(ground_pcd.points)
    
    fig = go.Figure()

    # Add ground (Grey)
    fig.add_trace(go.Scatter3d(
        x=ground_pts[:, 0], y=ground_pts[:, 1], z=ground_pts[:, 2],
        mode='markers',
        marker=dict(size=1, color='lightgrey', opacity=0.5),
        name='Ground Plane'
    ))

    # Add Clusters
    fig.add_trace(go.Scatter3d(
        x=obj_pts[:, 0], y=obj_pts[:, 1], z=obj_pts[:, 2],
        mode='markers',
        marker=dict(size=2, color=obj_colors),
        name='Detected Objects'
    ))

    # Add Bounding Boxes
    for box in results['boxes']:
        corners = np.asarray(box.get_box_points())
        # Define edges for trace
        edges = [
            [0,1], [1,2], [2,3], [3,0], # Bottom
            [4,5], [5,6], [6,7], [7,4], # Top
            [0,4], [1,5], [2,6], [3,7]  # Verticals
        ]
        for edge in edges:
            fig.add_trace(go.Scatter3d(
                x=[corners[edge[0]][0], corners[edge[1]][0]],
                y=[corners[edge[0]][1], corners[edge[1]][1]],
                z=[corners[edge[0]][2], corners[edge[1]][2]],
                mode='lines',
                line=dict(color='red', width=4),
                showlegend=False
            ))

    fig.update_layout(
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            bgcolor='rgb(16, 16, 24)'
        ),
        margin=dict(l=0, r=0, b=0, t=0),
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
    )
    
    return fig

# Main UI
uploaded_file = st.file_uploader("📤 Upload Point Cloud file (.pcd)", type=['pcd'])

if uploaded_file is not None:
    # Save uploaded file temporarily
    temp_path = os.path.join("data/raw", uploaded_file.name)
    os.makedirs("data/raw", exist_ok=True)
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    st.success(f"File uploaded: {uploaded_file.name}")
    
    if st.button("🚀 Run Detection Pipeline"):
        with st.spinner("Processing Point Cloud..."):
            pipeline = DetectionPipeline("configs/config.yaml")
            # Update config with UI params
            pipeline.config['voxel_size'] = voxel_size
            pipeline.config['ransac_distance_threshold'] = ransac_dist
            pipeline.config['dbscan_eps'] = dbscan_eps
            pipeline.config['dbscan_min_points'] = dbscan_min_pts
            
            results = pipeline.run(temp_path)
            
            if results:
                m_col1, m_col2, m_col3 = st.columns(3)
                m_col1.metric("Objects Detected", results['num_objects'], delta=None)
                m_col2.metric("Execution Time", f"{results['execution_time']:.2f}s")
                m_col3.metric("Clustered Points", f"{len(np.asarray(results['object_cloud'].points))}")
                
                st.write("---")
                st.subheader("📊 3D Interactive Visualization")
                plotly_fig = plot_3d_point_cloud(results)
                st.plotly_chart(plotly_fig, use_container_width=True)
                
                with st.expander("📝 View Pipeline Logs"):
                    if os.path.exists("logs/pipeline.log"):
                        with open("logs/pipeline.log", "r") as f:
                            logs = f.readlines()
                            st.code("".join(logs[-20:])) 
                
                st.balloons()
else:
    st.info("👋 Welcome! Please upload a `.pcd` file in the box above to start the pipeline.")
    # Show example data if available
    if os.path.exists("data/raw/sample.pcd"):
        st.write("---")
        st.write("💡 Tip: You can find a sample file in `data/raw/sample.pcd`.")

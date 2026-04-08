import streamlit as st
import open3d as o3d
import numpy as np
import os
import sys
import pandas as pd
import plotly.graph_objects as go

# Fix module path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.pipeline.detection_pipeline import DetectionPipeline

# Page Setup
st.set_page_config(
    page_title="LiDAR 3D Object Detection",
    page_icon="🚁",
    layout="wide"
)

st.title("🚁 LiDAR 3D Object Detection Dashboard")
st.markdown("---")

# Sidebar Controls
st.sidebar.header("⚙ Pipeline Settings")

voxel_size = st.sidebar.slider(
    "Voxel Size",
    0.05, 0.5, 0.2
)

ransac_dist = st.sidebar.slider(
    "RANSAC Threshold",
    0.1, 1.0, 0.3
)

dbscan_eps = st.sidebar.slider(
    "DBSCAN EPS",
    0.1, 2.0, 0.5
)

dbscan_min_pts = st.sidebar.slider(
    "DBSCAN Min Points",
    5, 50, 10
)

st.sidebar.markdown("---")

# Dataset Folder
dataset_folder = "osfstorage-archive/samples/LIDAR_TOP"

# File Selection Mode
st.subheader("📂 Select Dataset Frame")

selected_file = None

if os.path.exists(dataset_folder):

    lidar_files = sorted(os.listdir(dataset_folder))

    selected_file = st.selectbox(
        "Choose LiDAR Frame",
        lidar_files
    )

# Upload Option
st.subheader("📤 Or Upload Custom File")

uploaded_file = st.file_uploader(
    "Upload .pcd or .bin file",
    type=['pcd', 'bin']
)

# 3D Visualization Function
def plot_3d_point_cloud(results):

    obj_pcd = results['object_cloud']
    ground_pcd = results['ground_cloud']

    obj_pts = np.asarray(obj_pcd.points)
    obj_colors = np.asarray(obj_pcd.colors)

    if len(ground_pcd.points) > 5000:
        ground_pcd = ground_pcd.random_down_sample(0.2)

    ground_pts = np.asarray(ground_pcd.points)

    fig = go.Figure()

    # Ground
    fig.add_trace(go.Scatter3d(
        x=ground_pts[:,0],
        y=ground_pts[:,1],
        z=ground_pts[:,2],
        mode='markers',
        marker=dict(size=1, color='lightgrey'),
        name='Ground'
    ))

    # Objects
    fig.add_trace(go.Scatter3d(
        x=obj_pts[:,0],
        y=obj_pts[:,1],
        z=obj_pts[:,2],
        mode='markers',
        marker=dict(size=2, color=obj_colors),
        name='Objects'
    ))

    # Bounding Boxes
    for box in results['boxes']:

        corners = np.asarray(box.get_box_points())

        edges = [
            [0,1],[1,2],[2,3],[3,0],
            [4,5],[5,6],[6,7],[7,4],
            [0,4],[1,5],[2,6],[3,7]
        ]

        for edge in edges:

            fig.add_trace(go.Scatter3d(
                x=[corners[edge[0]][0], corners[edge[1]][0]],
                y=[corners[edge[0]][1], corners[edge[1]][1]],
                z=[corners[edge[0]][2], corners[edge[1]][2]],
                mode='lines',
                line=dict(color='red', width=3),
                showlegend=False
            ))

    fig.update_layout(
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            bgcolor='black'
        ),
        margin=dict(l=0, r=0, t=0, b=0)
    )

    return fig

# Run Detection Button
if st.button("🚀 Run Detection"):

    pipeline = DetectionPipeline("configs/config.yaml")

    # Update config
    pipeline.config['voxel_size'] = voxel_size
    pipeline.config['ransac_distance_threshold'] = ransac_dist
    pipeline.config['dbscan_eps'] = dbscan_eps
    pipeline.config['dbscan_min_points'] = dbscan_min_pts

    if uploaded_file is not None:

        os.makedirs("data/raw", exist_ok=True)

        temp_path = os.path.join(
            "data/raw",
            uploaded_file.name
        )

        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        input_path = temp_path

    elif selected_file is not None:

        input_path = os.path.join(
            dataset_folder,
            selected_file
        )

    else:

        st.error("No file selected.")
        st.stop()

    with st.spinner("Processing LiDAR frame..."):

        results = pipeline.run(input_path)

    if results:

        pipeline.save_results(results)

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Objects Detected",
            results['num_objects']
        )

        col2.metric(
            "Execution Time",
            f"{results['execution_time']:.2f}s"
        )

        col3.metric(
            "Points",
            len(np.asarray(
                results['object_cloud'].points
            ))
        )

        st.subheader("📊 3D Visualization")

        fig = plot_3d_point_cloud(results)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # Logs
        with st.expander("📝 Pipeline Logs"):

            if os.path.exists("logs/pipeline.log"):

                with open(
                    "logs/pipeline.log",
                    "r"
                ) as f:

                    logs = f.readlines()

                    st.code(
                        "".join(logs[-20:])
                    )

        st.success("Detection completed!")

# Batch Mode
st.write("---")
st.subheader("🎬 Batch Processing Mode")

if st.button("▶ Run First 10 Frames"):

    pipeline = DetectionPipeline("configs/config.yaml")

    files = sorted(os.listdir(dataset_folder))

    progress = st.progress(0)

    results_list = []

    for i, file in enumerate(files[:10]):

        file_path = os.path.join(
            dataset_folder,
            file
        )

        results = pipeline.run(file_path)

        if results:

            results_list.append({
                "Frame": file,
                "Objects": results['num_objects'],
                "Time (s)": round(results['execution_time'], 2)
            })

        progress.progress((i+1)/10)

    st.success("Batch Processing Completed!")

    # Show results table
    if results_list:

        import pandas as pd

        df = pd.DataFrame(results_list)

        st.subheader("📊 Batch Results")

        st.dataframe(df)
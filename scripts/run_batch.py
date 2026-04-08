import os
from src.pipeline.detection_pipeline import DetectionPipeline

folder = "osfstorage-archive/samples/LIDAR_TOP"

pipeline = DetectionPipeline("configs/config.yaml")

files = sorted(os.listdir(folder))

for file in files[:10]:   # process first 10 frames
    file_path = os.path.join(folder, file)

    print(f"Processing {file}")

    results = pipeline.run(file_path)

    if results:
        pipeline.save_results(results)

print("Batch processing completed.")
from ultralytics import YOLO
import os

# --- Configuration ---
DATA_YAML_PATH = 'ThreeBlackMarkerDefects.v6i.yolov8/data.yaml'

# 2. Load a pre-trained model
model = YOLO('yolov8n.pt') 

# 3. Start training - THIS PART MUST BE WRAPPED
if __name__ == '__main__':
    results = model.train(
        data=DATA_YAML_PATH, 
        epochs=100,                     # Total number of training cycles
        imgsz=640,                      # Input image size
        batch=16,                       # Adjust batch size based on your GPU VRAM
        device=0,                       # Use GPU 0
        name='my_first_yolov8_run'      # Name of the output folder in runs/detect/
    )
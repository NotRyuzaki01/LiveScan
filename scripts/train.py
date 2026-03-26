from ultralytics import YOLO

# Load a model
model = YOLO("yolov8n.pt")

# Train the model
results = model.train(
    data="data/data.yaml",
    epochs=5,
    imgsz=640,
    #device=0,  # Use 0 for GPU, or remove for CPU
    project="runs/detect",
    name="train"
)

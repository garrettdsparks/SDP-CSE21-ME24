from pathlib import Path
from ultralytics import YOLO

# Load your trained weights
model = YOLO("../models/daisy_best.pt")

# Run inference on a folder of unseen test images
results = model.predict(
    source="test_images/",
    conf=0.35,        # Confidence threshold (adjust between 0.25 and 0.50)
    save=True,        # Saves annotated images to runs/detect/predict/
    project="demo_output",
    name="sponsor_demo",
    exist_ok=True,
)

for r in results:
    img_name = Path(r.path).name
    boxes = r.boxes
    if len(boxes) == 0:
        print(f"[SAFE]   {img_name} — No daisy-chaining detected")
    else:
        for box in boxes:
            cls_name = model.names[int(box.cls[0])]
            conf = float(box.conf[0])
            print(f"[HAZARD] {img_name} — {cls_name} ({conf:.1%} confidence)")
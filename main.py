from fastapi import FastAPI, File, UploadFile
import uvicorn
import cv2
import numpy as np
from ultralytics import YOLO

app = FastAPI(title="EdgeTrack-API", description="Quantized YOLOv10 Microservice for Edge Nodes")

# Load the optimized ONNX model.
# We add task="detect" to fix that warning you saw in the terminal!
print("Loading optimized ONNX model...")
model = YOLO("yolov10n.onnx", task="detect")


@app.post("/detect")
async def detect_objects(file: UploadFile = File(...)):
    """
    Receives an image frame, runs the ONNX model, and returns JSON bounding boxes.
    """
    # 1. Read the uploaded image file into an OpenCV format
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # 2. Run inference using the optimized model
    results = model(img)

    # 3. Parse the results into a clean REST API JSON format
    detections = []
    for result in results:
        boxes = result.boxes
        for box in boxes:
            # Extract coordinates, confidence, and class name
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = box.conf[0].item()
            cls = int(box.cls[0].item())
            class_name = model.names[cls]

            detections.append({
                "class": class_name,
                "confidence": round(conf, 2),
                "bbox": [round(x1), round(y1), round(x2), round(y2)]
            })

    return {"filename": file.filename, "detections": detections}


if __name__ == "__main__":
    # Run the server on port 8000
    uvicorn.run(app, host="0.0.0.0", port=8000)
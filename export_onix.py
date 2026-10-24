from ultralytics import YOLO
import os


def export_model():
    print("Downloading YOLOv10 Nano model...")
    # This will automatically download yolov10n.pt if it's not local
    model = YOLO("yolov10n.pt")

    print("Exporting to ONNX format for edge deployment...")
    # Exporting with dynamic axes allows for flexible batch sizes later if needed
    # We use half=True to export in FP16 (16-bit precision) to save memory
    export_path = model.export(format="onnx", dynamic=False, half=True)

    print(f"Export successful! Optimized model saved to: {export_path}")

    # Quick file size comparison
    pt_size = os.path.getsize("yolov10n.pt") / (1024 * 1024)
    onnx_size = os.path.getsize("yolov10n.onnx") / (1024 * 1024)
    print(f"Original PyTorch Size: {pt_size:.2f} MB")
    print(f"Optimized ONNX Size: {onnx_size:.2f} MB")


if __name__ == "__main__":
    export_model()
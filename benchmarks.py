import time
import cv2
import numpy as np
from ultralytics import YOLO
import onnxruntime as ort


def generate_dummy_frames(num_frames=100, width=640, height=640):
    """Generates random noise frames to simulate a video feed."""
    return [np.random.randint(0, 255, (height, width, 3), dtype=np.uint8) for _ in range(num_frames)]


def benchmark_pytorch(frames):
    print("\n--- Benchmarking PyTorch (.pt) ---")
    model = YOLO("yolov10n.pt")

    start_time = time.time()
    for frame in frames:
        _ = model(frame, verbose=False)
    total_time = time.time() - start_time

    fps = len(frames) / total_time
    print(f"Total Time for {len(frames)} frames: {total_time:.2f} seconds")
    print(f"Average FPS: {fps:.2f}")
    return fps


def benchmark_onnx(frames):
    print("\n--- Benchmarking ONNX (.onnx) ---")
    # Using ONNX Runtime which is highly optimized for CPU/Edge inferencing
    model = YOLO("yolov10n.onnx")

    start_time = time.time()
    for frame in frames:
        _ = model(frame, verbose=False)
    total_time = time.time() - start_time

    fps = len(frames) / total_time
    print(f"Total Time for {len(frames)} frames: {total_time:.2f} seconds")
    print(f"Average FPS: {fps:.2f}")
    return fps


if __name__ == "__main__":
    print("Generating 100 dummy frames for stress test...")
    test_frames = generate_dummy_frames(100)

    pt_fps = benchmark_pytorch(test_frames)
    onnx_fps = benchmark_onnx(test_frames)

    improvement = ((onnx_fps - pt_fps) / pt_fps) * 100
    print(f"\n🚀 Performance Boost: ONNX is {improvement:.1f}% faster than PyTorch on this machine.")
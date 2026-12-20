"""Render every frame of the bundled road clip with EdgeTrack's YOLO11s detector.

Run from the repository root with python -m evaluation.render_demo.
Requires FFmpeg with libx264 and the Python dependencies in requirements-dev.txt.
"""
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image

from MotorBikeHelNoHelDetect import detect

PUBLIC = Path(__file__).resolve().parents[1] / 'public'
FPS = 30
SIZE = 960


def overlay(frame, detections):
    occupied = []
    for item in detections:
        x, y, right, bottom = map(round, item['bbox'])
        helmet = item['class'] == 'helmet'
        color = (118, 255, 180) if helmet else (34, 97, 255)  # BGR
        text = ('HELMET ' if helmet else 'NO HELMET ') + f"{item['confidence']:.0%}"
        font = cv2.FONT_HERSHEY_DUPLEX
        (width, height), _ = cv2.getTextSize(text, font, .60, 1)
        width, height = width + 16, height + 16
        # Keep the most confident labels readable when two riders overlap.
        positions = [(x, y-height), (right-width, y-height), (right, y), (x-width, y),
                     (x, bottom), (right-width, bottom)]
        for left, top in positions:
            if left < 0 or top < 0 or top+height > SIZE or left+width > SIZE:
                continue
            if any(left < r and top < b and left+width > l and top+height > t
                   for l,t,r,b in occupied):
                continue
            occupied.append((left, top, left+width, top+height))
            cv2.rectangle(frame, (left,top), (left+width,top+height), color, -1)
            cv2.putText(frame, text, (left+8,top+height-8), font, .60, (12,12,12), 1, cv2.LINE_AA)
            break
        cv2.rectangle(frame, (x,y), (right,bottom), (12,12,12), 5, cv2.LINE_AA)
        cv2.rectangle(frame, (x,y), (right,bottom), color, 3, cv2.LINE_AA)


def main():
    stream = cv2.VideoCapture(str(PUBLIC / 'traffic-raw.mp4'))
    if not stream.isOpened() or stream.get(cv2.CAP_PROP_FPS) != FPS:
        raise ValueError('Expected the 30 fps traffic-raw.mp4 clip')
    args = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
            '-s', f'{SIZE}x{SIZE}', '-r', str(FPS), '-i', '-', '-an', '-c:v', 'libx264',
            '-g', str(FPS), '-crf', '18', '-preset', 'fast', '-pix_fmt', 'yuv420p',
            '-movflags', '+faststart', str(PUBLIC / 'traffic-detected.mp4')]
    counts = []
    with subprocess.Popen(args, stdin=subprocess.PIPE) as encoder:
        with encoder.stdin:
            while True:
                ok, frame = stream.read()
                if not ok:
                    break
                if frame.shape != (SIZE, SIZE, 3):
                    raise ValueError('Unexpected frame size')
                image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                detections = detect(image, fast=True)
                counts.append(len(detections))
                if len(counts) == 180:
                    cv2.imwrite(str(PUBLIC / 'traffic-raw-poster.webp'), frame,
                                [cv2.IMWRITE_WEBP_QUALITY, 92])
                overlay(frame, detections)
                encoder.stdin.write(frame.tobytes())
                if len(counts) == 180:
                    cv2.imwrite(str(PUBLIC / 'traffic-poster.webp'), frame,
                                [cv2.IMWRITE_WEBP_QUALITY, 92])
    stream.release()
    if encoder.returncode or len(counts) != 450:
        raise RuntimeError('Video encoding did not complete')
    print(f'{len(counts)} frames, {sum(counts)} boxes, {np.count_nonzero(counts)} frames with detections')


if __name__ == '__main__':
    main()

"""Burn the track overlay into the demo. See docs/EVALUATION.md for inference."""
from pathlib import Path
import json
import subprocess
import sys

import cv2

PUBLIC = Path(__file__).resolve().parents[1] / 'public'
FPS = 30
SIZE = 960


def overlay(frame, detections):
    occupied = []
    for item in detections:
        x, y, right, bottom = map(round, item['box'])
        helmet = item['label'] == 0
        color = (118, 255, 180) if helmet else (34, 97, 255)
        text = f"#{item['track']} " + ('HELMET' if helmet else 'NO HELMET')
        font = cv2.FONT_HERSHEY_DUPLEX
        (width, height), _ = cv2.getTextSize(text, font, .60, 1)
        width, height = width + 14, height + 14
        middle = (x+right-width)//2
        # Keep labels off other riders' faces. A box can stand alone in dense traffic.
        for l, t in ((middle, y-height-2), (right+3, y), (x-width-3, y), (middle, bottom+2)):
            l = max(0, min(l, SIZE-width))
            if t < 0 or t+height > SIZE:
                continue
            if any(l < r and t < b and l+width > u and t+height > v
                   for u,v,r,b in occupied+[d['box'] for d in detections]):
                continue
            occupied.append((l, t, l+width, t+height))
            cv2.rectangle(frame, (l,t), (l+width,t+height), color, -1)
            cv2.putText(frame, text, (l+7,t+height-7), font, .60, (12,12,12), 1, cv2.LINE_AA)
            break
        cv2.rectangle(frame, (x,y), (right,bottom), (12,12,12), 5, cv2.LINE_AA)
        cv2.rectangle(frame, (x,y), (right,bottom), color, 3, cv2.LINE_AA)


def main(cache, clip):
    base = 'city' if clip=='city' else 'traffic'
    count, poster = (240, 30) if base == 'city' else (450, 179)
    stream = cv2.VideoCapture(str(PUBLIC / f'{base}-raw.mp4'))
    frames = json.loads((cache / f'{clip}-tracked.json').read_text())
    if not stream.isOpened() or stream.get(cv2.CAP_PROP_FPS) != FPS or len(frames) != count:
        raise ValueError('Expected a 30 fps clip with matching tracking samples')
    args = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
            '-s', f'{SIZE}x{SIZE}', '-r', str(FPS), '-i', '-', '-an', '-c:v', 'libx264',
            '-g', str(FPS), '-crf', '20', '-preset', 'fast', '-pix_fmt', 'yuv420p',
            '-movflags', '+faststart', str(PUBLIC / f'{base}-detected.mp4')]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as encoder:
        with encoder.stdin:
            for i, predictions in enumerate(frames):
                ok, frame = stream.read()
                if not ok or frame.shape != (SIZE, SIZE, 3):
                    raise ValueError('Unexpected frame data')
                if i == poster:
                    cv2.imwrite(str(PUBLIC / f'{base}-raw-poster.webp'), frame,
                                [cv2.IMWRITE_WEBP_QUALITY, 85])
                overlay(frame, predictions['detections'])
                encoder.stdin.write(frame.tobytes())
                if i == poster:
                    cv2.imwrite(str(PUBLIC / f'{base}-poster.webp'), frame,
                                [cv2.IMWRITE_WEBP_QUALITY, 85])
    stream.release()
    if encoder.returncode:
        raise RuntimeError('Video encoding did not complete')


if __name__ == '__main__':
    main(Path(sys.argv[1]), sys.argv[2])

"""Review a camera or a recorded video locally. Press Q or Escape to close."""
import argparse
from pathlib import Path

import cv2
from PIL import Image

from MotorBikeHelNoHelDetect import detect


def run(path=None, display=True):
    stream = cv2.VideoCapture(str(path) if path else 0)
    if not stream.isOpened():
        stream.release()
        raise OSError('Could not open the video or camera')
    stride = max(1, round(stream.get(cv2.CAP_PROP_FPS)/3)) if path else 1
    frame_index = 0
    try:
        while stream.grab():
            current = frame_index
            frame_index += 1
            if current % stride:
                continue
            ok, frame = stream.retrieve()
            if not ok:
                break
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            rows = detect(image, fast=True)
            print(current, [(r['class'], round(r['confidence'], 2)) for r in rows])
            if not display:
                continue
            for row in rows:
                x, y, r, b = map(round, row['bbox'])
                color = (118, 255, 180) if row['class'] == 'helmet' else (34, 97, 255)
                label = f"{row['class']} {row['confidence']:.0%}"
                cv2.rectangle(frame, (x, y), (r, b), color, 2)
                cv2.putText(frame, label, (x, max(20, y-6)), cv2.FONT_HERSHEY_SIMPLEX, .6, color, 2)
            cv2.imshow('EdgeTrack', frame)
            if cv2.waitKey(1) & 255 in (27, ord('q')):
                break
    finally:
        stream.release()
        if display:
            cv2.destroyAllWindows()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path, nargs='?')
    parser.add_argument('--headless', action='store_true')
    args = parser.parse_args()
    run(args.video, not args.headless)

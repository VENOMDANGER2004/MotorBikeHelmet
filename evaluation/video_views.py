"""Collect full-frame and overlapping zoom views for replay and evaluation."""
import argparse
import json
from pathlib import Path

import cv2
from PIL import Image

from MotorBikeHelNoHelDetect import views, zoom_views
from evaluation.video import REGIONS


def collect(image, zoom):
    return views(image, fast=True) + (zoom_views(image) if zoom else [])


def save(source, dest, clip=None):
    stream = cv2.VideoCapture(str(source))
    if not stream.isOpened():
        raise OSError(source)
    with dest.open('w') as f:
        i = 0
        while stream.grab():
            if clip is None or i % 10 == 0:
                ok, frame = stream.retrieve()
                if not ok:
                    raise OSError(source)
                if clip is not None:
                    x,y,w,h = REGIONS[clip]
                    frame = frame[y:y+h, x:x+w]
                image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                groups = collect(image, clip is not None or i % 3 == 0)
                print(json.dumps({'time':i/30, 'groups':groups}), file=f, flush=True)
                if i % 60 == 0:
                    print(source.name, i, flush=True)
            i += 1
    stream.release()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('--clips', type=Path, help='Directory of the four sorted 4K road clips')
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    save(Path('public/traffic-raw.mp4'), args.cache / 'demo.jsonl')
    save(Path('public/city-raw.mp4'), args.cache / 'city.jsonl')
    if args.clips:
        files = sorted(args.clips.glob('*.mp4'))
        for clip in (1, 2):
            save(files[clip], args.cache / f'{clip}.jsonl', clip)

"""Helmet detection for local images. The web worker uses the same algorithms."""
import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

MODELS = Path(__file__).resolve().parent / 'public/models'
SIZE = 640
CLASSES = ('helmet', 'no_helmet')


@lru_cache(maxsize=3)
def session(name):
    config = ort.SessionOptions()
    config.intra_op_num_threads = 2
    return ort.InferenceSession(str(MODELS / f'helmet-{name}.onnx'), config,
                                providers=['CPUExecutionProvider'])


def iou(a, b):
    x, y, r, d = a
    l, t, u, v = b
    area = max(0, min(r, u) - max(x, l)) * max(0, min(d, v) - max(y, t))
    return area / max(1e-9, (r-x)*(d-y) + (u-l)*(v-t) - area)


def predict(tensor, name, flipped):
    pixels = tensor[:, :, :, ::-1].copy() if flipped else tensor
    output = session(name).run(None, {'images': pixels})[0][0].T
    candidates = output[output[:, 4:].max(1) >= 0.08]
    keep = []
    for x, y, w, h, a, b in sorted(candidates.tolist(), key=lambda row: -max(row[4:])):
        if flipped:
            x = SIZE - x
        box = [x - w/2, y - h/2, x + w/2, y + h/2]
        if all(iou(box, det['box']) < 0.48 for det in keep):
            keep.append({'box': box, 'scores': [a, b]})
            if len(keep) == 100:
                break
    return keep


def prepare(image):
    image = image.convert('RGB')
    scale = SIZE / max(image.size)
    w, h = (max(1, round(k * scale)) for k in image.size)
    x, y = (SIZE-w)//2, (SIZE-h)//2
    frame = Image.new('RGB', (SIZE, SIZE), (114,)*3)
    frame.paste(image.resize((w, h), Image.Resampling.BILINEAR), (x, y))
    tensor = np.asarray(frame, dtype=np.float32).transpose(2, 0, 1)[None] / 255
    return tensor, (x, y, w, h)


def views(image, fast=False):
    tensor, (x, y, w, h) = prepare(image)
    result = []
    for name, flip in [('11s', False)] if fast else [('8n', False), ('8n', True), ('11s', False), ('11s', True)]:
        group = predict(tensor, name, flip)
        for item in group:
            box = item['box']
            item['box'] = [max(0, min(image.size[i % 2], (v - (x,y)[i%2]) * image.size[i%2] / (w,h)[i%2]))
                           for i, v in enumerate(box)]
        result.append(group)
    return result


def fuse(groups, image=None, threshold=0.2, rescore=False):
    """Cluster at most one vote per view, retaining secondary class evidence."""
    pending = sorted([(i, d) for i, group in enumerate(groups) for d in group],
                     key=lambda p: -max(p[1]['scores']))
    clusters = []
    for i, det in pending:
        best = max((c for c in clusters if i not in c),
                   key=lambda c: iou(next(iter(c.values()))['box'], det['box']), default=None)
        if best and iou(next(iter(best.values()))['box'], det['box']) >= 0.42:
            best[i] = det
        else:
            clusters.append({i: det})
    results = []
    for c in clusters:
        weights = np.array([max(d['scores']) for d in c.values()])
        box = np.average([d['box'] for d in c.values()], axis=0, weights=weights)
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        weights = [4 if i >= 2 else 1 for i in c]
        scores = np.average([d['scores'] for d in c.values()], axis=0, weights=weights)
        label = int(scores.argmax())
        votes = [int(np.argmax(d['scores'])) for d in c.values()]
        coverage = sum(weights) / (10 if len(groups) == 4 else len(groups))
        verifier = label
        if image is not None:
            region = image.crop(crop_bounds(box, *image.size)).resize((96, 96), Image.Resampling.BILINEAR)
            tensor = np.asarray(region, dtype=np.float32).transpose(2, 0, 1)[None] / 255
            a, b = session('26n').run(None, {'images': tensor})[0][0]
            p = 1 / (1 + np.exp(b-a))
            verifier = int(p < 0.5)
            if rescore:  # Experimental comparison only, never used in production.
                beta = 0.30 if votes.count(label) >= 3 and verifier != label else 0.45
                strength = max(scores.max(), 0.8*scores.sum())
                scores = (1-beta)*scores + beta*strength*np.array([p, 1-p])
                label = int(scores.argmax())
        confidence = float(scores[label] * (0.15 + 0.85*coverage))
        if confidence >= threshold:
            results.append({'class': CLASSES[label], 'confidence': confidence, 'bbox': box.tolist(),
                            'support': votes.count(label),
                            'review': votes.count(label) <= len(groups)/2 or confidence < 0.5 or label != verifier})
    return sorted(results, key=lambda item: -item['confidence'])


def crop_bounds(box, w, h):
    x, y, r, b = box
    px, py = (r-x)*0.22, (b-y)*0.22
    return (max(0, int(x-px)), max(0, int(y-py)),
            min(w, int(np.ceil(r+px))), min(h, int(np.ceil(b+py))))


def detect(image, fast=False):
    image = ImageOps.exif_transpose(image).convert('RGB')
    return fuse(views(image, fast), None if fast else image)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    parser.add_argument('--fast', action='store_true')
    args = parser.parse_args()
    with Image.open(args.path) as img:
        print(json.dumps(detect(img, args.fast), indent=2))

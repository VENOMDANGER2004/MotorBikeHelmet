"""Class-aware one-to-one precision, recall, F1 and 101-point interpolated AP at IoUs 0.50–0.95."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from MotorBikeHelNoHelDetect import CLASSES, fuse, iou, merge_zoom


def measure(predictions, gt, cutoff=.50):
    aps = []
    events = []
    for label in CLASSES:
        target = {k: [x for x, name in v if name == label] for k, v in gt.items()}
        n = sum(len(v) for v in target.values())
        dets = [(image, d) for image, pred in predictions.items() for d in pred if d['class'] == label]
        hits = []
        for image, d in sorted(dets, key=lambda t: -t[1]['confidence']):
            boxes = target.get(image, [])
            overlaps = [iou(d['bbox'], b) for b in boxes]
            hit = max(overlaps, default=0) >= cutoff
            if hit:
                boxes.pop(int(np.argmax(overlaps)))
            hits.append(hit)
            events.append((d['confidence'], hit))
        tp = np.cumsum(hits)
        p = tp / np.arange(1, 1+len(hits))
        aps.append(np.mean([np.max(p[tp >= r*n], initial=0) for r in np.linspace(0, 1, 101)]))
    return aps, events


def evaluate(predictions, gt):
    aps, events = measure(predictions, gt)
    ap = [np.mean(measure(predictions, gt, n/100)[0]) for n in range(50,96,5)]
    print(f'mAP50:95 {np.mean(ap):.4f}, mAP75 {ap[5]:.4f}')
    print(f'mAP50 {np.mean(aps):.4f} (helmet {aps[0]:.4f}, no helmet {aps[1]:.4f})')
    total = sum(len(t) for t in gt.values())
    for threshold in (0.20, 0.30):
        subset = [t for s,t in events if s >= threshold]
        tp = sum(subset)
        print(f'{threshold:.2f}: TP {tp}, FP {len(subset)-tp}, FN {total-tp}, P {tp/max(len(subset),1):.3f}, '
              f'R {tp/total:.3f}, F1 {2*tp/(total+len(subset)):.3f}')


def compare(directory):
    truth = defaultdict(list)
    data = json.loads((directory / '_annotations.coco.json').read_text())
    files = {im['id']: directory / im['file_name'] for im in data['images']}
    for row in data['annotations']:
        x, y, w, h = row['bbox']
        truth[row['image_id']].append(([x, y, x+w, y+h], CLASSES[row['category_id']-1]))
    cached = dict(json.loads(line) for line in (directory / 'predictions.jsonl').read_text().splitlines())
    assert set(cached) == set(files), "Incomplete prediction cache"
    for name, indices, verify in [('8n', [0], False), ('11s', [2], False),
                                  ('11s + experimental rescoring', [2], True),
                                  ('fusion (production)', [0,1,2,3], False),
                                  ('fusion + experimental rescoring', [0,1,2,3], True)]:
        print(name)
        predictions = {}
        for k, groups in cached.items():
            with Image.open(files[k]) as image:
                predictions[k] = fuse([groups[i] for i in indices],
                                      image.convert('RGB') if verify else None, threshold=0, rescore=verify)
        evaluate(predictions, truth)
    path = directory / 'tiles.jsonl'
    if path.exists():
        tiles = dict(json.loads(line) for line in path.read_text().splitlines())
        assert set(tiles) == set(files), "Incomplete tile cache"
        print('fusion + four zoom views (optional)')
        evaluate({k: merge_zoom(fuse(groups, threshold=0), tiles[k], threshold=0)
                  for k, groups in cached.items()}, truth)


if __name__ == '__main__':
    compare(Path(sys.argv[1]))

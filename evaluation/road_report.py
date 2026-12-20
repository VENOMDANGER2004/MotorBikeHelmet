"""Count missed riders, false detections and label errors on fixed test frames."""
import json
import sys
from pathlib import Path

import numpy as np
from MotorBikeHelNoHelDetect import CLASSES, iou

ROOT = Path(__file__).resolve().parent


def counts(rows, targets, ignore, required_class=None):
    """Count one-to-one matches, with an optional class constraint."""
    remaining = [box for label,box in targets if label==required_class or required_class is None]
    n = len(remaining)
    matches = false = 0
    for row in sorted(rows, key=lambda d:-d['confidence']):
        if required_class is not None and row['label'] != required_class:
            continue
        box = row['box']
        overlaps = [iou(box,b) for b in remaining]
        if max(overlaps, default=0) >= .5:
            remaining.pop(int(np.argmax(overlaps)))
            matches += 1
        elif all(iou(box,b) < .5 for b in ignore):
            false += 1
    return np.array([matches, false, n-matches])


def report(cache):
    truth = json.loads((ROOT/'road_labels.json').read_text())
    raw = {clip:[json.loads(line)['groups'][0] for line in (cache/f'{clip}.jsonl').read_text().splitlines()]
           for clip in truth}
    tracked = {clip:json.loads((cache/f'{clip}-tracked.json').read_text()) for clip in truth}
    standard = {clip:json.loads((cache/f'{clip}-standard.json').read_text()) for clip in truth}
    for name, processed in [('YOLO11s, full frame',None), ('Standard upload, tracked',standard),
                            ('Detailed upload, tracked',tracked)]:
        totals = np.zeros((3,3),dtype=int)
        for clip, frames in truth.items():
            for second, labels in frames.items():
                index = int(second)*3
                if processed is None:
                    rows = [dict(confidence=max(d['scores']),label=int(np.argmax(d['scores'])),box=d['box'])
                            for d in raw[clip][index] if max(d['scores'])>=.20]
                else:
                    rows = processed[clip][index]['detections']
                targets = [(i,b) for i,cls in enumerate(CLASSES) for b in labels.get(cls,[])]
                for k,cls in enumerate([None,0,1]):
                    totals[k] += counts(rows,targets,labels.get('ignore',[]),cls)
        print(name)
        for label,(tp,fp,fn) in zip(['head','helmet','no helmet','class-aware'],[*totals,totals[1:].sum(0)]):
            print(f'{label}: TP {tp}, FP {fp}, FN {fn}, P {tp/max(tp+fp,1):.3f}, '
                  f'R {tp/max(tp+fn,1):.3f}, F1 {2*tp/max(2*tp+fp+fn,1):.3f}')


if __name__ == '__main__':
    report(Path(sys.argv[1]))

"""Measure visual changes between adjacent frames, independently of tracker IDs."""
import json
import sys
from pathlib import Path
from MotorBikeHelNoHelDetect import iou


def changes(frames):
    transitions = links = flips = gaps = 0
    for a,b in zip(frames,frames[1:]):
        pairs = [(iou(x['box'],y['box']),i,j) for i,x in enumerate(a) for j,y in enumerate(b)]
        used_a, used_b = set(), set()
        for score,i,j in sorted(pairs,reverse=True):
            if score < .25 or i in used_a or j in used_b:
                continue
            used_a.add(i)
            used_b.add(j)
            flips += a[i]['label'] != b[j]['label']
            links += 1
        gaps += len(a)+len(b)-2*len(used_a)
        transitions += len(a)+len(b)
    print(f'{sum(map(len,frames))} boxes, {links} adjacent matches, {flips} class changes, '
          f'{gaps}/{transitions} unmatched endpoints ({gaps/max(transitions,1):.2%})')


def report(cache,clip):
    print(clip)
    raw = [json.loads(line)['groups'][0] for line in (cache/f'{clip}.jsonl').read_text().splitlines()]
    original = [[dict(box=d['box'],label=int(d['scores'][1]>d['scores'][0]))
                 for d in rows if max(d['scores'])>=.2] for rows in raw]
    processed = json.loads((cache/f'{clip}-tracked.json').read_text())
    print('Single pass')
    changes(original)
    print('Tracked')
    changes([f['detections'] for f in processed])
    print('Interpolated boxes:',sum(d['interpolated'] for f in processed for d in f['detections']))


if __name__=='__main__':
    for name in ['fine','city']:
        report(Path(sys.argv[1]),name)

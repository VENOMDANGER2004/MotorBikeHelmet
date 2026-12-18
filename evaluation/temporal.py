"""Fit a sign-symmetric video classifier and evaluate it on unseen clips.

One signed score per observed head (positive means helmet). Swapping both
class labels negates both inputs and targets. A bias-free layer avoids
learning that almost every training observation happens to have a helmet.
"""
import json
from collections import Counter

import numpy as np

from evaluation.tracks import ROOT, TEST, TRAIN, annotated, features


def evidence(item):
    helmet, bare = item['scores']
    return helmet if helmet >= bare else -bare


def train():
    examples = []
    for clip in TRAIN:
        previous = {}
        for frame in annotated(clip):
            current = {}
            for item, tag, label in frame:
                score = evidence(item)
                history = previous.get(tag, [])
                if history:
                    examples.append(([score, np.mean(history)], 1-2*label))
                current[tag] = (history + [score])[-3:]
            previous = current
    x = np.array([row for row,_ in examples])
    y = np.array([label for _,label in examples])
    # Both labels contribute equal total weight to the regularized fit.
    counts = Counter(y)
    weight = np.array([len(y)/(2*counts[label]) for label in y])
    w = np.linalg.solve(x.T @ (x*weight[:,None]) + np.eye(2), x.T @ (weight*y))
    print('Training windows by class (helmet / no helmet)',counts[1],counts[-1])
    print('Current and past weights',w.tolist())
    return w


def evaluate(coefficients):
    link = np.array(json.loads((ROOT.parent/'src/trackWeights.json').read_text()))
    for clip in TEST:
        # Link ALL detections, including unannotated or false proposals. Only
        # the final scoring step consults the labels. The fit uses no test data.
        previous = []
        history = {}
        counts = Counter()
        full = json.loads((ROOT/'proposals'/f'{clip}.json').read_text())
        for items, labeled in zip(full, annotated(clip), strict=True):
            pairs = [(float(link@features(a,b)), i,j) for i,a in enumerate(previous)
                     for j,b in enumerate(items)]
            used, matches = set(), {}
            for score,i,j in sorted(pairs, key=lambda p:-p[0]):
                if score>=0 and i not in used and j not in matches:
                    used.add(i)
                    matches[j] = i
            updated = {}
            for j,item in enumerate(items):
                past = history.get(matches.get(j), [])
                value = evidence(item)
                out = coefficients @ [value, np.mean(past)] if past else value
                updated[j] = (past + [value])[-3:]
                for target,_,label in labeled:
                    if target == item:
                        counts['reviewed'] += 1
                        counts['raw correct'] += int((value<0)==label)
                        counts['temporal correct'] += int((out<0)==label)
            previous,history = items,updated
        print(f'Clip {clip}', dict(counts))


if __name__ == '__main__':
    weights = train()
    evaluate(weights)
    (ROOT.parent / 'src/temporalWeights.json').write_text(json.dumps(weights.tolist())+'\n')

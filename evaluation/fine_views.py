"""Additional small-object views for offline footage, sampled six times a second."""
from pathlib import Path
import sys
import json

import cv2
from PIL import Image
from MotorBikeHelNoHelDetect import views


def enrich(cache):
    stream = cv2.VideoCapture('public/traffic-raw.mp4')
    records = (cache/'demo.jsonl').read_text().splitlines()
    with (cache/'fine.jsonl').open('w') as f:
        for index,line in enumerate(records):
            if not stream.grab():
                raise OSError('Incomplete traffic video')
            sample = json.loads(line)
            if index % 5 == 0:
                frame = stream.retrieve()[1]
                image = Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
                for x in (0,280,560):
                    for y in (0,280,560):
                        valid = []
                        for d in views(image.crop((x,y,x+400,y+400)), fast=True)[0]:
                            l,t,r,b=d['box']
                            if l < 4 or t < 4 or r > 396 or b > 396 or max(r-l,b-t)>90:
                                continue
                            d['box']=[l+x,t+y,r+x,b+y]
                            valid.append(d)
                        sample['groups'].append(valid)
                if index % 60 == 0:
                    print(index,flush=True)
            print(json.dumps(sample),file=f,flush=True)
    stream.release()


if __name__ == '__main__':
    enrich(Path(sys.argv[1]))

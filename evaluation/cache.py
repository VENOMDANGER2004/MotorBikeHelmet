"""Cache the expensive detector passes to compare fusion on identical inputs."""
import json
from pathlib import Path
import sys

from PIL import Image
from MotorBikeHelNoHelDetect import views


def collect(directory):
    data = json.loads((directory / '_annotations.coco.json').read_text())
    with (directory / 'predictions.jsonl').open('w') as file:
        for i, item in enumerate(data['images']):
            with Image.open(directory / item['file_name']) as image:
                predictions = views(image)
            file.write(json.dumps([item['id'], predictions]) + '\n')
            if i % 25 == 0:
                print(i, flush=True)


if __name__ == '__main__':
    collect(Path(sys.argv[1]))

"""Cache the four zoom views using identical tile boundaries to video uploads."""
from pathlib import Path
import sys
import json
from PIL import Image
from MotorBikeHelNoHelDetect import zoom_views


def main(directory):
    images = json.loads((directory / '_annotations.coco.json').read_text())['images']
    with (directory/'tiles.jsonl').open('w') as f:
        for i, item in enumerate(images):
            with Image.open(directory / item['file_name']) as image:
                groups = zoom_views(image)
            print(json.dumps([item['id'],groups]),file=f,flush=True)
            if not i % 25:
                print(directory.name, i, flush=True)


if __name__ == '__main__':
    for path in sys.argv[1:]:
        main(Path(path))

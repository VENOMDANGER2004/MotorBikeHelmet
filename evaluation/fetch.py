"""Download the CC BY 4.0 training and evaluation images, outside the repository."""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

URL = ('https://huggingface.co/datasets/shravya11/bike-helmet-dataset/resolve/'
       'a0b9f0348d2d4d93d1022783adfd4c74200a2fa5/')


def fetch(path, split, name):
    if Path(name).name != name:
        raise ValueError('Expected a plain filename')
    target = path / split / name
    if target.exists():
        return
    for i in range(4):
        try:
            with urlopen(URL + split + '/' + name, timeout=45) as response:
                target.write_bytes(response.read())
            return
        except OSError:
            if i == 3:
                raise
            time.sleep(2 ** i)


if __name__ == '__main__':
    directory = Path(sys.argv[1])
    for part in (sys.argv[2:] or ['valid', 'test']):
        (directory / part).mkdir(parents=True, exist_ok=True)
        fetch(directory, part, '_annotations.coco.json')
        data = json.loads((directory / part / '_annotations.coco.json').read_text())
        print(part, len(data['images']), len(data['annotations']), data['categories'], flush=True)
        with ThreadPoolExecutor(6) as pool:
            list(pool.map(lambda item: fetch(directory, part, item['file_name']), data['images']))

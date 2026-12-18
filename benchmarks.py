"""Measure real end-to-end CPU inference after warm-up, excluding file I/O."""
import argparse
import statistics
from pathlib import Path
from time import perf_counter

from PIL import Image
from MotorBikeHelNoHelDetect import detect


def run(image, count, fast):
    detect(image, fast)
    samples = []
    for _ in range(count):
        start = perf_counter()
        detect(image, fast)
        samples.append(perf_counter() - start)
    mode = 'Live' if fast else 'Photo'
    print(f'{mode}: n={count}, median {statistics.median(samples)*1000:.1f} ms, '
          f'{1/statistics.mean(samples):.2f} frames/s')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path, nargs='?', default=Path('public/street.webp'))
    parser.add_argument('-n', type=int, default=10)
    args = parser.parse_args()
    if args.n < 1:
        parser.error('n must be positive')
    with Image.open(args.image) as source:
        source.load()
        for live in (True, False):
            run(source, args.n, live)

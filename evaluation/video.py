"""Collect 3 Hz YOLO11s proposals from the four original traffic clips."""
from pathlib import Path
import sys
import json
from PIL import Image, ImageDraw
import cv2

from MotorBikeHelNoHelDetect import views, crop_bounds


# Fixed regions chosen from a wide shot of each road to preserve small heads.
REGIONS = [(220, 570, 1250, 1080), (1660, 920, 1152, 1080),
           (1850, 1040, 800, 1100), (2580, 1200, 800, 960)]


def collect(root, out):
    out.mkdir(parents=True, exist_ok=True)
    for clip, path in enumerate(sorted(root.glob('*.mp4'))):
        left, top, width, height = REGIONS[clip]
        stream = cv2.VideoCapture(str(path))
        records = []
        i = 0
        tiles = []
        while stream.grab():
            if i % 10 == 0:
                ok, frame = stream.retrieve()
                if not ok:
                    raise OSError(path)
                image = Image.fromarray(cv2.cvtColor(frame[top:top+height,left:left+width], cv2.COLOR_BGR2RGB))
                proposals = [d for d in views(image, fast=True)[0] if max(d['scores']) >= .2]
                records.append(proposals)
                for row in proposals:
                    x,y,r,b = crop_bounds(row['box'],*image.size)
                    crop = image.crop((x-(r-x)//2,y-(b-y)//3,r+(r-x)//2,b+(b-y)))
                    crop.thumbnail((78,96))
                    tiles.append(crop)
            i += 1
        stream.release()
        sheet = Image.new('RGB',(800,120*((len(tiles)+9)//10)), '#333')
        draw = ImageDraw.Draw(sheet)
        for idx,crop in enumerate(tiles):
            x=80*(idx%10)
            y=120*(idx//10)
            sheet.paste(crop,(x,y))
            draw.text((x,y+96),str(idx),fill='white')
        if tiles:
            sheet.save(out/f'{clip}.jpg', quality=95)
        (out/f'{clip}.json').write_text(json.dumps(records))
        print(path,len(records),len(tiles),flush=True)


if __name__=='__main__':
    collect(Path(sys.argv[1]),Path(sys.argv[2]))

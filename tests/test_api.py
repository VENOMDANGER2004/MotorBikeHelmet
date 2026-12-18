from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from main import app
from MotorBikeHelNoHelDetect import detect, fuse, iou

client = TestClient(app)


def test_detector_and_multipart_api():
    source = Path('public/street.webp').read_bytes()
    r = client.post('/detect', files={'file': ('street.webp', source)})
    assert r.status_code == 200
    detections = r.json()['detections']
    assert [d['class'] for d in detections] == ['helmet', 'no_helmet']
    assert detections[0]['bbox'][0] < 600 and detections[1]['bbox'][0] > 900
    assert detections[1]['review'] is True
    assert 0.8 < detections[0]['confidence'] < 1


def test_bad_upload():
    assert client.post('/detect', files={'file': ('x.jpg', b'bad')}).status_code == 422
    assert client.post('/detect', files={'file': ('x.jpg', bytes(13*1024*1024))}).status_code == 413
    assert client.get('/health').is_success


def test_blank_frame():
    assert detect(Image.new('RGB', (350, 550)), fast=True) == []


def test_agreement_and_missing_votes():
    a = {'box': [5, 5, 25, 25], 'scores': [.9, .01]}
    b = {'box': [6, 6, 26, 26], 'scores': [.01, .91]}
    assert iou(a['box'], b['box']) > 0.8
    assert fuse([[a], [b]])[0]['review']
    assert fuse([[a], [], [], []])[0]['review']
    assert not fuse([[a]]*4)[0]['review']

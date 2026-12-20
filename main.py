"""Optional local HTTP interface. The Vercel site runs its own browser worker."""
from io import BytesIO

from fastapi import FastAPI, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from MotorBikeHelNoHelDetect import detect

app = FastAPI(title='EdgeTrack', description='Motorcycle helmet detection with ONNX Runtime')
MAX_BYTES = 12 * 1024 * 1024


@app.get('/health')
def health():
    return {'status': 'ok'}


@app.post('/detect')
def detect_objects(file: UploadFile, fast: bool = False, detailed: bool = False):
    if fast and detailed:
        raise HTTPException(422, "Choose either fast or detailed analysis.")
    content = file.file.read(MAX_BYTES+1)
    if len(content) > MAX_BYTES:
        raise HTTPException(413, 'Maximum file size is 12 MiB.')
    try:
        with Image.open(BytesIO(content), formats=('JPEG', 'PNG', 'WEBP')) as image:
            if image.width*image.height > 24_000_000:
                raise HTTPException(413, 'Maximum resolution is 24 megapixels.')
            image.load()
    except (OSError, UnidentifiedImageError, SyntaxError, ValueError, Image.DecompressionBombError):
        raise HTTPException(422, 'Expected a valid JPEG, PNG or WebP image.') from None
    return {'filename': file.filename, 'detections': detect(image, fast, detailed)}


if __name__ == '__main__':
    import uvicorn

    uvicorn.run(app, host='127.0.0.1', port=9000)

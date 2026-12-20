# EdgeTrack · Motorcycle helmet detection

[Open the deployed detector](https://fleet-gold-igg4ucn.tmp.now/#detector) · [Download the continuous demo](https://raw.githubusercontent.com/VENOMDANGER2004/MotorBikeHelmet/main/public/traffic-detected.mp4) · [Download the raw video](https://raw.githubusercontent.com/VENOMDANGER2004/MotorBikeHelmet/main/public/traffic-raw.mp4)

The deployed detector currently runs the earlier release. The two MP4 links and the instructions below cover the latest version on GitHub.

Check a still photo, a recorded video or a live camera feed in the browser. EdgeTrack draws boxes around candidate heads, labels helmet use and flags uncertain results for manual review. The website runs inference in a Web Worker using ONNX Runtime Web. Images and video stay on the device.

[Deploy on Vercel](https://vercel.com/new/clone?repository-url=https%3A%2F%2Fgithub.com%2FVENOMDANGER2004%2FMotorBikeHelmet) · [Evaluation and training](docs/EVALUATION.md) · [Model and asset credits](THIRD_PARTY.md)

![EdgeTrack orange cover with a black helmet and detection brackets](docs/screenshots/01-overview.jpg)

Choose **Watch demo** to play the road footage or **Launch detector** to analyze your own media. The cover illustration is separate from the model predictions.

## Continuous video demo

The **On the road** player shows 15 seconds of real traffic. YOLO11s analyzed every frame in advance. The two silent MP4s share the same 450 frames at 30 fps. You can play the demo without downloading any models.

1. Choose **Detections** to see the predicted helmet status and confidence. Green means helmet and orange means no helmet. A box can disappear if the model misses a head.
2. Pause or seek, then choose **Raw video**. The player switches to the same moment without overlays. You can also switch during playback.
3. Choose **Download** to save the selected MP4, or **Try your own clip** to open the local analyzer.

| Detections | Raw video |
| --- | --- |
| [![Model scores over seven head detections](docs/screenshots/10-detections.jpg)](https://raw.githubusercontent.com/VENOMDANGER2004/MotorBikeHelmet/main/public/traffic-detected.mp4) | [![The same road frame with the detection overlay removed](docs/screenshots/11-raw.jpg)](https://raw.githubusercontent.com/VENOMDANGER2004/MotorBikeHelmet/main/public/traffic-raw.mp4) |

The demo uses a cropped excerpt from one of the tracker training videos. It illustrates the single-frame detector and is excluded from the held-out video results. The detector produced 1,819 boxes across the sequence. A rider can appear in many frames, and some boxes cover pedestrians or background objects. [Source and license](THIRD_PARTY.md#models-and-data).

## Try the detector

### Photos

Choose **Run sample** for the illustrated two-rider example. To check your own JPEG, PNG or WebP, select **Upload image** or drop a file on the button. The limit is 12 MiB and 24 megapixels. The percentage is a model score. A **Review** tag means weak evidence, disagreement or missing support across views. Download **JSON** for the original image dimensions, pixel boxes, labels, scores and review flags.

![Two model-predicted boxes with a review flag on the unhelmeted rider](docs/screenshots/02-results.jpg)

### Recorded video

Choose **Upload video** to open a browser-decodable clip, or **Analyze clip** to run inference on a short traffic sample. The analyzer samples three frames per second of video. Processing time depends on the device and can exceed the clip duration. After analysis, play, step or scrub through the samples. **Video JSON** exports timestamps, frame dimensions and numbered tracks.

![Video replay with a track number, frame controls and JSON export](docs/screenshots/08-video.jpg)

The tracker links nearby detections across consecutive samples. An ID can change after a missed frame. A class change on the same track triggers review. Check the original clip for events between samples. Distant heads can disappear when a wide road scene is resized. Crop to the lane of interest for a closer view.

In frame 8 of the sample, the single-frame detector changes its mind on rider #1. The video classifier still suggests a helmet. EdgeTrack keeps the original prediction visible, adds a review flag and includes both labels in the export.

![Frame 8 shows a disagreement between the current frame and the preceding observations](docs/screenshots/09-review.jpg)

### Camera

Choose **Use camera** and allow video access. The live view runs one pass per frame as fast as the device permits. **Freeze & check** stops the camera and sends the selected frame through the full still-image pipeline. **Stop camera**, hiding the tab or leaving the detector section releases the stream.

![Camera mode using Chromium's simulated camera in the automated browser test](docs/screenshots/03-camera.jpg)

This screenshot uses Chromium's simulated camera. A physical webcam was not required for the test.

### Interactive model

The **3D view** link opens an original Three.js helmet. Drag it or focus the canvas and use the left and right arrow keys. Opening a step changes the viewing angle. The grid button toggles wireframe and the circular arrow resets rotation.

![An interactive solid motorcycle helmet and the first explanation](docs/screenshots/04-model.jpg)

![Wireframe mode reveals the visor, shell, vents and hinge geometry](docs/screenshots/05-wireframe.jpg)

The website uses React, Motion for mask reveals, Lenis for scrolling, React Bits Magnet for the main action and a browser adaptation of Unsloth Studio's image dropzone. Reduced-motion preferences disable the animated scroll and entrances. The 3D viewer loads as its section approaches.

### Mobile

The mobile menu links directly to the video demo. The raw and labeled views share a player. In the detector, inputs and results stack below the preview.

<img src="docs/screenshots/06-mobile.jpg" alt="Mobile overview showing the compact header and launch buttons" width="31%"> <img src="docs/screenshots/12-mobile-video.jpg" alt="Mobile demo with the raw and detection controls above the video" width="31%"> <img src="docs/screenshots/07-mobile-results.jpg" alt="Mobile detector showing the image, upload controls and results" width="31%">

## What changed in the model

The original API expected a missing general-purpose YOLOv10 export. Its object classes did not distinguish helmet use. The repository now includes three ready-to-run ONNX files, a learned video tracker and a classifier for sequences of frames.

- **Photos** use YOLO11s and YOLOv8n on both the original and mirrored frame. The pipeline merges boxes, weights class evidence and discounts detections supported by fewer views.
- **Review** uses a YOLO26n classifier fine-tuned on 3,131 labeled crops. It flags disagreements. Allowing the classifier to change labels reduced test mAP50 in our experiment.
- **Video files** use YOLO11s and a logistic link model trained on consecutive detections from two clips. A second model trained on video helmet labels compares the current frame with up to three previous samples. Camera mode uses YOLO11s alone.

### Measured results

| Detector | mAP50 | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| YOLOv8n | 58.4% | 73.8% | 64.7% | 68.9% |
| YOLO11s | 70.3% | 88.8% | 72.2% | 79.6% |
| Two models, two views | **80.0%** | 88.6% | **79.1%** | **83.6%** |

The photo comparison used 64 test images with 187 annotated heads. Precision, recall and F1 use a score threshold of 0.20. mAP50 averages both classes at an overlap threshold of 0.50. The test comparison informed the choice to keep the classifier advisory. There is no independent production benchmark.

On two separate test clips, **98 of 125** manually reviewed head detections had the correct helmet label. The tracker made **86 correct links out of 89** on the selected detections. The cross-frame classifier agreed with 94 of the 125 annotations, so it is advisory. These figures exclude missed heads and ambiguous crops. [Reproduce the tests and inspect the limitations](docs/EVALUATION.md).

**Use for visual review only.** The model can miss people, confuse shadows or hair with helmets and detect bystanders. It cannot verify helmet fit, certification or chin-strap use. Never use its output alone for enforcement or safety decisions.

## Run the website

Use Node.js 22.12+ or Node.js 24 and npm. The lockfile and ONNX weights are included.

```sh
npm ci
npm run dev
```

Open the URL printed by Vite. Camera access requires localhost or HTTPS. Use a current browser with WebAssembly SIMD, Web Workers and OffscreenCanvas. The first still-image analysis downloads approximately 56 MB of model data plus the WebAssembly runtime. The landing page does not load the models.

```sh
npm test
npm run build
npm run preview -- --port 4173 --strictPort
```

With preview running, use a second terminal for the browser suite. It uses a simulated camera and checks image errors, real inference, frame capture, continuous MP4 playback, switching views, video analysis, JSON downloads, WebGL rotation, navigation and responsive layouts.

```sh
# Install a Playwright browser if system Chromium is unavailable
npx playwright install chromium
npm run test:browser
# Refresh the screenshots
CAPTURE=1 npm run test:browser
```

### Vercel

Import this repository into Vercel at the root. The checked-in configuration uses Vite, `npm run build` and the `dist` output directory. No server or API key is needed. An authenticated CLI can publish with `npx vercel --prod`. Keep the model files in `public/models` so the worker can fetch them from the same origin.

## Optional Python tools

Use Python 3.12 in a virtual environment. The local HTTP service accepts multipart images and is independent of the browser app.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python MotorBikeHelNoHelDetect.py public/street.webp
python benchmarks.py -n 5
python main.py
```

In another terminal, run `curl -F file=@public/street.webp http://127.0.0.1:9000/detect`. Append `?fast=true` for a single detector pass. The server rejects oversized or invalid images. Requests to this API send the selected file to the server.

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
python RealtimeVisionSys.py public/traffic.webm --headless
python RealtimeVisionSys.py  # webcam with a local display
```

With the development dependencies and FFmpeg with libx264 installed, run `python -m evaluation.render_demo` to recreate the labeled MP4 from `public/traffic-raw.mp4`. Both clips are 960 × 960. The script runs the included YOLO11s ONNX model on every decoded frame and retains the original timing.

The OpenCV viewer runs single-frame detection. Browser video mode adds tracking and replay. The original Pygame phone-screen experiment is preserved separately in [examples/phone_aura.py](examples/phone_aura.py) and needs pygame and OpenCV.

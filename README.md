# EdgeTrack: motorcycle helmet detection

EdgeTrack checks whether motorcycle riders are wearing helmets. Give it a photo, a recorded video or a live camera feed and it draws a box around each head, labels it **Helmet** or **No helmet**, and flags uncertain results for a person to review. All of the detection runs inside your browser, so your photos and videos never leave your device.

**[Open the live website](https://edgetrack-helmet.vercel.app/)** · [Watch the no-helmet demo](https://edgetrack-helmet.vercel.app/?scene=city#video) · [Evaluation and training](docs/EVALUATION.md) · [Credits and licences](THIRD_PARTY.md)

[![The cover scan: a light beam moves down the rider and reveals him without his helmet](docs/screenshots/hero-scan.webp)](https://edgetrack-helmet.vercel.app/)

## Contents

- [Overview](#overview)
- [Quick start](#quick-start)
- [Using the website](#using-the-website)
- [Reading the results](#reading-the-results)
- [How detection works](#how-detection-works)
- [Measured results](#measured-results)
- [Limitations](#limitations)
- [Python tools and local API](#python-tools-and-local-api)
- [Project structure](#project-structure)
- [Tests](#tests)
- [Deployment](#deployment)
- [Troubleshooting](#troubleshooting)
- [Credits and licences](#credits-and-licences)

## Overview

| | |
| --- | --- |
| **Input** | JPEG, PNG or WebP photos, H.264 MP4 or WebM video, webcam or phone camera |
| **Output** | Labelled boxes, confidence scores, review flags, track numbers for video, JSON export |
| **Where it runs** | In the browser with ONNX Runtime Web (WebAssembly) in a Web Worker. No server or API key |
| **Models** | YOLO11s and YOLOv8n find heads. A fine-tuned YOLO26n classifier double-checks each photo result |
| **Photo accuracy** | 80.0% mAP50 and 83.6% F1 on 64 test images ([details](#measured-results)) |
| **Extras** | Python command line tool, local HTTP API, webcam viewer, training and evaluation scripts |

**Built with** React 19, Vite 7, Motion, Lenis, Three.js and ONNX Runtime Web for the site, and Python 3.12, ONNX Runtime, FastAPI and Ultralytics for the tools.

## Quick start

You need [Node.js](https://nodejs.org/) 22.12 or newer. The model files are included in the repository.

```sh
git clone https://github.com/VENOMDANGER2004/MotorBikeHelmet.git
cd MotorBikeHelmet
npm ci
npm run dev
```

Open the address that Vite prints, choose **Launch detector**, then **Run sample**. The first photo analysis downloads about 56 MB of model data plus the WebAssembly runtime. The landing page itself does not load the models.

Use a current version of Chrome, Edge, Firefox or Safari. The detector needs WebAssembly SIMD, Web Workers and OffscreenCanvas. Camera access needs `localhost` or HTTPS.

## Using the website

### Cover scan

The opening screen shows one rider with and without his helmet. A beam sweeps down the picture, the helmet dissolves into scan lines, and the rider's face appears underneath. The box and label follow. It then sweeps back up.

| Helmet | No helmet |
| --- | --- |
| ![Cover showing the rider in a full-face helmet](docs/screenshots/01-overview.jpg) | ![Cover showing the same rider without a helmet](docs/screenshots/15-no-helmet.jpg) |

Use **Helmet** and **No helmet** to run the scan yourself, or the pause button to stop the loop. It also stops when the cover is off screen. If your device is set to reduce motion, the picture switches instantly and never loops.

This is an illustration of the idea. The rider is AI-generated and the labels on the cover are not model output. For real predictions, use the detector or the road videos below.

### Photos

Choose **Run sample** for the two-rider example, or **Upload image** to check your own (up to 12 MB and 24 megapixels). You can also drop a file onto the button. **JSON** downloads the result.

For distant riders, tick **Scan small helmets** before choosing the photo. It adds four overlapping close-ups, which finds more heads but takes longer and can add false alarms.

![Two riders with predicted boxes and a review flag on the one without a helmet](docs/screenshots/02-results.jpg)

### Recorded video

Choose **Upload video** for your own clip. The browser checks three frames per second, then replays the video with the boxes in sync. Short clips with riders close to the camera work best. **Scan small helmets** runs five passes per sample and can take much longer than the clip itself.

**Analyze clip** and **No-helmet clip** open saved results at 30 frames per second, so they work even on devices that cannot run the models. You can play, seek, step one frame at a time and download **Video JSON**.

![Video replay with numbered tracks, frame controls and the results list](docs/screenshots/08-video.jpg)

When paused, a dashed box marks a position the tracker estimated between two detections. A warning appears when a single frame disagrees with the label for the whole track.

| Frame that disagrees with its track | No-helmet clip on a phone |
| --- | --- |
| ![A review warning beside the video](docs/screenshots/09-review.jpg) | <img src="docs/screenshots/14-mobile-city.jpg" alt="No-helmet predictions on a phone" width="260"> |

### Live camera

Choose **Use camera** and allow access. The live view runs one quick pass at a time and steadies the labels using recent frames. **Freeze & check** captures the current frame and runs the full photo check on it. The camera is released when you stop it, switch tabs or scroll away.

![Camera mode, shown with Chromium's simulated test camera](docs/screenshots/03-camera.jpg)

### Road video demos

Two real road clips can be watched with or without the predictions drawn on them. The switch keeps the same moment in the video, and no model download is needed.

| Scene | Length | With detections | Raw footage |
| --- | --- | --- | --- |
| [Riders without helmets](https://edgetrack-helmet.vercel.app/?scene=city#video) | 8 s, 240 frames | [MP4](https://edgetrack-helmet.vercel.app/city-detected.mp4) | [MP4](https://edgetrack-helmet.vercel.app/city-raw.mp4) |
| [Highway](https://edgetrack-helmet.vercel.app/#video) | 15 s, 450 frames | [MP4](https://edgetrack-helmet.vercel.app/traffic-detected.mp4) | [MP4](https://edgetrack-helmet.vercel.app/traffic-raw.mp4) |

[![City clip with orange no-helmet predictions](docs/screenshots/13-city.jpg)](https://edgetrack-helmet.vercel.app/?scene=city#video)

| Highway with detections | The same moment without them |
| --- | --- |
| ![Predicted boxes and track numbers on the highway](docs/screenshots/10-detections.jpg) | ![The same highway frame without boxes](docs/screenshots/11-raw.jpg) |

The highway clip was used to train the tracker and the city clip is one of the test videos, so treat both as demonstrations and not as proof of accuracy.

### 3D helmet

The **How it works** section pairs a short explanation of each step with an interactive Three.js helmet. Drag it, or select it and use the left and right arrow keys. The other buttons show the wireframe and reset the view.

| Solid | Wireframe |
| --- | --- |
| ![Solid 3D helmet](docs/screenshots/04-model.jpg) | ![Wireframe 3D helmet](docs/screenshots/05-wireframe.jpg) |

### On a phone

<img src="docs/screenshots/06-mobile.jpg" alt="Phone home screen" width="31%"> <img src="docs/screenshots/12-mobile-video.jpg" alt="Phone video demo" width="31%"> <img src="docs/screenshots/07-mobile-results.jpg" alt="Phone detector results" width="31%">

## Reading the results

| You see | It means |
| --- | --- |
| Green box, **Helmet** | The models think this head has a helmet |
| Orange box, **No helmet** | The models think this head does not have a helmet |
| Percentage | A model score. It is not the probability that the answer is right |
| **Review** | The evidence is weak or the models disagree. Check it yourself |
| `#3` (video) | The same head followed across frames. A rider can get a new number after a long gap |
| Dashed box (video) | An estimated position between two detections |

### JSON export

Boxes are `[left, top, right, bottom]` in pixels of the original image.

```json
{
  "width": 1536,
  "height": 1024,
  "ms": 5269,
  "detections": [
    { "box": [474.9, 166.7, 611.5, 323.1], "label": "Helmet", "confidence": 0.863, "review": false },
    { "box": [964.4, 268.5, 1055.3, 357.2], "label": "No helmet", "confidence": 0.389, "review": true }
  ]
}
```

The video export contains `width`, `height`, `model`, `samplesPerSecond`, `precomputed` and a list of `samples`. Each sample has a `time` in seconds and its `detections`. As well as the fields above, a video detection has:

| Field | Meaning |
| --- | --- |
| `track` | Track number |
| `label`, `trackLabel` | The label chosen for the whole track |
| `rawLabel`, `rawConfidence` | What the detector said for this frame alone. Empty for estimated positions |
| `interpolated` | `true` when the position was estimated |

## How detection works

```mermaid
flowchart LR
    P[Photo] --> R[Resize to 640 px]
    R --> A[YOLOv8n<br/>original + mirrored]
    R --> B[YOLO11s<br/>original + mirrored]
    A --> M[Match and merge boxes]
    B --> M
    M --> C[YOLO26n checks each head]
    C --> O[Label, score, review flag]
```

**Photos.** Both detectors look at the picture and at a mirrored copy, which gives four opinions on every head. Overlapping boxes are merged, YOLO11s counts four times as much as YOLOv8n, and heads seen in fewer views score lower. A YOLO26n classifier, fine-tuned here on 3,131 labelled crops, then checks each head. It can raise a review flag but cannot change a label, because letting it do so lowered the test score.

```mermaid
flowchart LR
    V[Video] --> S[3 frames per second]
    S --> D[YOLO11s<br/>full frame, optional close-ups]
    D --> T[Link heads across frames]
    T --> W[Vote on one label per track]
    W --> X[Smooth boxes, fill short gaps]
    X --> Y[Synchronized replay]
```

**Video.** YOLO11s finds heads in each sampled frame. A small link model, trained on two road clips, works with motion and overlap to follow each head. One label is chosen per track by a vote that favours confident frames, which stops the label flickering. If YOLO11s cannot start on a device, YOLOv8n takes over.

**Live camera.** One YOLO11s pass per frame, steadied with recent frames only.

[docs/EVALUATION.md](docs/EVALUATION.md) has the exact thresholds, the training process and the experiments that were rejected.

## Measured results

### Photos

64 test images with 187 labelled heads. Precision, recall and F1 use a score threshold of 0.20. mAP50 averages both classes at 50% box overlap.

| Detector | mAP50 | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| YOLOv8n | 58.4% | 73.8% | 64.7% | 68.9% |
| YOLO11s | 70.3% | 88.8% | 72.2% | 79.6% |
| **Two models, two views (default)** | 80.0% | 88.6% | 79.1% | **83.6%** |
| Default plus four close-ups | **80.9%** | 86.3% | **80.7%** | 83.4% |

By class, the default photo check reached an AP50 of 91.0% for helmets and 69.0% for no helmet. Bare heads are the harder case. The default model also reached 45.2% mAP75 and 44.4% mAP50–95.

### Video

Ten hand-labelled frames from two test clips, with 45 visible rider heads. A correct result needs the right label and at least 50% box overlap.

| Method | Heads found | Found and labelled correctly | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full frame only | 18/45 | 15/45 | 60.0% | 33.3% | 42.9% |
| Standard scan with tracking | 19/45 | 15/45 | 60.0% | 33.3% | 42.9% |
| **Detailed scan with tracking** | **28/45** | **24/45** | **66.7%** | **53.3%** | **59.3%** |

The detailed scan found 18 of the 37 heads without helmets, up from 9.

These are small tests, and some of the choices above were made after seeing the test results. Treat the numbers as a guide and not as an independent benchmark.

## Limitations

**Use EdgeTrack for visual review only. Never use its output alone for enforcement or safety decisions.**

- It misses riders, especially small, distant, blurred or partly hidden heads.
- It can mistake dark hair, caps or shadows for helmets, and pedestrians for riders.
- It is built for road photos and video. Studio-style portraits, like the one on the cover, can be missed or mislabelled.
- It cannot tell whether a helmet fits, is certified or is strapped on.
- It does not recognise people or read number plates.

## Python tools and local API

These are optional and separate from the website. Use Python 3.12.

```sh
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

| Task | Command |
| --- | --- |
| Check a photo | `python MotorBikeHelNoHelDetect.py public/street.webp` |
| Quick single pass | `python MotorBikeHelNoHelDetect.py public/street.webp --fast` |
| Add close-ups | `python MotorBikeHelNoHelDetect.py public/street.webp --detailed` |
| Measure speed | `python benchmarks.py -n 5` |
| Start the API | `python main.py` |

The webcam viewer also needs OpenCV (`python -m pip install opencv-python`). It checks single frames without tracking.

```sh
python RealtimeVisionSys.py                                 # webcam, press Q to close
python RealtimeVisionSys.py public/traffic.webm --headless  # print results for a file
```

### HTTP API

`python main.py` serves `http://127.0.0.1:9000`, with interactive documentation at `/docs`. Unlike the website, the API receives the file you send, so keep it on your own machine.

| Endpoint | Description |
| --- | --- |
| `GET /health` | Returns `{"status": "ok"}` |
| `POST /detect` | Multipart upload in a field named `file`. Add `?fast=true` or `?detailed=true`, but not both |

```sh
curl -F file=@public/street.webp http://127.0.0.1:9000/detect
```

```json
{
  "filename": "street.webp",
  "detections": [
    {
      "class": "helmet",
      "confidence": 0.865,
      "bbox": [475.2, 166.6, 612.1, 324.4],
      "support": 4,
      "review": false
    }
  ]
}
```

`support` is the number of views that agreed with the label. The API answers `413` for files over 12 MiB or 24 megapixels, and `422` for anything that is not a valid JPEG, PNG or WebP.

## Project structure

```text
index.html, vite.config.js      Site entry and build settings
vercel.json                     Hosting, security and cache headers
src/
  main.jsx, style.css           Page layout, navigation and theme
  detection.js                  Box decoding, merging and review rules
  inference.worker.js           Runs the ONNX models off the main thread
  tracks.js, videoTracks.js     Linking, voting and smoothing for video
  videoFrames.js                Frame reading and close-up regions
  components/
    RiderScan.jsx               Cover scan and its controls
    Detector.jsx                Photo, video and camera workspace
    VideoAnalysis.jsx           Video processing and replay
    VideoDemo.jsx               Road video player
    Helmet.jsx, helmetMesh.js   Interactive 3D helmet
public/
  models/                       YOLOv8n, YOLO11s and YOLO26n in ONNX format
  *.webp, *.mp4, *-tracks.json  Artwork, demo clips and saved results
MotorBikeHelNoHelDetect.py      Python detector and command line tool
main.py                         Local FastAPI service
RealtimeVisionSys.py            Webcam and video viewer
benchmarks.py                   Speed test
export_onix.py                  Rebuilds the ONNX models
evaluation/                     Training, scoring and demo rendering
tests/                          JavaScript, Python and browser tests
docs/                           Evaluation report, screenshots and licences
examples/phone_aura.py          Earlier Pygame experiment, not part of the detector
```

## Tests

```sh
npm test                                     # detection and tracking rules
npm run build                                # production build in dist/
npm run preview -- --port 4173 --strictPort  # serve the build
```

With the preview running, use a second terminal for the browser tests:

```sh
npx playwright install chromium              # only if Chromium is not installed
npm run test:browser
npm run test:mobile
```

The browser suite uses a simulated camera. It covers the cover scan, photo upload, real inference, camera capture, video playback and analysis, JSON downloads, the 3D helmet, navigation, reduced motion and screen widths from 320 to 1920 pixels. To use a browser you already have, set `CHROMIUM=/path/to/chrome`. `CAPTURE=1 npm run test:browser` also refreshes the screenshots.

For the Python tests:

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

`requirements-dev.txt` includes PyTorch and Ultralytics, which are large. They are only needed for training and model export.

## Deployment

[![Deploy with Vercel](https://vercel.com/button)](https://vercel.com/new/clone?repository-url=https%3A%2F%2Fgithub.com%2FVENOMDANGER2004%2FMotorBikeHelmet)

Import the repository into Vercel at its root. `vercel.json` already sets the build command, output folder and headers. No environment variables are needed. From a signed-in command line, use `npx vercel --prod`.

Any static host works. Run `npm run build` and upload `dist/`. Keep `models/` on the same domain as the page, and serve the site over HTTPS so the camera can be used.

## Troubleshooting

| Problem | What to do |
| --- | --- |
| "The model could not run" | Check your connection, reload, and try a current browser. Older phones may not have enough memory. The saved clips still work |
| The first photo is slow | The models are downloading and starting up. Later photos are faster |
| No heads found | Use a closer, brighter photo, or tick **Scan small helmets** |
| "Camera unavailable" | Allow camera access in the browser and open the site on HTTPS or `localhost` |
| The video could not be decoded | Convert it to H.264: `ffmpeg -i input.mov -c:v libx264 -pix_fmt yuv420p -an output.mp4` |
| Video analysis takes too long | Use a shorter clip and leave **Scan small helmets** off |
| The 3D helmet does not appear | Turn on WebGL or hardware acceleration in the browser |
| The cover scan does not move | Your device is set to reduce motion, or the loop is paused. The two buttons still work |

## Credits and licences

The two helmet detectors are based on published MIT-licensed checkpoints, and the training images come from a CC BY 4.0 dataset. [THIRD_PARTY.md](THIRD_PARTY.md) lists every model, dataset, video, font and code component with its licence and source.

Some parts have conditions. The image dropzone and the Ultralytics materials are AGPL-3.0, and the Magnet button is MIT with the Commons Clause. The repository does not have a single licence of its own, so check these terms before reusing the code or models, especially in a closed or commercial product.

Built by Vaibhav Sharma ([@VENOMDANGER2004](https://github.com/VENOMDANGER2004)).

# EdgeTrack · Motorcycle helmet detection

**Live website** · [edgetrack-helmet.vercel.app](https://edgetrack-helmet.vercel.app/)

Check a still photo, a recorded video or a live camera feed in the browser. EdgeTrack draws boxes around candidate heads, labels helmet use and flags uncertain results for manual review. The website runs inference in a Web Worker using ONNX Runtime Web. Images and video stay on the device.

[Deploy on Vercel](https://vercel.com/new/clone?repository-url=https%3A%2F%2Fgithub.com%2FVENOMDANGER2004%2FMotorBikeHelmet) · [Evaluation and training](docs/EVALUATION.md) · [Model and asset credits](THIRD_PARTY.md)

[![Open the EdgeTrack homepage](docs/screenshots/01-overview.jpg)](https://edgetrack-helmet.vercel.app/)

Choose **Watch demo** to play the road footage or **Launch detector** to analyze your own media. The cover illustration is separate from the model predictions.

## Continuous video demos

Choose a scene and press play. Both clips are real road footage. **Detections** shows the tracked predictions. **Raw video** removes the overlays at the same timestamp. Switch scenes to start the other clip from the beginning. No model download is needed to watch them.

| Scene | Length | Detections | Raw footage |
| --- | --- | --- | --- |
| [Riders without helmets](https://edgetrack-helmet.vercel.app/?scene=city#video) | 8 s · 240 frames | [Labeled MP4](https://edgetrack-helmet.vercel.app/city-detected.mp4) | [Raw MP4](https://edgetrack-helmet.vercel.app/city-raw.mp4) |
| [Highway](https://edgetrack-helmet.vercel.app/#video) | 15 s · 450 frames | [Labeled MP4](https://edgetrack-helmet.vercel.app/traffic-detected.mp4) | [Raw MP4](https://edgetrack-helmet.vercel.app/traffic-raw.mp4) |

[![City clip showing orange no-helmet predictions](docs/screenshots/13-city.jpg)](https://edgetrack-helmet.vercel.app/?scene=city#video)

| Highway detections | Same moment in the raw video |
| --- | --- |
| ![Predicted helmet boxes and track numbers](docs/screenshots/10-detections.jpg) | ![Unlabeled traffic](docs/screenshots/11-raw.jpg) |

Green means helmet and orange means no helmet. A number follows a head across frames. The labels summarize evidence across each track. A rider can receive a new number after a long gap. The highway scene comes from a tracker training clip. The city scene comes from one of the test videos. These rendered clips illustrate the model and are unsuitable as independent accuracy estimates. [Source and license](THIRD_PARTY.md#models-and-data).

## Try the detector

### Photos

Choose **Run sample** for the illustrated two-rider example. To check your own JPEG, PNG or WebP, select **Upload image** or drop a file on the button. The limit is 12 MiB and 24 megapixels. The percentage is a model score. A **Review** tag means weak evidence, disagreement or missing support across views. Download **JSON** for the original image dimensions, pixel boxes, labels, scores and review flags.

For distant riders, check **Scan small helmets** before selecting a photo. Four overlapping close-ups can reveal extra heads. This takes more time and can also add false alarms.

![Two model-predicted boxes with a review flag on the unhelmeted rider](docs/screenshots/02-results.jpg)

### Recorded video

**Analyze clip** and **No-helmet clip** open saved 30 fps results, including on devices unable to run the models. Press play, seek, step through a frame, or download **Video JSON**. When paused, dashed boxes indicate an estimated position between detections. A review warning identifies disagreement with the original frame.

![Saved track results, frame controls and JSON export](docs/screenshots/08-video.jpg)

| Review a disagreement | Inspect a city frame on mobile |
| --- | --- |
| ![A frame disagrees with the track label](docs/screenshots/09-review.jpg) | <img src="docs/screenshots/14-mobile-city.jpg" alt="No-helmet predictions in mobile analysis" width="260"> |

Choose **Upload video** for new footage. The browser analyzes three samples per second locally and replays the actual video with synchronized boxes. For distant riders, enable **Scan small helmets** before uploading. It runs five passes per sample and may take much longer than the clip duration. Upload a short H.264 MP4 or a browser-compatible WebM. Use **Retry** if a model download fails. YOLOv8n is the fallback if YOLO11s cannot run. Exports include the detector, timestamps, source dimensions, track labels, raw frame labels, scores, review flags and interpolated positions.

### Camera

Choose **Use camera** and allow video access. The live view runs one pass at a time and stabilizes boxes and labels with recent observations. **Freeze & check** stops the camera and sends the selected frame through the full still-image pipeline. **Stop camera**, hiding the tab or leaving the detector section releases the stream.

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

The original API expected a missing general-purpose YOLOv10 export. Its object classes did not distinguish helmet use. The repository now includes three ready-to-run ONNX files, a learned video tracker and tools for comparing temporal classification approaches.

- **Photos** use YOLO11s and YOLOv8n on both the original and mirrored frame. The pipeline merges boxes, weights class evidence and discounts detections supported by fewer views.
- **Review** uses a YOLO26n classifier fine-tuned on 3,131 labeled crops. It flags disagreements. Allowing the classifier to change labels reduced test mAP50 in our experiment.
- **Video files** use YOLO11s and a logistic link model trained on consecutive detections from two clips. Track association combines this model with motion and overlap. Recorded video uses a confidence-weighted vote across the track. Live camera predictions use only recent evidence.

### Measured results

| Detector | mAP50 | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| YOLOv8n | 58.4% | 73.8% | 64.7% | 68.9% |
| YOLO11s | 70.3% | 88.8% | 72.2% | 79.6% |
| Two models, two views | 80.0% | 88.6% | 79.1% | **83.6%** |
| Two views plus four close-ups | **80.9%** | 86.3% | **80.7%** | 83.4% |

The photo comparison used 64 test images with 187 annotated heads. Precision, recall and F1 use a score threshold of 0.20. mAP50 averages both classes at an overlap threshold of 0.50. The test comparison informed the choice to keep the classifier advisory. There is no independent production benchmark.

The two-view photo model also achieved 45.2% mAP75 and 44.4% mAP50–95. The optional close-ups reached 45.4% and 44.6% respectively. At the default score threshold, they added three correct detections and five false alarms.

**Video evaluation includes missed heads.** Across ten manually annotated frames from two test clips, there were 45 visible rider heads. A class-aware match needs the correct label and at least 50% box overlap.

| Video method | Heads located | Located and labeled correctly | Class-aware precision | Class-aware recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original full frame | 18/45 | 15/45 | 60.0% | 33.3% | 42.9% |
| Standard scan and tracking | 19/45 | 15/45 | 60.0% | 33.3% | 42.9% |
| Detailed scan and tracking | 28/45 | 24/45 | 66.7% | 53.3% | 59.3% |

The detailed scan found 18 of 37 heads without helmets, up from 9. Both methods correctly detected 6 of 8 helmets. This is a small visual audit. In both demos, class changes between matched adjacent boxes fell to zero, but a track can still be wrong or disappear. [Reproduce the evaluation and examine the limitations](docs/EVALUATION.md).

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
npm run test:mobile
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
python MotorBikeHelNoHelDetect.py public/street.webp --detailed
python benchmarks.py -n 5
python main.py
```

In another terminal, run `curl -F file=@public/street.webp http://127.0.0.1:9000/detect`. Append `?fast=true` for a single detector pass or `?detailed=true` to add the four close-ups. The server rejects oversized or invalid images. Requests to this API send the selected file to the server.

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
python RealtimeVisionSys.py public/traffic.webm --headless
python RealtimeVisionSys.py  # webcam with a local display
```

[Rebuild the demos and their frame data](docs/EVALUATION.md#rebuild-the-demos) with FFmpeg, Node and the development dependencies.

The OpenCV viewer runs single-frame detection. Browser video mode adds tracking and replay. The original Pygame phone-screen experiment is preserved separately in [examples/phone_aura.py](examples/phone_aura.py) and needs pygame and OpenCV.

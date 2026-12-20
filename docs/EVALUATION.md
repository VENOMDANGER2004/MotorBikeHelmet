# Training and evaluation

Use the project root, Python 3.12 and the packages in `requirements-dev.txt`. All benchmark results below use the included ONNX files and CPU inference. The browser and Python implementations use the same rules. Canvas and Pillow interpolation can produce different scores.

## Photos

[The pinned COCO dataset](https://huggingface.co/datasets/shravya11/bike-helmet-dataset/tree/a0b9f0348d2d4d93d1022783adfd4c74200a2fa5) contains 1,185 training images, 127 validation images and 64 test images. The source filename prefixes before `.rf.` do not overlap between splits. Training includes augmentations. The original training sets of the two third-party detectors may overlap with these photos. No independent audit of that overlap is available.

1. Resize to 640 × 640 with aspect-preserving padding. Run both detectors on the original and horizontally flipped tensors, then undo the flip.
2. Discard scores below 0.08 and suppress overlapping proposals within each view at IoU 0.48. Keep at most 100 boxes per view.
3. Match each candidate against the strongest member of each cluster at IoU ≥ 0.42. Each view contributes at most once. Average coordinates using score weights. YOLO11s gets four times the class weight of YOLOv8n. Multiply the weighted mean score by `0.15 + 0.85 × fraction of possible weight present`.
4. Keep a box at 0.20 or above. Flag a score below 0.50, a label supported by at most half the possible views, or disagreement with the YOLO26n crop classifier.

The test split contains 124 helmet and 63 no-helmet annotations. At 0.20 the combined model returned 148 true positives, 19 false positives and 39 misses. AP50 was 91.0% for helmet and 69.0% for no helmet. The latter class is the more difficult one. The evaluator matches detections by class, descending score and one-to-one IoU ≥ 0.50. It computes interpolated precision at 101 recall levels down to the proposal score floor.

We compared weights, missing-view penalties and confidence thresholds on validation images. An experimental YOLO26 rescoring rule increased validation mAP50 from 73.4% to 74.8%, but reduced test mAP50 from 80.0% to 79.1%. We retained the original labels and used the classifier for review only. Because that decision used the test comparison, treat these results as exploratory. Larger independent footage is needed for a deployment estimate.

### Optional close-ups

The detailed scan adds four YOLO11s crops. Each spans 60% of the width and height. The strongest matching crop at IoU ≥ 0.35 can raise a score by a quarter of the difference when both labels agree. A conflict triggers review. New heads receive one quarter of the crop score and a review flag. Apply the 0.20 display threshold after this merge.

We compared new-head multipliers of 0.25, 0.35, 0.45 and 0.55 with matching-crop weights of 0.25, 0.50 and 0.75 on validation. With both set to 0.25, validation mAP50 rose from 73.39% to 73.74%. Test mAP50 rose from 80.02% to 80.87%. At the display threshold we counted 151 true positives, 24 false positives and 36 misses. The extra computation and lower precision make this an opt-in setting.

The report also measures mAP75 and the mean over ten IoU thresholds from 0.50 through 0.95 in steps of 0.05. It uses the same one-to-one matcher and score floor at every threshold. These are project metrics using the annotations as supplied, without COCO crowd handling or area strata.

[Validation output](photo-validation.txt) · [Test output](photo-test.txt)

```sh
python evaluation/fetch.py ../helmet-data
for split in valid test; do
  python -m evaluation.cache "../helmet-data/$split"
  python -m evaluation.cache_tiles "../helmet-data/$split"
  python -m evaluation.report "../helmet-data/$split"
done
```

### Rebuild the weights

These commands overwrite the ONNX exports. Use the pinned checkpoints. The exporter verifies each SHA-256 digest and only permits the expected PyTorch modules. The two detector exports shipped here used Ultralytics 8.3.222. The newer 8.4.245 package supports YOLO26 training and was also checked for detector export. Graph serialization and numeric outputs may vary by package, CPU and device.

```sh
curl -fL 'https://huggingface.co/iam-tsr/yolov8n-helmet-detection/resolve/59b68b03b60314badb0c19ebcc3b95baa8241cf8/best.pt' -o ../8n.pt
curl -fL 'https://huggingface.co/nnsohamnn/helmet-detection-yolo11/resolve/ce801e79e1642cfdab8b03ce5f02f639cc720fd6/yolov11s%2880%20epochs%29.pt' -o ../11s.pt
python export_onix.py ../8n.pt
python export_onix.py ../11s.pt
curl -fL 'https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-cls.pt' -o ../26n.pt
python evaluation/fetch.py ../helmet-data train valid
python -m evaluation.train ../helmet-data ../26n.pt
```

The verifier starts from YOLO26n-cls. It retains the first six blocks, updates the deeper layers and replaces the final head with a two-class classifier. Each side of a head box gains 22% context, clipped to the image. The 96 × 96 crops use horizontal flips and brightness augmentation. Seven epochs used AdamW, batch size 48 and seed 42. The selected epoch was 4, with 77.6% balanced accuracy on 300 validation crops. This number measures classification on annotated crops only.

## Video

Four 30 fps road clips came from [tharunravilla's Helmet Detection Videos](https://www.kaggle.com/datasets/tharunravilla/helmet-detection-videos). Six unrelated construction clips were excluded. A fixed crop of each 4K clip keeps heads large enough to examine. The site processes the frame you provide, so the evaluation applies most closely to similar lane crops.

### How many riders did the detector find?

The [road annotations](../evaluation/road_labels.json) mark visible rider heads on the raw test crops at 1, 3, 5, 7 and 9 seconds in clips 1 and 2. Each frame is scored separately, so a person may appear more than once. There are 8 helmet and 37 no-helmet annotations. Ambiguous heads are marked separately. They contribute no targets and absorb unmatched detections with IoU ≥ 0.50.

We match boxes in descending score order with one target per prediction and one prediction per target. A location match requires IoU ≥ 0.50. A class-aware match additionally requires the right label. A wrong label counts as both a false positive and a missed target. All three methods use the same frames and targets. The tracked methods process the entire crop sequence at three samples per second before scoring the selected frames, including any positions filled by interpolation.

| Method | Locations found | Correct class and box | False positives | Misses | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLO11s single pass at 0.20 | 18 | 15 | 10 | 30 | 42.9% |
| Standard upload with tracking | 19 | 15 | 10 | 30 | 42.9% |
| Detailed upload with tracking | 28 | 24 | 12 | 21 | 59.3% |

The detailed scan located and labeled 18 of 37 unhelmeted heads and 6 of 8 helmeted heads. [View results by class](road-results.txt). This small, manually labeled set has no independent second review. These clips have been inspected during development. Expect results to change with camera angle, motion, lighting, subject size and traffic density.

### Tracking and playback

The [recorded video tracker](../src/videoTracks.js) merges overlapping views and uses a motion estimate, the learned association score and box overlap to link observations. It rejects weak isolated detections. A vote weighted by squared confidence selects one class per track. A local linear fit smooths the box coordinates. Short gaps get estimated positions only when the head is found again. The maximum gap between observations is 0.4 seconds at 30 fps and two sample intervals at 3 Hz. Paused playback shows dashed boxes during those gaps. A live camera uses recent evidence because future frames are unavailable.

The JSON export includes `label` and `trackLabel` for the displayed class, `rawLabel` for the frame-level prediction, and `interpolated` for estimated positions. The track score is the sum of confidences supporting the winning class divided by the number of observations. It is uncalibrated. Track voting can preserve a wrong label or hide a real change.

To measure flicker independently of track numbers, we greedily match adjacent boxes at IoU ≥ 0.25, one-to-one across both classes. Unmatched endpoints include arrivals and departures. Estimated positions count toward these results. The baseline uses full-frame YOLO11s at 0.20 on the same raw MP4.

| Demo | Label changes before → after | Unmatched endpoints before → after | Interpolated boxes |
| --- | ---: | ---: | ---: |
| Highway | 93 → 0 | 11.50% → 0.92% | 581 / 2,674 |
| City | 37 → 0 | 13.93% → 2.08% | 309 / 1,085 |

These [continuity measurements](continuity.txt) describe the two rendered demos. They cannot establish whether a label is correct, whether all riders were found or whether other videos will play without flicker.

### Original link training experiment

| Clip | Split | First four digits of file ID | Samples at 3 Hz | Reviewed heads | Correct helmet labels |
| --- | --- | --- | ---: | ---: | ---: |
| 0 | Train | 1305 | 61 | 71 | 67 |
| 3 | Train | 1326 | 62 | 199 | 190 |
| 1 | Test | 1310 | 32 | 31 | 31 |
| 2 | Test | 1314 | 61 | 94 | 67 |

We used YOLO11s predictions and visually grouped the same heads across consecutive samples. The checked-in [track annotations](../evaluation/tracks.py) cover 395 of 440 proposals. They exclude unclear or duplicate proposals, partial heads and background. The video training fits the cross-frame association model. The detector weights are fixed. Positive examples link the same head, negative examples link different heads. Features are normalized displacement, width and height changes, and change in helmet score. Regularized logistic regression used 901 training pairs, 199 positive. Matching is greedy, one-to-one and restricted to consecutive samples. Changes in label on a linked track trigger review.

On the two test clips, 86 of 89 proposed links were correct among 86 annotated links. The resulting 96.6% precision and 100% recall are conditional on the reviewed detections. Helmet labels were correct on 98 of 125 reviewed detections (78.4%). Missing detections are outside that denominator. The clips have strongly different class distributions, and the annotations have not been independently reviewed. These small-sample results do not establish whole-video detection accuracy.

### Earlier helmet classification experiment

A separate bias-free linear model trains on helmet labels for contiguous windows of the two training videos. Its two inputs are the signed YOLO11s confidence on the current frame and the mean signed confidence of up to three prior observations of that head. Helmet is positive. Both classes receive equal total loss weight in a regularized least-squares fit. The training set had only 4 no-helmet windows versus 195 helmet windows. This imbalance limits generalization.

Testing used the learned linker on **all** proposals in clips 1 and 2. On the 125 reviewed heads, the cross-frame classifier got 94 labels right (75.2%), compared with 98 (78.4%) for individual frames. These figures describe the earlier classifier experiment. The current tracker keeps the learned link score and uses the track vote described above for recorded clips.

[Temporal classifier output](video-labels.txt) · [Video results](video-test.txt) · [Cached proposals](../evaluation/proposals)

```sh
# Retrain the link model and run both clip-level tests from the cached proposals
python -m evaluation.tracks
python -m evaluation.temporal

# To regenerate proposals, extract the four original MP4 files into one directory
python -m evaluation.video ../traffic-clips ../traffic-proposals
```

The collector sorts filenames, samples every tenth source frame and writes numbered contact sheets. Match their indices to the annotation arrays before replacing the cache. A decoder or model change can reorder proposals. The 3.3-second WebM from clip 1 is an upload test fixture.

## Rebuild the demos

Use Node 22.12+ and FFmpeg with libx264. Both raw MP4s are included. For the road audit, put the four original 4K road MP4s in `../traffic-clips` with their source names. To rebuild just the demos, omit `--clips ../traffic-clips`, skip clips 1 and 2 in the loop and omit the final command. These commands replace the labeled MP4s, posters and compact replay data in `public`.

```sh
python -m evaluation.video_views ../steady --clips ../traffic-clips
python -m evaluation.fine_views ../steady
for clip in fine city 1 2; do
  node evaluation/replay.mjs ../steady "$clip"
done
python -m evaluation.render_demo ../steady fine
python -m evaluation.render_demo ../steady city
python -m evaluation.continuity ../steady
python -m evaluation.road_report ../steady
```

Both demos check every frame at 30 fps and four overlapping crops every third frame. Highway adds nine smaller crops every fifth frame. Both use a fixed-camera filter for weak, nearly stationary tracks. Uploads omit that filter to accommodate stationary riders. The highway demo uses clip 3 from link training and the city demo uses a different crop of test clip 2. See [source excerpts](../THIRD_PARTY.md#models-and-data).

## Performance

On this two-CPU environment, five warm runs of `python benchmarks.py -n 5` gave median inference times of 271 ms for one pass and 661 ms for the full photo pipeline. These numbers exclude model loading. Browser cold-start time includes model downloads and WebAssembly compilation and can be several seconds. The app loads no detector until analysis begins. No physical-camera performance has been measured.

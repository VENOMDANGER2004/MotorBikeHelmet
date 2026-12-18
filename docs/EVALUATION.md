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

[Validation output](photo-validation.txt) · [Test output](photo-test.txt)

```sh
python evaluation/fetch.py ../helmet-data
for split in valid test; do
  python -m evaluation.cache "../helmet-data/$split"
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

| Clip | Split | First four digits of file ID | Samples at 3 Hz | Reviewed heads | Correct helmet labels |
| --- | --- | --- | ---: | ---: | ---: |
| 0 | Train | 1305 | 61 | 71 | 67 |
| 3 | Train | 1326 | 62 | 199 | 190 |
| 1 | Test | 1310 | 32 | 31 | 31 |
| 2 | Test | 1314 | 61 | 94 | 67 |

We used YOLO11s predictions and visually grouped the same heads across consecutive samples. The checked-in [track annotations](../evaluation/tracks.py) cover 395 of 440 proposals. They exclude unclear or duplicate proposals, partial heads and background. The video training fits the cross-frame association model. The detector weights are fixed. Positive examples link the same head, negative examples link different heads. Features are normalized displacement, width and height changes, and change in helmet score. Regularized logistic regression used 901 training pairs, 199 positive. Matching is greedy, one-to-one and restricted to consecutive samples. Changes in label on a linked track trigger review.

On the two test clips, 86 of 89 proposed links were correct among 86 annotated links. The resulting 96.6% precision and 100% recall are conditional on the reviewed detections. Helmet labels were correct on 98 of 125 reviewed detections (78.4%). Missing detections are outside that denominator. The clips have strongly different class distributions, and the annotations have not been independently reviewed. These small-sample results do not establish whole-video detection accuracy.

### Helmet classification across frames

A separate bias-free linear model trains on helmet labels for contiguous windows of the two training videos. Its two inputs are the signed YOLO11s confidence on the current frame and the mean signed confidence of up to three prior observations of that head. Helmet is positive. Both classes receive equal total loss weight in a regularized least-squares fit. The training set had only 4 no-helmet windows versus 195 helmet windows. This imbalance limits generalization.

Testing used the learned linker on **all** proposals in clips 1 and 2. On the 125 reviewed heads, the cross-frame classifier got 94 labels right (75.2%), compared with 98 (78.4%) for individual frames. EdgeTrack shows a warning on disagreements and retains the single-frame label. Video JSON includes both `label` and `trackLabel`. Links and label accuracy describe different tasks.

[Temporal classifier output](video-labels.txt) · [Video results](video-test.txt) · [Cached proposals](../evaluation/proposals)

```sh
# Retrain the link model and run both clip-level tests from the cached proposals
python -m evaluation.tracks
python -m evaluation.temporal

# To regenerate proposals, extract the four original MP4 files into one directory
python -m evaluation.video ../traffic-clips ../traffic-proposals
```

The collector sorts filenames, samples every tenth source frame and writes numbered contact sheets. Match their indices to the annotation arrays before replacing the cache. A decoder or model change can reorder proposals. The browser sample is a 3.3-second crop from test clip 1. Its compression and starting offset differ from the benchmark frames.

## Performance

On this two-CPU environment, five warm runs of `python benchmarks.py -n 5` gave median inference times of 271 ms for one pass and 661 ms for the full photo pipeline. These numbers exclude model loading. Browser cold-start time includes model downloads and WebAssembly compilation and can be several seconds. The app loads no detector until analysis begins. No physical-camera performance has been measured.

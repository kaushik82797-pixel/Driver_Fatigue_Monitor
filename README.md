# Driver Fatigue & Distraction Safety Monitor

A college prototype combining facial landmark telemetry with a learned State Farm driver behavior classifier. Existing webcam monitoring, fatigue/yawn heuristics, head pose, phone detection, API, and React dashboard remain integrated.

> This is an educational prototype, not a certified automotive safety system. State Farm images are staged driver/cabin views; live webcam framing, lighting, and driver position may differ substantially.

## Dataset

Place the college-provided Kaggle dataset in this layout (dataset contents remain local and git-ignored):

```text
datasets/
  driver_imgs_list.csv
  sample_submission.csv
  imgs/
    train/c0/ ... train/c9/
    test/                   # never used by training or validation
```

`driver_imgs_list.csv` must contain `subject`, `classname`, and `img` fields. Validation matches every CSV row to `datasets/imgs/train/<classname>/<img>` and rejects unlabeled extra train images. The split assigns whole subjects to train or validation, uses seed 42 by default, and confirms each class appears in both partitions.

Classes: c0 Safe driving; c1 Texting right; c2 Talking on phone right; c3 Texting left; c4 Talking on phone left; c5 Operating radio; c6 Drinking; c7 Reaching behind; c8 Hair and makeup; c9 Talking to passenger.

## Installation (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r backend/requirements.txt
python -m pip install tensorflow==2.21.0 pandas scikit-learn matplotlib pytest
npm --prefix frontend install
```

TensorFlow runs on CPU if no compatible GPU is present. For first-time ImageNet weights, TensorFlow/Keras must be able to download the official MobileNetV2 weights. If that download fails, training stops with an explicit error; retry with network/cache access, or use `--weights none` (random initialization, generally slower and lower quality). No pretrained weights are silently substituted.

## Validate and train

```powershell
python training/validate_and_prep.py
python training/train_model.py --epochs 20 --batch-size 8
```

The default model is MobileNetV2 with 224×224 input, ImageNet initialization, a 10-class softmax head, MobileNetV2 preprocessing, and training-only augmentation. The default augmentation applies mild flips, brightness/contrast changes, and small crop/rotation variation. Capped inverse-frequency class weights are computed only from the training drivers; use `--class-weights none` to compare without weighting. This is justified by the low recall on texting-right and talking-to-passenger in the saved baseline despite fairly similar validation supports.

Training saves the best checkpoint by validation loss and the matching deployment model in `models/`, JSON epoch history and accuracy/loss plots under `training/outputs/`. Early stopping and learning-rate reduction monitor validation loss. The default validation drivers are fixed to the baseline fold (`p021,p035,p056,p061,p081`) for a fair comparison; explicitly override with `--validation-subjects` only when intentionally changing the evaluation fold. Training subjects are disjoint from validation subjects. Use `--fine-tune-layers 30 --fine-tune-epochs 5 --fine-tune-learning-rate 1e-5` to run an optional second low-rate fine-tuning stage with BatchNorm layers frozen. Leave `--fine-tune-layers 0` to run only the classifier-head stage. Use `--max-train-images 1000 --epochs 1` for a reduced smoke run; use `--batch-size 4` on constrained CPU memory. Full CPU training over 22,424 images may take many hours; no runtime or accuracy is promised.

## Evaluation

```powershell
python training/evaluate_model.py
```

This reports accuracy, macro precision/recall/F1, a per-class report, and confusion matrix on the held-out driver-wise validation split only. It writes `training/outputs/validation_metrics.json` and `training/outputs/confusion_matrix.png`. It does not evaluate or read Kaggle test labels/images and does not claim Kaggle test-set results.

## Run the application

Start the FastAPI API (from repository root):

```powershell
python -m uvicorn backend.main:app --reload
```

Start the existing React dashboard in another terminal:

```powershell
cd frontend
npm run dev
```

The monitor uses the existing MediaPipe face landmarker asset at `models/face_landmarker.task`; existing phone detection needs its YOLO weights. The distraction classifier loads `models/driver_distraction_mobilenetv2.keras` lazily when monitoring begins. Until training produces that file, telemetry reports `MODEL_UNAVAILABLE` with the exact reason, while other monitoring continues. The classifier uses the full camera frame (not a face crop) every five frames to limit CPU cost. Status is returned in `/api/monitor/status` under `distraction` and `distraction_model` and shown on the dashboard.

## Model storage and limitations

Model weights and dataset files are excluded from Git. The live classifier predicts one State Farm category for the whole image; it is not a general-purpose detector, cannot localize hands/objects, and should be treated as a prototype signal alongside phone detection, head pose, EAR, and MAR. A low-confidence prediction is labeled `LOW_CONFIDENCE`; no prediction is made when the model file is missing. Performance may shift on webcam data due to domain and camera-placement differences.

## Tests

```powershell
python -m pytest
```

The tests cover existing vision/API behavior plus dataset consistency and split, class mapping, preprocessing, model absence, cadence, and prediction output. TensorFlow and other optional packages are needed for training; basic API/classifier startup reports missing model weights gracefully.

### Training run performed in this workspace

The training and evaluation pipeline was exercised on a seeded 40-image train sample and 40-image validation sample using ImageNet-pretrained MobileNetV2, batch size 8, and one epoch. It successfully saved the checkpoint, deployment model, training history, learning curves, and a validation smoke report. The observed 15% accuracy on this tiny validation sample is a pipeline smoke result only, not a performance claim. Full training on all 22,424 images and full-fold evaluation were not completed in this CPU-only Windows session; rerun the commands above without `--max-train-images` / `--max-validation-images` to produce project results.

## Improving the baseline classifier

Saved baseline validation is 69.28% accuracy and 67.80% macro F1 on drivers p021, p035, p056, p061, and p081. The strongest reported confusions include texting right as drinking, talking to passenger as safe driving/reaching behind, and drinking as phone use. Training history shows train accuracy near 94% versus validation accuracy near 69%, consistent with overfitting. The enhanced pipeline defaults to mild geometric/photometric augmentation, capped inverse-frequency class weights computed from training drivers only, validation-loss checkpointing, and the unchanged baseline validation-driver fold. Optional fine-tuning unfreezes top MobileNetV2 layers with BatchNorm frozen.

Start the next full training run (no reduced-data flags):

```powershell
python training/train_model.py --epochs 20 --batch-size 8 --class-weights balanced --augmentation balanced --fine-tune-layers 30 --fine-tune-epochs 5 --fine-tune-learning-rate 1e-5
```

This uses the fixed driver-wise fold. Then evaluate that fold with `python training/evaluate_model.py --batch-size 8`. Compare the resulting `validation_metrics.json` with the saved baseline; do not infer improvement from training accuracy or smoke runs.
## YOLOv8 phone detection

Phone detection uses the official Ultralytics YOLOv8n COCO checkpoint (`models/yolov8n.pt`, cell phone class 67). Normal backend startup does not download weights. If the file is missing, obtain it explicitly from the repository root:

```powershell
python scripts/download_yolov8n.py
```

The script delegates the official named pretrained asset download to Ultralytics, then places it at `models/yolov8n.pt`. The model file is ignored by Git. Install `backend/requirements.txt` first. Start the FastAPI API and React app using the commands under “Run the application” above.

When monitoring starts, YOLO is loaded lazily in a dedicated, single background thread. A one-frame queue replaces stale frames; confidence threshold and inference interval come from `POST /api/monitor/start` (`phone_confidence_threshold`, `phone_detection_cadence`). Phone detection is enabled by default and uses CPU. An optional CUDA device can be selected by passing `phone_device: "0"`; CPU-only use remains the default. `phone_detection_enabled: false` disables this path.

`GET /api/monitor/status` returns `phone_model` (enabled/available/status/path/threshold/interval/device/error) and `phone` (status/confidence/boxes/last detection and inference timestamps). A phone detection is labeled `PHONE_DETECTED`; a rising-edge `phone_alert_event` is emitted once for the continuous detection, while `phone_alert` stays active as long as the latest inference detects the object. The optional `proximity_hint` is only a geometric hint and is not evidence of phone use. YOLO errors and missing weights are reported separately while MediaPipe and MobileNetV2 monitoring continue.

No real webcam phone-detection performance claim is made by this project. Verify with a camera and representative scenes before relying on the signal; the COCO phone class may miss small, occluded, or unusual phones.

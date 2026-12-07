# AI Classification Model To Read Sign Language - Using RNN, MP, openCV, and TF
Estimate hand pose using MediaPipe (Python version).<br> This is a sample 
program that recognizes hand signs gestures and finger gestures with a simple MLP using the detected key points. 

### NOTE:<br>
This product was made specifically for **research purposes**. The main objective of the researchers was to percieve if there's a significant difference into different test cases in using different methods such as CNN and RNN's. Furthermore, the researchers sought to attain the knowledge if an AI computer vision model is effective for receding the conflicts within the means of communication regarding hearing impaired individuals (PWD) and normal hearing individuals.

All of the authors and study references are duly credited for helping to the acomplishment of this study.

Consult "[AI Classification Model to Read Sign Language - Using RNN's, MP, openCV, and TF](https://github.com/carlossuela576/AI-Classification-Model-to-Read-Sign-Language---Using-RNN-mediapipe-openCV-and-Tensorflow/blob/main/AI%20Classification%20Model%20to%20Read%20Sign%20Language%20-%20Using%20RNN's%2C%20MP%2C%20openCV%2C%20and%20TF.pdf)", the main paper for this study.

***
## Architecture

Work is split across three places that share one Python package (`signlang`, in this repo):

```
 Local PC (webcam, OpenCV)        Google Drive (shared storage)        Google Colab (GPU)
 ┌────────────────────────┐       ┌───────────────────────────┐       ┌──────────────────────────┐
 │ Data collection        │──────▶│ raw/<dataset>/*.csv       │──────▶│ Prep & split (by signer, │
 │  app.py logging        │       │  one CSV per session      │       │ augment)                 │
 ├────────────────────────┤       ├───────────────────────────┤       │            ▼             │
 │ Live inference         │◀──────│ models/<name>/v<ts>/      │◀──────│ Train on GPU (MLP+LSTM)  │
 │  app.py + TFLite       │       │  versioned .tflite        │       │            ▼             │
 └────────────────────────┘       ├───────────────────────────┤       │ Evaluate, export TFLite  │
                                  │ experiments/<name>.jsonl  │◀──────│  + report                │
                                  └───────────────────────────┘       └──────────────────────────┘
                    GitHub repo: shared Python package `signlang` (preprocessing, models)
```

### Repository layout
```
app.py                       local webcam app (collection + live inference)
notebooks/train_colab.ipynb  thin Colab driver for the whole training pipeline
src/signlang/
  config.py                  constants, Drive layout (DrivePaths), TrainConfig
  preprocessing.py           landmark / trajectory features (single source of truth)
  data/                      SessionLogger, load_dataset, split_dataset (by signer), augment
  models/                    Keras builders (MLP, LSTM) and TFLite inference wrappers
  training/                  fit/run_training pipeline, evaluation (confusion matrix, report)
  export/tflite.py           quantised TFLite export + Keras-vs-TFLite agreement check
  registry.py                versioned model registry with a LATEST pointer
  experiments.py             append-only run log (config, metrics, git SHA, data files)
  vision/                    OpenCV drawing + FPS helpers (local only)
data/legacy/                 original keypoint.csv / point_history.csv (treated as signer "legacy")
models/bundled/              original .tflite models + labels (offline fallback for app.py)
tests/                       pytest suite
```

### Drive folder layout
Create a folder (e.g. `MyDrive/signlang`):
```
signlang/
  raw/keypoint/        signer_<id>_<UTC>.csv (+ .json metadata)
  raw/point_history/   signer_<id>_<UTC>.csv
  models/<name>/v<UTC>/{model.tflite, labels.csv, config.json, metrics.json}   and  models/<name>/LATEST
  experiments/<name>.jsonl
```

## Setup

**Local PC** (Python 3.9+):
```bash
pip install -e ".[local]"
```
`app.py` uses the legacy `mediapipe.solutions` API, which newer MediaPipe releases removed, so `.[local]` pins `mediapipe<0.10.30` (use Python 3.12 or older for it). Install [Google Drive for Desktop](https://www.google.com/drive/download/) so the Drive folder is available as a local path.

**Colab:** open `notebooks/train_colab.ipynb`, choose a GPU runtime and run all cells. It mounts Drive, clones this repo, installs the package and runs the pipeline.

**Tests / development:**
```bash
pip install -e ".[dev]"
pytest
```

## Workflow

### 1. Collect data (Local PC)
```bash
python app.py --drive-root "<synced Drive>/signlang" --signer-id alice
```
Press `k` for key point logging or `h` for point-history logging, then `0`-`9` to save a sample of that class; `n` leaves logging mode; `ESC` quits. Each run writes its own CSV per dataset under `raw/`, tagged with the signer id, so training can split by signer. Row format is unchanged: class id, then features.

### 2. Train (Colab)
Run the notebook. It loads all session CSVs (plus the legacy data), splits so that signers do not overlap between train and test (set `HOLDOUT_SIGNERS` to pick the test signers; with only one signer it falls back to a stratified random split and warns), augments the training set, trains the MLP and LSTM models, evaluates, exports TFLite and publishes each model to `models/` with a metrics report. To change the number of classes, update the label CSV so that the label count matches the class ids in the data.

### 3. Run (Local PC)
```bash
python app.py --drive-root "<synced Drive>/signlang" --signer-id alice
python app.py --bundled-only                                   # original models, no Drive
python app.py --drive-root ... --point-history-model point_history_lstm
```
`app.py` loads `models/<name>/LATEST` (or `--model-version v...`) and falls back to the bundled models when nothing is published. Options: `--device`, `--width`, `--height`, `--use_static_image_mode`, `--min_detection_confidence` (default 0.7), `--min_tracking_confidence` (default 0.5).

## Models
* **Hand sign (keypoint) MLP**: 42 normalised landmark values -> Dropout/Dense(20)/Dropout/Dense(10)/softmax.
* **Finger gesture (point history)**: 16 fingertip positions, either an MLP or an LSTM. The LSTM is built unrolled over its fixed 16 steps so the exported TFLite model uses only built-in ops and runs in the standard interpreter.

Differences from the original notebooks: training data is augmented (rotation, scale, jitter) and best weights are restored by early stopping. The previous `.hdf5` weights and the Japanese/English notebooks were removed; re-run the Colab notebook to regenerate models.

# Reference
* [MediaPipe](https://mediapipe.dev/)

* [Kazuhito00](https://github.com/Kazuhito00)



 
# License 
hand-gesture-recognition-using-mediapipe is under [Apache v2 license](LICENSE).

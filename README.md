# Human vs AI Voice Detection

End-to-end AI system for **binary classification** of audio call voice: **Human** (label 0) vs **AI-generated** (label 1).

## Problem Statement

- **Task**: Given an audio clip, predict whether the voice is from a **human** (e.g. Mozilla Common Voice) or **AI-generated** (e.g. Google TTS).
- **Data**:
  - **Human**: Audio from `data/human/` (e.g. Mozilla Common Voice).
  - **AI**: Audio from `data/ai/` (e.g. Google TTS generated).
- **Output**: Prediction (Human / AI) and confidence score; optional explanation.

## Architecture

```
data/human/     →  Preprocessing (WAV, 16kHz, mono)
data/ai/        →  Feature extraction (MFCC 13 + spectrogram summary)
                        ↓
                  Normalization (StandardScaler)
                        ↓
                  Classical model (RandomForest / SVM)  ← primary
                  Optional: CNN on spectrograms
                        ↓
                  Inference → Prediction + Confidence
                        ↓
                  FastAPI /predict (audio upload → JSON)
```

- **Preprocessing** (`preprocessing/`): Load audio from both folders; convert to WAV, 16 kHz, mono; handle multiple formats (wav, mp3, ogg, flac, m4a, webm).
- **Features** (`features/`): MFCC (13 coefficients, mean/std over time), optional spectrogram summary; normalized for classical ML.
- **Models** (`models/`):
  - **Classical**: RandomForest (default) or SVM with `class_weight='balanced'` for imbalance.
  - **Optional CNN**: Small CNN on fixed-size log-mel spectrograms (TensorFlow).
- **Training** (`train.py`): Train–test split, metrics (accuracy, precision, recall, confusion matrix), save model and scaler to `saved_models/`.
- **Inference** (`inference.py`): Single audio file → Human / AI, confidence, short explanation.
- **API** (`api/`): FastAPI `/predict` endpoint; upload audio file; response: `prediction`, `confidence`, `explanation`.

## Project Structure

```
human ai/
├── config.py              # Paths, audio/feature/model constants
├── requirements.txt
├── README.md
├── train.py               # Training pipeline
├── inference.py           # Single-file prediction script
├── preprocessing/
│   ├── __init__.py
│   └── audio_loader.py    # Load + convert to 16kHz mono WAV
├── features/
│   ├── __init__.py
│   └── mfcc_spectrogram.py # MFCC + spectrogram extraction
├── models/
│   ├── __init__.py
│   ├── classical.py       # RandomForest / SVM + scaler
│   └── cnn_model.py       # Optional CNN on spectrograms
├── api/
│   ├── __init__.py
│   └── app.py             # FastAPI /predict
├── utils/
│   ├── __init__.py
│   └── logging_utils.py
├── scripts/
│   ├── run_train.py
│   ├── run_inference.py
│   └── run_api.py
├── data/
│   ├── human/             # Place human voice files (e.g. Common Voice)
│   └── ai/                # Place AI-generated files (e.g. Google TTS)
├── saved_models/          # Created on first train; classical_model.joblib, feature_scaler.joblib
└── test_call.wav          # Optional; default file for inference
```

## Setup

1. **Create environment and install dependencies**

   ```bash
   cd "c:\Users\risha\human ai"
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   ```

   **Windows:** If `pip` or `python` is not recognized, use the Python Launcher instead:
   ```powershell
   py -m venv venv
   .\venv\Scripts\activate
   py -m pip install -r requirements.txt
   ```

2. **Prepare data**

   - **Human**: Download Mozilla Common Voice (or any human speech) and place WAV/MP3 (or supported) files in `data/human/`.
   - **AI**: Generate audio with Google TTS (or another TTS) and place files in `data/ai/`.
   - Supported extensions: `.wav`, `.mp3`, `.ogg`, `.flac`, `.m4a`, `.webm`.
   - All audio is converted internally to 16 kHz mono.

   **Optional – quick AI samples**: To generate a few AI samples with gTTS for testing, install `gtts` and run:
   ```bash
   pip install gtts
   python scripts/prepare_sample_data.py
   ```
   Then add at least a few human voice files to `data/human/` (e.g. from Common Voice) before training.

## How to Run Training

From project root:

```bash
python train.py
```

Or:

```bash
python scripts/run_train.py
```

- Reads from `data/human/` and `data/ai/`.
- Converts to 16 kHz mono; extracts MFCC + spectrogram summary; normalizes.
- Uses stratified train–test split (default 80/20); trains RandomForest with balanced class weight.
- Prints **accuracy**, **precision**, **recall**, **confusion matrix**, and classification report.
- Saves:
  - `saved_models/classical_model.joblib`
  - `saved_models/feature_scaler.joblib`
- If TensorFlow is installed, also trains the optional CNN and saves `saved_models/cnn_model.keras`.

## How to Test Prediction

**Single file (default: `test_call.wav`):**

```bash
python inference.py
python inference.py path/to/your_audio.wav
```

Or:

```bash
python scripts/run_inference.py
python scripts/run_inference.py path/to/your_audio.wav
```

**Output:**

- Prediction: `Human` or `AI`
- Confidence: 0–1
- Short explanation of why the model predicted Human or AI

## API

**Start server:**

```bash
python -m api.app
# or
python scripts/run_api.py --port 8000
```

**Predict:**

- **Endpoint**: `POST /predict`
- **Body**: multipart form with `file` = audio file (WAV, MP3, etc.)
- **Response**: JSON  
  `{ "prediction": "Human" | "AI", "confidence": 0.95, "explanation": "..." }`

Example with `curl`:

```bash
curl -X POST -F "file=@test_call.wav" http://localhost:8000/predict
```

## Why the Model Predicts Human vs AI (Explanation)

- **AI**: The pipeline uses MFCC (and spectrogram) features. AI-generated speech often has more uniform prosody, less natural variation in pitch and timing, and sometimes characteristic artifacts in high frequencies; the model learns these patterns as “AI”.
- **Human**: Human speech usually has more natural variation in mel-frequency features and prosody, which the classifier associates with the “Human” class.
- Confidence reflects the model’s maximum class probability; high confidence means the feature vector lies clearly in one class region.

## Suggestions to Improve Accuracy

1. **More and balanced data**: Use more samples per class; keep Human and AI sets similar in size and duration.
2. **Data augmentation**: Add noise, speed perturbation, or pitch shift to human/AI clips to improve robustness.
3. **Longer segments**: Use 3–10 s segments so MFCC/spectrogram statistics are more stable.
4. **More features**: Add delta/delta-delta MFCCs, spectral contrast, zero-crossing rate, or other hand-crafted features.
5. **Deep learning**: Prefer the CNN on spectrograms (or a small LSTM/Transformer on features) with enough data; tune epochs and architecture.
6. **Ensemble**: Combine classical model + CNN predictions (e.g. average probabilities).
7. **Domain alignment**: If deploying on “in-the-wild” calls, fine-tune or add data from similar environments (codecs, noise, languages).
8. **Hyperparameter tuning**: Use grid/random search for RandomForest (depth, n_estimators) or SVM (C, gamma).
9. **Cross-validation**: Report stratified K-fold metrics to get stable accuracy estimates.

## License

Use as needed for your project.
# voice-detector-

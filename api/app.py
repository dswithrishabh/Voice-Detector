"""
FastAPI backend: /predict endpoint for audio upload.
Returns JSON with prediction (Human / AI) and confidence score.
"""
import sys
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, UploadFile, HTTPException
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import CLASSICAL_MODEL_PATH, SCALER_PATH, TARGET_SAMPLE_RATE
from inference import predict_audio

app = FastAPI(
    title="Human vs AI Voice Detection API",
    description="Binary classification: Human voice (0) vs AI-generated voice (1)",
    version="1.0.0",
)


class PredictResponse(BaseModel):
    """Response schema for /predict."""

    prediction: str  # "Human" or "AI"
    confidence: float
    explanation: Optional[str] = None


@app.get("/health")
def health():
    """Health check."""
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...)):
    """
    Accept an audio file upload and return Human vs AI prediction with confidence.
    """
    if not CLASSICAL_MODEL_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run train.py and ensure saved_models/ exists.",
        )

    # Validate content type (allow common audio types)
    allowed = {
        "audio/wav",
        "audio/x-wav",
        "audio/mpeg",
        "audio/mp3",
        "audio/ogg",
        "audio/flac",
    }
    content_type = file.content_type or ""
    if content_type and content_type not in allowed:
        # Still try to process; some clients send generic type
        pass

    try:
        contents = await file.read()
        # Preserve extension so librosa can detect format (wav, mp3, etc.)
        suffix = Path(file.filename or "audio.wav").suffix or ".wav"
        tmp_path = PROJECT_ROOT / f"tmp_upload_audio{suffix}"
        tmp_path.write_bytes(contents)
        try:
            pred_name, confidence, explanation = predict_audio(
                tmp_path,
                model_path=CLASSICAL_MODEL_PATH,
                scaler_path=SCALER_PATH,
                include_spectrogram_summary=True,
            )
            return PredictResponse(
                prediction=pred_name,
                confidence=round(confidence, 4),
                explanation=explanation,
            )
        finally:
            if tmp_path.exists():
                tmp_path.unlink()
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {str(e)}")


def run_server(host: str = "0.0.0.0", port: int = 8000):
    """Run uvicorn server (for use from __main__)."""
    import uvicorn
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    run_server()

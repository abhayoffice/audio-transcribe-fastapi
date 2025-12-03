# main.py
import os
import logging
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from src.audio_utils import validate_file, transcribe_whisper, transcribe_pyaudio

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Audio Transcription API")

@app.post("/transcribe")
async def transcribe_endpoint(file: UploadFile = File(...)):
    """
    Accepts a single audio file, validates/converts it to WAV using validate_file,
    then runs both whisper and pyaudio transcription methods and returns the JSON result.
    """
    file_name = file.filename or "unknown"
    try:
        # validate_file will save the file (and convert if necessary) and return the WAV path
        file_path = await validate_file(file)
        logger.info(f"Saved/validated file: {file_name} -> {file_path}")
    except Exception as exc:
        # If validation/conversion fails, return both transcriptions as None
        logger.exception(f"transcribe_endpoint: validate_file failed for {file_name}, Error: {exc}")
        return JSONResponse(status_code=400, content={
            "file_name": file_name,
            "whisper_transcribe": None,
            "pyaudio_transcribe": None,
            "error": str(exc)
        })

    whisper_text = None
    pyaudio_text = None

    # Whisper transcription
    try:
        whisper_text = transcribe_whisper(file_path)
        logger.info(f"Whisper transcription succeeded for {file_name}")
    except Exception as exc:
        whisper_text = None
        logger.exception(f"transcribe_endpoint: whisper failed for {file_name}, Error: {exc}")

    # Pyaudio/speech_recognition transcription
    try:
        pyaudio_text = transcribe_pyaudio(file_path)
        logger.info(f"Pyaudio transcription succeeded for {file_name}")
    except Exception as exc:
        pyaudio_text = None
        logger.exception(f"transcribe_endpoint: pyaudio transcription failed for {file_name}, Error: {exc}")

    # Build response (matching formats you specified)
    resp = {
        "file_name": file_name,
        "whisper_transcribe": whisper_text,
        "pyaudio_transcribe": pyaudio_text
    }
    return JSONResponse(status_code=200, content=resp)


if __name__ == "__main__":
    import uvicorn
    # Launch via: python main.py    OR with uvicorn main:app --reload
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

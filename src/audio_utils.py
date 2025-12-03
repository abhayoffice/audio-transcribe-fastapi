# src/audio_utils.py
import os
import shutil
import subprocess
import contextlib
import wave
import tempfile
import logging
from fastapi import UploadFile
from typing import Optional

# Whisper/HF imports
import torch
from transformers import pipeline, AutoProcessor, AutoModelForSpeechSeq2Seq

# speech_recognition (used as "pyaudio" transcription)
import speech_recognition as sr

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ------- Whisper pipeline initialization (based on your snippet) -------
def get_transcription_pipeline():
    global pipe
    if "pipe" not in globals():
        logger.info("Loading the transcription pipeline!")
        parent_dir = os.getcwd()
        model_cache = 'model_cache'
        model_dir = os.path.join(parent_dir, model_cache)
        os.makedirs(model_dir, exist_ok=True)

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

        model_id = "openai/whisper-small"
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_id,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            use_safetensors=True,
            cache_dir=model_dir
        )
        model.to(device)

        processor = AutoProcessor.from_pretrained(model_id, cache_dir=model_dir)

        pipe = pipeline(
            "automatic-speech-recognition",
            model=model,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
            max_new_tokens=128,
            chunk_length_s=30,
            batch_size=16,
            torch_dtype=torch_dtype,
            device=device,
            generate_kwargs={"task": "transcribe"}
        )
    return pipe

# build global pipe on import (optional; it will lazy-load if you call transcribe_whisper)
try:
    pipe = get_transcription_pipeline()
except Exception as e:
    # If model load fails at import time, we don't crash; it will attempt to load when first used.
    logger.warning(f"Could not load whisper pipeline at import time: {e}")

# ------- Conversion helper -------
def Conversion_to_wav(audio_file_path: str) -> str:
    """
    Convert audio file to WAV if not already WAV.
    Returns the path to the WAV file (may be the original path if already WAV).
    Raises exceptions on failure.
    """
    try:
        os.makedirs('converted_audio', exist_ok=True)
        if not audio_file_path.lower().endswith('.wav'):
            file_name = os.path.splitext(os.path.basename(audio_file_path))[0]
            converted_audio_path = os.path.join('converted_audio', f'{file_name}.wav')

            # Use ffmpeg to convert
            cmd = ['ffmpeg', '-y', '-i', audio_file_path, converted_audio_path]
            logger.info(f"Running ffmpeg conversion: {' '.join(cmd)}")
            subprocess.check_call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            if not os.path.exists(converted_audio_path):
                raise FileNotFoundError(f"Converted WAV file not found at: {converted_audio_path}")

            # sanity-check duration
            with contextlib.closing(wave.open(converted_audio_path, 'r')) as f:
                frames = f.getnframes()
                rate = f.getframerate()
                duration = frames / float(rate)
                logger.info(f"Converted file duration: {duration:.2f} seconds")

            return converted_audio_path
        else:
            return audio_file_path
    except subprocess.CalledProcessError as e:
        logger.exception(f"Conversion_to_wav: ffmpeg failed for {audio_file_path}, Error: {e}")
        raise RuntimeError("ffmpeg conversion failed") from e
    except Exception as e:
        logger.exception(f"Conversion_to_wav: failed for {audio_file_path}, Error: {e}")
        raise

# ------- validate_file: saves UploadFile to disk, ensures WAV (converts if necessary) -------
async def validate_file(file: UploadFile) -> str:
    """
    Accepts FastAPI UploadFile, writes to a temp file, converts to WAV if needed,
    and returns the full path to the WAV file.

    Raises exceptions on failure.
    """
    try:
        # use a temporary file location to save the uploaded file
        tmp_dir = "uploaded_audio"
        os.makedirs(tmp_dir, exist_ok=True)
        tmp_path = os.path.join(tmp_dir, file.filename)

        # Write the uploaded file to disk
        with open(tmp_path, "wb") as f:
            contents = await file.read()
            f.write(contents)

        logger.info(f"Saved upload to {tmp_path}")

        # Convert to wav if needed and return path
        wav_path = Conversion_to_wav(tmp_path)
        logger.info(f"validate_file: final wav path: {wav_path}")
        return wav_path
    except Exception as e:
        logger.exception(f"validate_file: failed for {file.filename}, Error: {e}")
        # bubble up exception to be handled by caller
        raise

# ------- transcribe_whisper -------
def transcribe_whisper(file_path: str) -> Optional[str]:
    """
    Use Hugging Face pipeline (whisper) for transcription.
    Returns transcribed text or raises an exception.
    """
    try:
        # Ensure pipeline is available
        p = get_transcription_pipeline()
        # Pipeline accepts path as input for ASR
        logger.info(f"transcribe_whisper: transcribing {file_path} using HuggingFace pipeline")
        result = p(file_path)
        # result may be dict or list of dicts; handle both
        if isinstance(result, list):
            # join chunk texts
            texts = [r.get("text", "") for r in result]
            text = " ".join(texts).strip()
        elif isinstance(result, dict):
            text = result.get("text", "").strip()
        else:
            text = str(result)
        return text or None
    except Exception as e:
        logger.exception(f"transcribe_whisper: failed on {file_path}, Error: {e}")
        raise

# ------- transcribe_pyaudio -------
def transcribe_pyaudio(file_path: str) -> Optional[str]:
    """
    Use speech_recognition (with AudioFile) to transcribe audio.
    This function relies on the Google Web Speech API by default (recognize_google),
    which requires internet access. Returns text or None if recognition fails.
    """
    recognizer = sr.Recognizer()
    try:
        logger.info(f"transcribe_pyaudio: transcribing {file_path} using speech_recognition")
        with sr.AudioFile(file_path) as source:
            audio_data = recognizer.record(source)

        # You can replace this with recognize_sphinx for offline (needs pocketsphinx).
        text = recognizer.recognize_google(audio_data)
        return text or None
    except sr.UnknownValueError:
        logger.warning(f"transcribe_pyaudio: speech not understood for {file_path}")
        return None
    except sr.RequestError as e:
        logger.exception(f"transcribe_pyaudio: request error (maybe network) for {file_path}, Error: {e}")
        raise
    except Exception as e:
        logger.exception(f"transcribe_pyaudio: general failure for {file_path}, Error: {e}")
        raise

# Audio Transcription API

A lightweight FastAPI service that accepts an uploaded audio file, converts it to WAV if needed, and returns transcriptions from two independent engines:

- **Whisper (Hugging Face Transformers)**
- **SpeechRecognition (Google Web Speech API)**

---

## 🚀 Features
- Accepts any audio file (mp3, wav, m4a, etc.).
- Automatically converts non-WAV files using **ffmpeg**.
- Runs Whisper + SpeechRecognition transcriptions independently.
- Always returns consistent JSON:
  ```json
  {
    "file_name": "...",
    "whisper_transcribe": "...text..." | null,
    "pyaudio_transcribe": "...text..." | null
  }

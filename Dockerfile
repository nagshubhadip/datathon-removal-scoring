FROM python:3.12-slim

# ffmpeg is needed by faster-whisper for audio decoding
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Install Python packages (no gcc needed — no C extensions)
RUN pip install --no-cache-dir \
    jiwer \
    faster-whisper

# Pre-download the Whisper small model into the image
# so it doesn't download at scoring runtime (~500 MB)
RUN python -c "from faster_whisper import WhisperModel; WhisperModel('small', device='cpu', compute_type='int8')"

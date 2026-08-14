FROM python:3.12-slim

# ffmpeg is needed for audio decoding
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Install Python packages for the frozen ASR model (ARTPARK-IISc/SraVaani-1.0)
# used to compute ΔWER, plus jiwer for WER computation.
RUN pip install --no-cache-dir \
    jiwer \
    torch --index-url https://download.pytorch.org/whl/cpu \
    transformers \
    soundfile \
    librosa

# Pre-download the frozen ASR model into the image so it doesn't need to
# download at scoring runtime.
RUN python -c "from transformers import pipeline; pipeline('automatic-speech-recognition', model='ARTPARK-IISc/SraVaani-1.0', device=-1)"

FROM python:3.12-slim

# ffmpeg is needed for audio decoding
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Install PyTorch (CPU-only build) from the PyTorch wheel index first.
RUN pip install --no-cache-dir \
    torch --index-url https://download.pytorch.org/whl/cpu

# Install the remaining packages from the default PyPI index. The mandated ASR
# model (ARTPARK-IISc/SraVaani-1.0) is kept here ONLY for the hidden ASR audit
# that re-transcribes a small random subset of enhanced audio to validate
# submitted transcripts; jiwer computes WER for both ΔWER and the audit.
# sentencepiece is required by SraVaani's custom tokenizer (tokenizer.model).
RUN pip install --no-cache-dir \
    jiwer \
    transformers \
    sentencepiece \
    soundfile \
    librosa \
    numpy

# Pre-download the frozen ASR model into the image so it doesn't need to
# download at scoring runtime. This model MUST be identical for every
# submission to keep ΔWER and the audit comparable across teams.
#
# ARTPARK-IISc/SraVaani-1.0 is a GATED Hugging Face repo, so a token with
# granted access is required to download it. The token is passed as a BuildKit
# secret named "hf_token" (never baked into an image layer). Once downloaded,
# the model weights live in the image cache and no token is needed at runtime.
RUN --mount=type=secret,id=hf_token \
    HF_TOKEN="$(cat /run/secrets/hf_token)" \
    python -c "import os; from transformers import AutoModel; AutoModel.from_pretrained('ARTPARK-IISc/SraVaani-1.0', trust_remote_code=True, token=os.environ['HF_TOKEN'])"


FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
# The image has no GPU libraries: it uses cloud speech-to-text and vision (keys in .env), with
# local Piper TTS. For the fully local, sub-500 ms setup run on the host with requirements-gpu.txt.
ENV ASR_PROVIDER=deepgram VLM_PROVIDER=groq TTS_PROVIDER=piper
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
RUN python scripts/download_model.py
EXPOSE 8000
CMD ["python", "-m", "server.main"]

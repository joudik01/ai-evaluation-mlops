FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# PAEF evaluation toolkit (not on PyPI)
RUN git clone https://github.com/mukund1985/llm-eval-toolkit /opt/paef \
    && pip install --no-cache-dir -r /opt/paef/requirements.txt \
    && pip install --no-cache-dir -e /opt/paef

COPY . .

EXPOSE 8000
# The model is pulled from HuggingFace at first request; mount a cache volume
# (-v ~/.cache/huggingface:/root/.cache/huggingface) to avoid re-downloading.
CMD ["uvicorn", "src.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]

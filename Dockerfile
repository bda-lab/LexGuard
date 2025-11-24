# Use the same CUDA base image you tested
FROM nvidia/cuda:12.6.3-base-ubuntu22.04

WORKDIR /app

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      python3.10 \
      python3.10-venv \
      python3.10-distutils \
      python3-pip \
      ca-certificates \
      curl \
      build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/python3.10 /usr/bin/python

COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
RUN python -m pip install --no-cache-dir torch==2.2.0+cu118 torchvision==0.17.0+cu118 torchaudio==2.2.0+cu118 --index-url https://download.pytorch.org/whl/cu118
RUN curl -fsSL https://ollama.com/install.sh | sh
COPY . .

CMD [ "/bin/bash" ]
# Isolated training lab. No ports are published to the host.
FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends openssh-server openssh-client libgomp1 && rm -rf /var/lib/apt/lists/* && mkdir -p /run/sshd && rm -f /etc/ssh/ssh_host_*
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0
RUN pip install "transformers==5.27.1" "tokenizers==0.23.3" "accelerate==1.16.0" "psutil>=6" "peft==0.22.0" "numpy>=1.26" "safetensors>=0.6" pytest
WORKDIR /lab
ENV PYTHONPATH=/lab
RUN useradd -m -s /bin/bash trainer && mkdir -p /home/trainer/.ssh && chmod 700 /home/trainer/.ssh && chown -R trainer:trainer /home/trainer/.ssh

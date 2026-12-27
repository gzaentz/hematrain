# Optional network-performance experiment confined to the disposable training peers.
ARG BASE=hematrain-lab:local
FROM ${BASE}
RUN apt-get update && apt-get install -y --no-install-recommends iproute2 && rm -rf /var/lib/apt/lists/*

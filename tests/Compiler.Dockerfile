FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends clang-16 ca-certificates libc6-dev && rm -rf /var/lib/apt/lists/*
ENV BLOOD_HOME=/opt/blood BLOOD_CC=clang-16 PATH="/opt/blood:${PATH}" BLOOD_CPU=generic
WORKDIR /src

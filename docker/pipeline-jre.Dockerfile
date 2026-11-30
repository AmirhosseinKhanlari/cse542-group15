# Container image for pipeline phases that need a JVM (B1d: Spark local mode). Python 3.12 slim (the image of every
# other container phase) plus the OpenJDK 17 runtime that Spark 4.0 requires (the EC2 Spark nodes install the same
# openjdk-17-jre-headless; scripts/aws_spark_node.sh). The Python environment itself stays the mounted, pinned venv
# (execution.python); pyspark==4.0.1 and faiss-cpu==1.12.0 are installed into it (uv groups spark and faiss:
# `uv sync --frozen --group spark --group faiss`).
#   docker build -t cse542/pipeline-jre:py312-jre17 -f docker/pipeline-jre.Dockerfile docker
FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends openjdk-17-jre-headless procps \
    && rm -rf /var/lib/apt/lists/*
ENV JAVA_HOME=/usr/lib/jvm/java-17-openjdk-arm64

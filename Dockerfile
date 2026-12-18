# Built and run on 17 Dec 2026 (CPU, cached pipeline). GPU training in the container was not tested.
FROM pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime
WORKDIR /app
COPY . /app
RUN pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir --no-deps --target _pkgs -r requirements_pkgs.txt
ENV DATA_DIR=/data PY=python
# mount the folder holding the two parquet files: docker run --gpus all -v /path/to/data:/data IMAGE
CMD ["bash", "run.sh"]

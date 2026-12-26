# Two stages. `app` is the whole image except the check that every model loads; GitHub Actions builds only that far, with
# an empty models/. ./docker_build.sh builds both.
FROM pytorch/pytorch:2.15.0-cuda13.2-cudnn9-runtime AS app

WORKDIR /app

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install wget git gcc ffmpeg libsm6 libxext6 -y && rm -rf /var/lib/apt/lists/*

# Install dependencies and models before copying the code, so code changes don't redo these large steps.
# --break-system-packages: the base image's torch lives in the system Python, so install next to it.
COPY requirements.txt ./
RUN pip install --no-deps --no-cache-dir --break-system-packages -r requirements.txt
# Bake in the models pinned in MODEL_MAP, which docker_build.sh has put in models/ (fetch_models.py), so an image never
# depends on a folder outside it and rolling back an image rolls back its models. The build downloads no weights.
COPY models ./models

# The code, listed rather than `COPY . /app`, which would add a second copy of models/ (about 8 GB) to the image.
# A new file or folder the API needs at run time goes here.
COPY API_VERSION main.py ignition.sh fetch_models.py mappings.json tag_thresholds.json ./
COPY accuracy_mappings ./accuracy_mappings
COPY dinov2 ./dinov2
COPY Depth-Anything-V2 ./Depth-Anything-V2
COPY sidewalk_ai_api ./sidewalk_ai_api

# Keep freed memory in the process for reuse. Each request makes several ~100 MB arrays, and by default glibc returns
# each one to the kernel when freed, so the next is fresh memory that has to be faulted in page by page. When the
# server is short of free memory, that took ~300 ms per array instead of ~15 ms.
ENV MALLOC_MMAP_THRESHOLD_=1073741824 MALLOC_TRIM_THRESHOLD_=4294967296

# The models load from /app/models. This makes sure transformers never tries to contact HuggingFace.
ENV HF_HUB_OFFLINE=1

EXPOSE 5000

CMD ["bash", "ignition.sh"]

# The image that gets deployed: the stage above, unchanged, once it has shown that it can start.
FROM app

# Do what startup does: check every file and accuracy map, then load every model. A bad or missing file fails here,
# before the image gets the tag that ./docker_start.sh would replace production with. The GPUs are hidden, so this never
# takes memory on one that production is using.
RUN CUDA_VISIBLE_DEVICES= SIDEWALK_ALLOW_CPU=1 python3 -c "import main; main.load_models()"

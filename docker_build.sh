# Pass "dev" to build a separately tagged image for testing, so the prod image isn't overwritten.
case "$1" in
  "")  IMAGE=sidewalk-ai-api ;;
  dev) IMAGE=sidewalk-ai-api-dev ;;
  *)   echo "Usage: $0 [dev]" >&2; exit 1 ;;
esac

# Also tag each build with its version, build time, and commit (e.g. sidewalk-ai-api:1.0.1-2026-10-14-1803-fbb1947)
# so old builds can be told apart for rollback. "-dirty" means uncommitted files went into the image.
REV=$(git rev-parse --short HEAD)
[ -z "$(git status --porcelain)" ] || REV="$REV-dirty"
VERSION_TAG="$(cat API_VERSION)-$(date +%F-%H%M)-$REV"

# Before anything slow: this account's python3 runs fetch_models.py.
python3 -c 'import sys; sys.exit(sys.version_info < (3, 9))' || {
  echo "This needs python3 3.9 or newer on this machine; found: $(python3 --version 2>&1). Nothing was built." >&2
  exit 1
}

# The image gets ./models, so check that folder, and no other.
unset SIDEWALK_MODELS_DIR
if [ -L models ]; then
  echo "models is a link; Docker would copy the link, not the models. Use a real folder. Nothing was built." >&2
  exit 1
fi

# Put the pinned models in models/, from SIDEWALK_MODEL_STORE, and check them. Without a store, run
# `python3 fetch_models.py --from-huggingface` once first; HuggingFace is never used unless asked for.
python3 fetch_models.py || exit 1

# The tags move only if the whole build works, and the Dockerfile ends by loading every model.
docker  build  -t  $IMAGE  -t  $IMAGE:$VERSION_TAG  --label  org.opencontainers.image.revision=$(git rev-parse HEAD)  .

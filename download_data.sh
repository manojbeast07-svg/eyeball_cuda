#!/usr/bin/env bash
# Download training datasets from their published sources. APTOS is optional and
# is fetched directly through Kaggle because its competition rules prohibit redistribution.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
DATA_DIR="${RETINA_DATA_DIR:-$ROOT/data}"
PYTHON="$ROOT/.venv/bin/python"
[ -x "$PYTHON" ] || PYTHON="python3"
WITH_APTOS=0

usage() {
  cat <<'EOF'
Usage: ./download_data.sh [--with-aptos]

Downloads IDRiD and DDR into RETINA_DATA_DIR (default: ./data).
--with-aptos also fetches APTOS 2019 directly from Kaggle. First accept the
competition rules and configure Kaggle CLI credentials for your account.
EOF
}

while (($#)); do
  case "$1" in
    --with-aptos) WITH_APTOS=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

command -v curl >/dev/null || { echo "curl is required" >&2; exit 1; }
if ((WITH_APTOS)); then
  command -v uvx >/dev/null || { echo "uvx is required for the Kaggle CLI; install uv, then retry." >&2; exit 1; }
  command -v unzip >/dev/null || { echo "unzip is required to extract APTOS" >&2; exit 1; }
fi

IDRID_RAW="$DATA_DIR/datasets/idrid/raw"
mkdir -p "$IDRID_RAW"
download_file() {
  local url="$1" dest="$2"
  if [[ -s "$dest" ]]; then
    echo "Already downloaded: $dest"
    return
  fi
  local tmp="$dest.part"
  rm -f "$tmp"
  curl --fail --location --retry 3 --output "$tmp" "$url"
  mv "$tmp" "$dest"
}

download_file \
  "https://huggingface.co/datasets/amin-nejad/idrid-disease-grading/resolve/main/data/train-00000-of-00001-d81b05cdbfbe95cd.parquet" \
  "$IDRID_RAW/train.parquet"
download_file \
  "https://huggingface.co/datasets/amin-nejad/idrid-disease-grading/resolve/main/data/test-00000-of-00001-3eaaa0286c6f240e.parquet" \
  "$IDRID_RAW/test.parquet"

PYLIBS="$DATA_DIR/pylibs"
mkdir -p "$PYLIBS"
if ! PYTHONPATH="$PYLIBS" "$PYTHON" -c 'import huggingface_hub' >/dev/null 2>&1; then
  "$PYTHON" -m pip install --quiet --target "$PYLIBS" huggingface_hub
fi
PYTHONPATH="$PYLIBS${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" - "$DATA_DIR/datasets/ddr/raw" <<'PY'
import sys
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="ctmedtech/DDR-dataset",
    repo_type="dataset",
    allow_patterns=["DR_grading/*"],
    local_dir=sys.argv[1],
)
PY

if ((WITH_APTOS)); then
  APTOS_DIR="$DATA_DIR/datasets/aptos"
  mkdir -p "$APTOS_DIR"
  if [[ ! -s "$APTOS_DIR/train.csv" || -z "$(find "$APTOS_DIR/train_images" -maxdepth 1 -type f -print -quit 2>/dev/null)" ]]; then
    uvx --python 3.12 kaggle competitions download \
      -c aptos2019-blindness-detection -p "$APTOS_DIR"
    (
      cd "$APTOS_DIR"
      unzip -q -o aptos2019-blindness-detection.zip train.csv 'train_images/*'
      rm aptos2019-blindness-detection.zip
    )
  else
    echo "APTOS already downloaded: $APTOS_DIR"
  fi
fi

cat <<EOF
Downloads complete under: $DATA_DIR/datasets
Prepare data from backend/ with:
  python -m scripts.prepare_data
  python -m scripts.prepare_ddr
EOF
if ((WITH_APTOS)); then
  echo "  python -m scripts.prepare_aptos"
fi

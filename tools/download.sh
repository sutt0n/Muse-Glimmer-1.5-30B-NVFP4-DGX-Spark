#!/usr/bin/env bash
# Download the two checkpoints at the revisions we tested (17.4 GB + 1.9 GB), then verify them.
# Needs the Hugging Face CLI (`pip install -U huggingface_hub`). HF_HUB_DISABLE_XET=1 keeps the
# downloader's memory use low, which matters on a unified-memory box that is already serving something.
set -euo pipefail
MODELS=${MODELS:-$HOME/models/muse-glimmer-1.5}
export HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-1}
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4 --revision 10be8b0abc62ea899ac715f7d9ad29517b203604 \
  --local-dir "$MODELS/NVFP4" --max-workers 2
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant --revision 29586efd3008f8df8f0c6fd573ec283e3cd85e43 \
  --local-dir "$MODELS/NVFP4-assistant" --max-workers 2
"$(dirname "$0")/verify_download.sh"

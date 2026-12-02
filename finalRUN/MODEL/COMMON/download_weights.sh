#!/usr/bin/env bash
set -euo pipefail
PY=${PY:-/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python}
W=${W:-/home/ec2-user/SageMaker/cml_work/work}
"$PY" - <<PYEOF
from huggingface_hub import snapshot_download
snapshot_download("facebook/esm2_t30_150M_UR50D")
snapshot_download("facebook/esm2_t33_650M_UR50D")
snapshot_download("zhihan1996/DNABERT-2-117M", local_dir="$W/dnabert2_w")
PYEOF
if [ ! -d "$W/dl_coral_repo/Coral" ]; then
  mkdir -p "$W/dl_coral_repo"
  git clone https://github.com/MarioCatalano99/Coral.git "$W/dl_coral_repo/Coral"
fi
echo "CORAL adapter coral-epoch-9: place at $W/coral_weights/coral-epoch-9 (see MODEL/WEIGHTS.md)"
echo "OmniBinder-XL: place omnibinder-XL.pt at $W/omni_w/ (see MODEL/WEIGHTS.md)"
echo "verify with: (cd / && sha256sum -c $(dirname "$0")/../weights_sha256.txt)"

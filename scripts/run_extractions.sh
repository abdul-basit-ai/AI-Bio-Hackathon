#!/bin/bash
# Sequentially extract frozen-contact-model features for every checkpoint / control (one GPU process at a time).
cd "$(dirname "$0")/.." || exit 1
PY=./.venv/bin/python
while pgrep -f "^./.venv/bin/python scripts/08_contact_features" > /dev/null; do sleep 10; done
run() { name=$1; ck=$2; shift 2; [ -f data/cache/cf_$name.npz ] || $PY scripts/08_contact_features.py $PWD/data $ck data/cache/cf_$name.npz "$@" > logs/cf_$name.log 2>&1; }
run main_shuf runs/contact/main.pt --control shuffle_structure
run no3d runs/contact/no3d.pt
run random runs/contact/random_init.pt
while [ ! -f runs/contact/noesm_results.json ]; do sleep 20; done
run noesm runs/contact/noesm.pt
echo ALL_DONE > logs/extractions_done.txt

#!/usr/bin/env bash
# Rebuild the 2026-11-27 working setup on a fresh instance (RTX 5090 class, CUDA driver >= 13.x).
# Prerequisites:
#   - this repository at /workspace/RL-TDP on branch restart-20261119 (git clone -b restart-20261119 ...)
#   - a Kaggle API token at ~/.kaggle/access_token (put it there yourself, not through a chat):
#       mkdir -p ~/.kaggle && read -s -p "token: " T && printf '%s' "$T" > ~/.kaggle/access_token \
#         && chmod 600 ~/.kaggle/access_token && unset T
# Usage: bash /workspace/RL-TDP/gga_local/setup_instance.sh [--with-drex] [--with-qwen4b] [--with-valen]
# Disk: about 50 GB by default (dataset 1.1, venv ~10, wps-decision-1 16, Qwen3.5-9B 19); +49 with Drex Max.
set -euo pipefail

REPO=/workspace/RL-TDP
LOCAL=$REPO/gga_local
GGA=/workspace/gga
W=/workspace/weights
VENV=/venv/drex
WITH_DREX=0; WITH_QWEN4B=0; WITH_VALEN=0
for a in "$@"; do
  case $a in --with-drex) WITH_DREX=1;; --with-qwen4b) WITH_QWEN4B=1;; --with-valen) WITH_VALEN=1;;
  *) echo "unknown option $a"; exit 1;; esac
done

[ -s ~/.kaggle/access_token ] || { echo "missing ~/.kaggle/access_token (see the header)"; exit 1; }
export KAGGLE_API_TOKEN=$(cat ~/.kaggle/access_token)

echo "== 1. python env $VENV (versions of 2026-11-27: requirements-drex.lock.txt)"
if [ ! -x $VENV/bin/python ]; then uv venv $VENV --python 3.12 -q; fi
uv pip install -q --python $VENV/bin/python -r $LOCAL/requirements-drex.lock.txt
uv pip install -q --python $VENV/bin/python kaggle six
$VENV/bin/python -m playwright install --with-deps chromium >/dev/null
$VENV/bin/python -c "import torch, transformers; print('torch', torch.__version__, torch.version.cuda, torch.cuda.is_available(), 'transformers', transformers.__version__)"

echo "== 2. competition dataset -> $GGA"
mkdir -p $GGA
if [ ! -f $GGA/gga/protocol.py ]; then
  (cd $GGA && $VENV/bin/kaggle competitions download -c generalist-gaming-agent -p . && unzip -q -o generalist-gaming-agent.zip)
fi
# the three harness files we replace must be the originals of 2026-11-27 (else merge by hand)
(cd $GGA && unzip -p generalist-gaming-agent.zip gga/game.py | sha256sum | grep -q aa9cc269215df001d8c889c0b0d3f5249b01f6578c24002021697320734b1527 \
  && unzip -p generalist-gaming-agent.zip gga/gateway.py | sha256sum | grep -q e941ea445091bbbdff683683bebab46d0b81d0bc025bbf14978c443f268e231f \
  && unzip -p generalist-gaming-agent.zip gga/runner.py | sha256sum | grep -q 377ba586912acc667bddfd6c2d5673a93bd64e0fce03e5a31a382dd756ed7769) \
  || { echo "the dataset's game.py/gateway.py/runner.py changed since 2026-11-27: merge gga_local/*_sim.py by hand"; exit 1; }
cp $LOCAL/readers/__init__.py $LOCAL/readers/cavebots.py $LOCAL/readers/pause.py $GGA/gga/readers/
cp $LOCAL/game_sim.py $GGA/gga/game.py
cp $LOCAL/gateway_sim.py $GGA/gga/gateway.py
cp $LOCAL/runner_sim.py $GGA/gga/runner.py
mkdir -p $GGA/local_agents && cp $LOCAL/local_agents/*.py $GGA/local_agents/

echo "== 3. model weights -> $W (revisions of 2026-11-27)"
mkdir -p $W
dl() { [ -f "$W/$2/config.json" ] || $VENV/bin/hf download "$1" --revision "$3" --local-dir "$W/$2" >/dev/null; echo "  $1 ok"; }
dl Kingsoft-Office/wps-decision-1 wps-decision-1 946bd69b09a0cfd60ae16e5e2c845dba6bcee567
dl Qwen/Qwen3.5-9B qwen3.5-9b c202236235762e1c871ad0ccb60c8ee5ba337b9a
[ $WITH_QWEN4B = 1 ] && dl Qwen/Qwen3.5-4B qwen3.5-4b 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
[ $WITH_VALEN = 1 ] && dl Valen-Team/Valen-Decision-1.5-9B valen-9b 5a512117ebc0f2b69f311becfcf47cdef8abf568
if [ $WITH_DREX = 1 ]; then
  dl nace-ai/drex-max-v1 drex-max-v1 e64e2b82d1d37a4ec00fd6d009cff582664db990
  [ -d /workspace/drex-decision-models ] || git clone -q https://github.com/nace-ai/drex-decision-models /workspace/drex-decision-models
  git -C /workspace/drex-decision-models checkout -q 112f75b54e3257ad38c0349274ca5fdb7408452b
fi

echo "== 4. check: 1 minute of Off Line with the random agent (reader must report a value)"
cd $GGA && GGA_HEADLESS=1 $VENV/bin/python -m gga.game --game off_line --agent local_agents/random_agent.py --minutes 1 | tail -1
df -h /workspace | tail -1

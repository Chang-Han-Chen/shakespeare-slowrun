#!/usr/bin/env bash
# Download + char-tokenize TinyShakespeare -> data/{train.bin,val.bin,meta.pkl}
set -e
cd "$(dirname "$0")/.."
python prepare.py

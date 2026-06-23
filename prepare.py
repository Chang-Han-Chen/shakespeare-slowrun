"""Download TinyShakespeare and tokenize at the character level.

Produces data/{train.bin,val.bin,meta.pkl}. Only needs numpy + urllib.
"""
import os
import pickle
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
os.makedirs(DATA, exist_ok=True)

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
txt_path = os.path.join(DATA, "input.txt")

if not os.path.exists(txt_path):
    print("downloading", URL)
    urllib.request.urlretrieve(URL, txt_path)
else:
    print("using cached", txt_path)

with open(txt_path, "r") as f:
    data = f.read()
print(f"length of dataset in characters: {len(data):,}")

chars = sorted(list(set(data)))
vocab_size = len(chars)
print("vocab size:", vocab_size)
print("chars:", repr("".join(chars)))

stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for i, c in enumerate(chars)}

n = len(data)
n_train = int(n * 0.9)
train_data = data[:n_train]
val_data = data[n_train:]

train_ids = np.array([stoi[c] for c in train_data], dtype=np.uint16)
val_ids = np.array([stoi[c] for c in val_data], dtype=np.uint16)
print(f"train has {len(train_ids):,} tokens")
print(f"val   has {len(val_ids):,} tokens")
print(f"steps/epoch @ batch64 block128 = {len(train_ids) / (64 * 128):.1f}")

train_ids.tofile(os.path.join(DATA, "train.bin"))
val_ids.tofile(os.path.join(DATA, "val.bin"))

with open(os.path.join(DATA, "meta.pkl"), "wb") as f:
    pickle.dump({"vocab_size": vocab_size, "stoi": stoi, "itos": itos}, f)

print("wrote train.bin, val.bin, meta.pkl ->", DATA)

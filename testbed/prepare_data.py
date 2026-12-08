"""Download one FineWeb-Edu shard, train a byte-level BPE tokenizer and write token files.

    python3 -I testbed/prepare_data.py                 # vocab 8192, all docs (~95 MB download)
    python3 -I testbed/prepare_data.py --vocab 4096    # smaller vocab, faster CPU runs
    python3 -I testbed/prepare_data.py --shard /path/to/shard_00000.parquet

Source: shard_00000.parquet of karpathy/fineweb-edu-100b-shuffle on Hugging Face
(FineWeb-Edu, ODC-By license), pinned to one revision so every user gets the same text.

Split, fixed by document index:
    docs 0..511    -> validation (val.bin)
    docs 512..end  -> train      (train.bin)
The tokenizer is trained on train docs 512..12799 only. Documents are joined with
<|endoftext|> (id 0) placed before each document. Tokens are stored as uint16.
"""
import argparse
import hashlib
import json
import os
import urllib.request

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

REPO = "karpathy/fineweb-edu-100b-shuffle"
REV = "4c8f30d6756da75362432a4d5569e1b229263b71"
URL = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/shard_00000.parquet"
URL_K = "https://huggingface.co/datasets/{repo}/resolve/{rev}/shard_{k:05d}.parquet"
N_VAL_DOCS, TOK_TRAIN_END = 512, 12800
ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def download(dst, url=URL, tries=8):
    """Download with resume: a dropped connection continues from the bytes already saved."""
    if os.path.exists(dst):
        return dst
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    print("downloading", url)
    tmp = dst + ".part"
    for attempt in range(1, tries + 1):
        have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if r.status != 206:  # server sent the whole file
                    have = 0
                total = have + int(r.headers.get("Content-Length", 0))
                with open(tmp, "ab" if have else "wb") as f:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
            if os.path.getsize(tmp) >= total:
                os.replace(tmp, dst)
                return dst
        except OSError as e:
            print(f"  attempt {attempt}: {e}")
        print(f"  got {os.path.getsize(tmp) / 1e6:.1f} MB so far, resuming")
    raise SystemExit(f"download failed after {tries} tries; rerun to resume, or pass --shard <local parquet>")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--shard", default=None, help="local parquet instead of downloading")
    ap.add_argument("--max_docs", type=int, default=0, help="0 = all docs in the shard")
    ap.add_argument("--shards", type=int, default=1,
                    help="K > 1 adds every doc of shards 1..K-1 to train (val and tokenizer unchanged); writes fineweb{K}_v{vocab}")
    a = ap.parse_args()
    assert a.vocab <= 65535, "uint16 token files"

    shard = a.shard or download(os.path.join(ROOT, "raw", "shard_00000.parquet"))
    h = hashlib.sha256(open(shard, "rb").read()).hexdigest()
    if a.max_docs:  # read only the first max_docs docs (low memory)
        texts = []
        for b in pq.ParquetFile(shard).iter_batches(batch_size=1024, columns=["text"]):
            texts += b.column("text").to_pylist()
            if len(texts) >= a.max_docs:
                break
        texts = texts[:a.max_docs]
    else:
        texts = pq.read_table(shard, columns=["text"]).column("text").to_pylist()
    print(f"{len(texts)} docs, {sum(map(len, texts)):,} chars, sha256 {h[:16]}")

    out = os.path.join(ROOT, f"fineweb_v{a.vocab}" if a.shards == 1 else f"fineweb{a.shards}_v{a.vocab}")
    os.makedirs(out, exist_ok=True)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=a.vocab, special_tokens=["<|endoftext|>"],
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                             show_progress=False)
    tok.train_from_iterator(texts[N_VAL_DOCS:TOK_TRAIN_END], trainer=tr)
    tok.save(os.path.join(out, "tokenizer.json"))
    eot = tok.token_to_id("<|endoftext|>")
    assert eot == 0

    meta = dict(source=REPO, revision=REV, shard_sha256=h, vocab=a.vocab, shards=a.shards)
    train = texts[N_VAL_DOCS:]
    for k in range(1, a.shards):
        f = download(os.path.join(ROOT, "raw", f"shard_{k:05d}.parquet"), URL_K.format(repo=REPO, rev=REV, k=k))
        train = train + pq.read_table(f, columns=["text"]).column("text").to_pylist()
    for name, docs in [("val", texts[:N_VAL_DOCS]), ("train", train)]:
        parts = []
        for i in range(0, len(docs), 2048):
            for e in tok.encode_batch(docs[i:i + 2048]):
                parts.append(np.array([eot] + e.ids, dtype=np.uint16))
        arr = np.concatenate(parts)
        arr.tofile(os.path.join(out, f"{name}.bin"))
        nbytes = sum(len(d.encode("utf-8")) for d in docs)
        meta[name] = dict(tokens=int(len(arr)), docs=len(docs), utf8_bytes=nbytes,
                          bytes_per_token=round(nbytes / len(arr), 4))
        print(name, meta[name])
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()

# Data

Token files are not stored in the repo. Build them once (one FineWeb-Edu shard, about 95 MB download):

```bash
python3 -I testbed/prepare_data.py --vocab 1024
```

This writes `data/fineweb_v1024/` (`train.bin`, `val.bin`, `tokenizer.json`, `meta.json`). The source shard and
the train/validation split are pinned, so every user gets the same tokens. Use `--vocab 4096` or `8192` for
larger vocabularies.

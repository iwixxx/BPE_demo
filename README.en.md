# A Small BPE Tokenizer for CS336

**English** · [简体中文](README.md)

This teaching implementation of Byte Pair Encoding (BPE) learns merges within individual words. It follows classic word-level BPE rather than SentencePiece or WordPiece.

## How it works

- Split the training text on whitespace and count word frequencies.
- Start each word as a sequence of characters followed by `</w>`.
- Break ties between equally frequent pairs in lexicographic order for deterministic training.
- Map unknown symbols to `<unk>` when encoding.

## Quick start in Python

```python
from bpe_tokenizer.tokenizer import BPETokenizer

texts = ["low lower newest widest"]

# Train with a small merge budget.
tok = BPETokenizer(num_merges=10)
tok.train(texts=texts)

ids = tok.encode("lower newest")
print(ids)
print(tok.decode(ids))
```

## Command line

Train and save a model.

```bash
python -m bpe_tokenizer.cli train \
  --text "low lower newest widest" \
  --num-merges 10 \
  --model-out model.json
```

Encode text with the saved model.

```bash
python -m bpe_tokenizer.cli encode --model model.json --text "lower newest"
```

Decode a sequence of token IDs.

```bash
python -m bpe_tokenizer.cli decode --model model.json --ids 1 2 3 4
```

## Decoding

`decode(encode(x))` should recover the original text when all symbols are known and whitespace matches the tokenizer's word splitting. Unknown symbols appear as separate `<unk>` words.

## Tests

```bash
python -m pytest -q
```

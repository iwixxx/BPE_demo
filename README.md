# Educational BPE Tokenizer (CS336)

This repo contains a small, readable Byte Pair Encoding (BPE) tokenizer. It is
classic word-level BPE (not SentencePiece or WordPiece).

Key choices
- Training uses whitespace splitting for word counts.
- Each word is initialized as characters plus an end-of-word marker `</w>`.
- Merge tie-breaker is deterministic: lexicographic order of the pair.
- Unknown symbols fall back to `<unk>` during encoding.

## Quick Start (Python)

```python
from bpe_tokenizer.tokenizer import BPETokenizer

texts = ["low lower newest widest"]

# Train with a small number of merges.
tok = BPETokenizer(num_merges=10)
tok.train(texts=texts)

ids = tok.encode("lower newest")
print(ids)
print(tok.decode(ids))
```

## CLI

Train and save a model:

```bash
python -m bpe_tokenizer.cli train \
  --text "low lower newest widest" \
  --num-merges 10 \
  --model-out model.json
```

Encode text:

```bash
python -m bpe_tokenizer.cli encode --model model.json --text "lower newest"
```

Decode token ids:

```bash
python -m bpe_tokenizer.cli decode --model model.json --ids 1 2 3 4
```

## Notes on Decode

- `decode(encode(x))` is designed to reconstruct the original text when all
  symbols are known and the whitespace split is preserved.
- If unknown symbols occur, `<unk>` will appear as its own word in the output.

## Tests

```bash
python -m pytest -q
```

# 教学版 BPE 分词器 (CS336)

[English](README.en.md) · **简体中文**

这个仓库包含一个小而清晰的 Byte Pair Encoding (BPE) 分词器，实现经典的词级 BPE（非 SentencePiece/WordPiece）。

关键设计
- 训练按空白切分统计词频。
- 每个词初始化为字符序列并追加词尾标记 `</w>`。
- 合并平局采用确定性：pair 按字典序。
- 编码时未知符号回退到 `<unk>`。

## 快速开始（Python）

```python
from bpe_tokenizer.tokenizer import BPETokenizer

texts = ["low lower newest widest"]

# 用少量合并进行训练。
tok = BPETokenizer(num_merges=10)
tok.train(texts=texts)

ids = tok.encode("lower newest")
print(ids)
print(tok.decode(ids))
```

## 命令行

训练并保存模型：

```bash
python -m bpe_tokenizer.cli train \
  --text "low lower newest widest" \
  --num-merges 10 \
  --model-out model.json
```

编码文本：

```bash
python -m bpe_tokenizer.cli encode --model model.json --text "lower newest"
```

解码 token id：

```bash
python -m bpe_tokenizer.cli decode --model model.json --ids 1 2 3 4
```

## 解码说明

- `decode(encode(x))` 设计为在所有符号可识别且空白切分一致时，重建原文本。
- 若出现未知符号，输出中会出现 `<unk>` 作为独立词。

## 测试

```bash
python -m pytest -q
```

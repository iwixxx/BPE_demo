from bpe_tokenizer.tokenizer import BPETokenizer


def test_merges_count() -> None:
    tokenizer = BPETokenizer(num_merges=2)
    tokenizer.train(texts=["aa aa aa"])
    assert len(tokenizer.merges) == 2


def test_encode_deterministic() -> None:
    tokenizer = BPETokenizer(num_merges=5)
    tokenizer.train(texts=["hello hello"])
    assert tokenizer.encode("hello") == tokenizer.encode("hello")


def test_decode_round_trip() -> None:
    tokenizer = BPETokenizer(num_merges=10)
    tokenizer.train(texts=["hello world"])
    text = "hello world"
    assert tokenizer.decode(tokenizer.encode(text)) == text

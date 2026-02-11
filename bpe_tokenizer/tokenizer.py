import json
from collections import defaultdict


class BPETokenizer:
    """教学型 BPE 分词器，支持训练/编码/解码。

    该实现遵循经典的词级 BPE：
    - 按空白切分统计词频。
    - 每个词初始化为字符序列并追加词尾标记。
    - 反复合并出现频率最高的相邻对。
    - 采用确定性的平局处理（按字典序）。
    """

    def __init__(
        self,
        vocab_size: int | None = None,
        num_merges: int | None = None,
        end_of_word: str = "</w>",
        unk_token: str = "<unk>",
        pad_token: str | None = None,
    ) -> None:
        """创建分词器配置（此处不进行训练）。

        Args:
            vocab_size: 当词表大小达到该值时停止。
            num_merges: 合并次数达到该值时停止。
            end_of_word: 用于防止跨词合并的词尾标记。
            unk_token: 未知符号使用的 token。
            pad_token: 可选的 padding token。

        Notes:
            `vocab_size` 与 `num_merges` 都是可选的；如果二者都为 None，
            训练只会构建初始词表（不进行合并）。
        """
        if pad_token is not None and pad_token == unk_token:
            raise ValueError("pad_token and unk_token must be different.")

        self.vocab_size = vocab_size
        self.num_merges = num_merges
        self.end_of_word = end_of_word
        self.unk_token = unk_token
        self.pad_token = pad_token

        # 特殊 token 保持在词表最前面。
        self.special_tokens: list[str] = [unk_token]
        if pad_token is not None:
            self.special_tokens.append(pad_token)

        # 合并规则以有序对存储：[("l", "o"), ("lo", "w"), ...]
        self.merges: list[tuple[str, str]] = []

        # 这些在训练或加载后填充。
        self.token_to_id: dict[str, int] = {}
        self.id_to_token: list[str] = []
        self._is_trained = False

    @property
    def unk_id(self) -> int:
        """返回 <unk> 的 id。使用 .get 可在未训练时安全返回默认值。"""
        return self.token_to_id.get(self.unk_token, 0)

    def train(
        self,
        texts: list[str] | None = None,
        text_file: str | None = None,
    ) -> "BPETokenizer":
        """训练 BPE 合并规则并构建最终的 token->id 映射。

        Args:
            texts: 文本字符串列表；每个字符串可包含多个词。
            text_file: 可选的 .txt 文件路径（每行一个文档）。

        Returns:
            返回 self，因此可以写 `tokenizer = BPETokenizer(...).train(...)`。

        边界情况:
            - 如果两个输入都为 None，会抛出 ValueError。
            - 如果初始符号已满足 vocab_size，将不执行合并。

        复杂度（粗略）:
            令 W 为不同词的数量，L 为平均词长。
            每次合并都会扫描所有符号序列，总代价约为 O(num_merges * W * L)。
        """
        if texts is None and text_file is None:
            raise ValueError("Provide texts or text_file for training.")

        file_texts: list[str] = []
        if text_file is not None:
            # `with open(...) as f` 是上下文管理器，会在退出时自动关闭文件。
            with open(text_file, "r", encoding="utf-8") as f:
                # 列表推导式构建新列表；`if line.strip()` 过滤空行。
                file_texts = [line.strip() for line in f if line.strip()]

        if texts is None:
            texts = []

        # `list(texts)` 创建浅拷贝；`+` 连接两个列表。
        all_texts = list(texts) + file_texts

        word_counts = self._count_words(all_texts)

        # 构建初始词表：tuple(symbols) -> count
        vocab: dict[tuple[str, ...], int] = {}
        for word, count in word_counts.items():
            symbols = self._word_to_symbols(word)
            # 元组是可哈希的，因此可以作为字典键。
            key = tuple(symbols)
            vocab[key] = vocab.get(key, 0) + count

        # 如果 vocab_size 已满足，仍然构建 id 映射并返回。
        if self.vocab_size is not None:
            symbol_count = len(self._get_symbol_set(vocab)) + len(self.special_tokens)
            if symbol_count >= self.vocab_size:
                self._build_token_mappings(vocab)
                return self

        # BPE 主循环。
        while True:
            pair_counts = self._get_pair_counts(vocab)
            if not pair_counts:
                break

            best_pair = self._select_best_pair(pair_counts)
            vocab = self._merge_vocab(best_pair, vocab)
            self.merges.append(best_pair)

            if self.num_merges is not None and len(self.merges) >= self.num_merges:
                break

            if self.vocab_size is not None:
                symbol_count = len(self._get_symbol_set(vocab)) + len(self.special_tokens)
                if symbol_count >= self.vocab_size:
                    break

        self._build_token_mappings(vocab)
        return self

    def encode(self, text: str) -> list[int]:
        """将文本编码为 token id。

        先用空白切分，再按顺序应用合并规则。

        Args:
            text: 输入字符串。

        Returns:
            token id 列表（int）。

        Notes:
            未知符号回退到 <unk>。
        """
        if not self._is_trained:
            raise ValueError("Tokenizer is not trained or loaded.")

        token_ids: list[int] = []
        for word in text.split():
            # 对每个词应用所有合并规则得到最终符号序列。
            for token in self._encode_word(word):
                token_id = self.token_to_id.get(token, self.unk_id)
                token_ids.append(token_id)

        return token_ids

    def decode(self, token_ids: list[int]) -> str:
        """将 token id 解码回字符串。

        Args:
            token_ids: 整数 id 列表。

        Returns:
            解码后的字符串。如果出现 <unk>，会保留为独立的词。

        Notes:
            该“基础版”解码通过 end_of_word 重建词边界。
            若出现未知符号，输出可能与原文不同。
        """
        if not self._is_trained:
            raise ValueError("Tokenizer is not trained or loaded.")

        tokens: list[str] = []
        for token_id in token_ids:
            if 0 <= token_id < len(self.id_to_token):
                tokens.append(self.id_to_token[token_id])
            else:
                tokens.append(self.unk_token)

        words: list[str] = []
        current_word = ""

        for token in tokens:
            if token == self.unk_token:
                if current_word:
                    words.append(current_word)
                    current_word = ""
                words.append(self.unk_token)
                continue

            if token.endswith(self.end_of_word):
                # 负索引用于去掉词尾标记。
                piece = token[: -len(self.end_of_word)]
                current_word += piece
                words.append(current_word)
                current_word = ""
            else:
                current_word += token

        if current_word:
            words.append(current_word)

        return " ".join(words)

    def save(self, path: str) -> None:
        """将训练好的分词器保存为 JSON 文件。"""
        if not self._is_trained:
            raise ValueError("Train or load a tokenizer before saving.")

        data = {
            "vocab_size": self.vocab_size,
            "num_merges": self.num_merges,
            "end_of_word": self.end_of_word,
            "unk_token": self.unk_token,
            "pad_token": self.pad_token,
            # JSON 不支持元组，因此将 pair 以列表保存。
            "merges": [list(pair) for pair in self.merges],
            "id_to_token": self.id_to_token,
        }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=True, indent=2)

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        """加载由 `save` 保存的分词器。"""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        tokenizer = cls(
            vocab_size=data.get("vocab_size"),
            num_merges=data.get("num_merges"),
            end_of_word=data["end_of_word"],
            unk_token=data["unk_token"],
            pad_token=data.get("pad_token"),
        )

        tokenizer.merges = [tuple(pair) for pair in data["merges"]]
        tokenizer.id_to_token = list(data["id_to_token"])
        # 字典推导式配合 enumerate 构建 token -> id 映射。
        tokenizer.token_to_id = {
            token: i for i, token in enumerate(tokenizer.id_to_token)
        }
        tokenizer._is_trained = True
        return tokenizer

    def _count_words(self, texts: list[str]) -> dict[str, int]:
        """使用空白切分统计词频。"""
        word_counts: dict[str, int] = {}
        for text in texts:
            # 不带参数的 str.split() 会按任意空白切分。
            for word in text.split():
                word_counts[word] = word_counts.get(word, 0) + 1
        return word_counts

    def _word_to_symbols(self, word: str) -> list[str]:
        """把词切成字符并追加词尾标记。"""
        # list(word) 会把字符串变成单字符字符串列表。
        return list(word) + [self.end_of_word]

    def _get_pair_counts(
        self, vocab: dict[tuple[str, ...], int]
    ) -> dict[tuple[str, str], int]:
        """统计相邻符号对的频次，并按词频加权。"""
        pair_counts: dict[tuple[str, str], int] = defaultdict(int)
        for symbols, count in vocab.items():
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                pair_counts[pair] += count
        return dict(pair_counts)

    def _select_best_pair(
        self, pair_counts: dict[tuple[str, str], int]
    ) -> tuple[str, str]:
        """选择频次最高的符号对（并列按字典序）。"""
        max_count = max(pair_counts.values())
        # 列表推导式只保留达到最大计数的 pair。
        best_pairs = [pair for pair, count in pair_counts.items() if count == max_count]
        return min(best_pairs)

    def _merge_vocab(
        self, pair: tuple[str, str], vocab: dict[tuple[str, ...], int]
    ) -> dict[tuple[str, ...], int]:
        """在整个词表上合并该 pair，并返回新词表。"""
        merged_symbol = "".join(pair)
        new_vocab: dict[tuple[str, ...], int] = {}

        for symbols, count in vocab.items():
            new_symbols: list[str] = []
            i = 0
            # while 循环能显式控制索引。
            while i < len(symbols):
                if (
                    i < len(symbols) - 1
                    and symbols[i] == pair[0]
                    and symbols[i + 1] == pair[1]
                ):
                    new_symbols.append(merged_symbol)
                    i += 2
                else:
                    new_symbols.append(symbols[i])
                    i += 1

            key = tuple(new_symbols)
            new_vocab[key] = new_vocab.get(key, 0) + count

        return new_vocab

    def _get_symbol_set(self, vocab: dict[tuple[str, ...], int]) -> set[str]:
        """返回词表中所有符号的集合。"""
        symbols: set[str] = set()
        for word_symbols in vocab:
            symbols.update(word_symbols)
        return symbols

    def _build_token_mappings(self, vocab: dict[tuple[str, ...], int]) -> None:
        """从最终词表构建 token_to_id 与 id_to_token。"""
        symbols = self._get_symbol_set(vocab)
        # 如特殊 token 已出现，先移除以避免重复。
        symbols = symbols.difference(self.special_tokens)

        sorted_symbols = sorted(symbols)
        # 列表拼接把特殊 token 放在最前面。
        self.id_to_token = list(self.special_tokens) + sorted_symbols

        # 字典推导式 + enumerate 构建 token -> id 映射。
        self.token_to_id = {
            token: i for i, token in enumerate(self.id_to_token)
        }
        self._is_trained = True

    def _merge_symbols_once(
        self, symbols: list[str], pair: tuple[str, str]
    ) -> list[str]:
        """对单个符号列表应用一次合并。"""
        merged_symbol = "".join(pair)
        new_symbols: list[str] = []
        i = 0
        while i < len(symbols):
            if (
                i < len(symbols) - 1
                and symbols[i] == pair[0]
                and symbols[i + 1] == pair[1]
            ):
                new_symbols.append(merged_symbol)
                i += 2
            else:
                new_symbols.append(symbols[i])
                i += 1
        return new_symbols

    def _encode_word(self, word: str) -> list[str]:
        """对一个词应用全部合并并返回最终符号列表。"""
        symbols = self._word_to_symbols(word)
        for pair in self.merges:
            symbols = self._merge_symbols_once(symbols, pair)
        return symbols

import json
from collections import defaultdict


class BPETokenizer:
    """Educational BPE tokenizer with train/encode/decode.

    This implementation follows classic word-level BPE:
    - Count words by whitespace.
    - Initialize each word as characters plus an end-of-word marker.
    - Repeatedly merge the most frequent adjacent pair.
    - Use a deterministic tie-breaker (lexicographic order).
    """

    def __init__(
        self,
        vocab_size: int | None = None,
        num_merges: int | None = None,
        end_of_word: str = "</w>",
        unk_token: str = "<unk>",
        pad_token: str | None = None,
    ) -> None:
        """Create a tokenizer configuration (no training happens here).

        Args:
            vocab_size: Stop when the vocabulary size reaches this value.
            num_merges: Stop after this many merges.
            end_of_word: Marker to prevent merges across words.
            unk_token: Token used for unknown symbols.
            pad_token: Optional padding token.

        Notes:
            `vocab_size` and `num_merges` are both optional; if both are None,
            training will only build the initial vocabulary (no merges).
        """
        if pad_token is not None and pad_token == unk_token:
            raise ValueError("pad_token and unk_token must be different.")

        self.vocab_size = vocab_size
        self.num_merges = num_merges
        self.end_of_word = end_of_word
        self.unk_token = unk_token
        self.pad_token = pad_token

        # Special tokens are kept at the front of the vocabulary.
        self.special_tokens: list[str] = [unk_token]
        if pad_token is not None:
            self.special_tokens.append(pad_token)

        # Merges are stored as ordered pairs: [("l", "o"), ("lo", "w"), ...]
        self.merges: list[tuple[str, str]] = []

        # These are filled after training or loading.
        self.token_to_id: dict[str, int] = {}
        self.id_to_token: list[str] = []
        self._is_trained = False

    @property
    def unk_id(self) -> int:
        """Return the id for <unk>. This uses .get to stay safe if untrained."""
        return self.token_to_id.get(self.unk_token, 0)

    def train(
        self,
        texts: list[str] | None = None,
        text_file: str | None = None,
    ) -> "BPETokenizer":
        """Train BPE merges and build the final token-to-id mapping.

        Args:
            texts: A list of text strings; each string may contain many words.
            text_file: Optional path to a .txt file (one document per line).

        Returns:
            self, so you can write `tokenizer = BPETokenizer(...).train(...)`.

        Edge cases:
            - If both inputs are None, a ValueError is raised.
            - If vocab_size is already satisfied by the initial symbols,
              no merges are performed.

        Complexity (rough):
            Let W be the number of unique words and L be average word length.
            Each merge scans all symbol sequences, so cost is ~O(num_merges * W * L).
        """
        if texts is None and text_file is None:
            raise ValueError("Provide texts or text_file for training.")

        file_texts: list[str] = []
        if text_file is not None:
            # `with open(...) as f` is a context manager that auto-closes the file.
            with open(text_file, "r", encoding="utf-8") as f:
                # List comprehension builds a new list; `if line.strip()` filters blanks.
                file_texts = [line.strip() for line in f if line.strip()]

        if texts is None:
            texts = []

        # `list(texts)` makes a shallow copy; + concatenates two lists.
        all_texts = list(texts) + file_texts

        word_counts = self._count_words(all_texts)

        # Build the initial vocabulary: tuple(symbols) -> count
        vocab: dict[tuple[str, ...], int] = {}
        for word, count in word_counts.items():
            symbols = self._word_to_symbols(word)
            # Tuples are hashable, so they can be dictionary keys.
            key = tuple(symbols)
            vocab[key] = vocab.get(key, 0) + count

        # If vocab_size is already satisfied, we still build ids and return.
        if self.vocab_size is not None:
            symbol_count = len(self._get_symbol_set(vocab)) + len(self.special_tokens)
            if symbol_count >= self.vocab_size:
                self._build_token_mappings(vocab)
                return self

        # Main BPE loop.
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
        """Encode a text into token ids.

        This uses simple whitespace splitting, then applies merges in order.

        Args:
            text: Input string.

        Returns:
            List of token ids (ints).

        Notes:
            Unknown symbols fall back to <unk>.
        """
        if not self._is_trained:
            raise ValueError("Tokenizer is not trained or loaded.")

        token_ids: list[int] = []
        for word in text.split():
            # For each word, apply all merges to get final symbols.
            for token in self._encode_word(word):
                token_id = self.token_to_id.get(token, self.unk_id)
                token_ids.append(token_id)

        return token_ids

    def decode(self, token_ids: list[int]) -> str:
        """Decode token ids back into a string.

        Args:
            token_ids: List of integer ids.

        Returns:
            A decoded string. If <unk> appears, it is preserved as its own word.

        Notes:
            This "basic" decode reconstructs word boundaries using end_of_word.
            If unknown symbols appear, the output may differ from the original.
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
                # Negative slicing removes the end-of-word marker.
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
        """Save the trained tokenizer to a JSON file."""
        if not self._is_trained:
            raise ValueError("Train or load a tokenizer before saving.")

        data = {
            "vocab_size": self.vocab_size,
            "num_merges": self.num_merges,
            "end_of_word": self.end_of_word,
            "unk_token": self.unk_token,
            "pad_token": self.pad_token,
            # JSON does not know tuples, so we store pairs as lists.
            "merges": [list(pair) for pair in self.merges],
            "id_to_token": self.id_to_token,
        }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=True, indent=2)

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        """Load a tokenizer saved by `save`."""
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
        # Dict comprehension uses enumerate to map token -> id.
        tokenizer.token_to_id = {
            token: i for i, token in enumerate(tokenizer.id_to_token)
        }
        tokenizer._is_trained = True
        return tokenizer

    def _count_words(self, texts: list[str]) -> dict[str, int]:
        """Count word frequencies using whitespace splitting."""
        word_counts: dict[str, int] = {}
        for text in texts:
            # str.split() without arguments splits on any whitespace.
            for word in text.split():
                word_counts[word] = word_counts.get(word, 0) + 1
        return word_counts

    def _word_to_symbols(self, word: str) -> list[str]:
        """Split a word into characters plus end-of-word."""
        # list(word) turns a string into a list of single-character strings.
        return list(word) + [self.end_of_word]

    def _get_pair_counts(
        self, vocab: dict[tuple[str, ...], int]
    ) -> dict[tuple[str, str], int]:
        """Count adjacent symbol pairs, weighted by word frequency."""
        pair_counts: dict[tuple[str, str], int] = defaultdict(int)
        for symbols, count in vocab.items():
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                pair_counts[pair] += count
        return dict(pair_counts)

    def _select_best_pair(
        self, pair_counts: dict[tuple[str, str], int]
    ) -> tuple[str, str]:
        """Pick the most frequent pair (tie-break by lexicographic order)."""
        max_count = max(pair_counts.values())
        # List comprehension selects only the pairs with the max count.
        best_pairs = [pair for pair, count in pair_counts.items() if count == max_count]
        return min(best_pairs)

    def _merge_vocab(
        self, pair: tuple[str, str], vocab: dict[tuple[str, ...], int]
    ) -> dict[tuple[str, ...], int]:
        """Merge a pair across the entire vocab and return a new vocab."""
        merged_symbol = "".join(pair)
        new_vocab: dict[tuple[str, ...], int] = {}

        for symbols, count in vocab.items():
            new_symbols: list[str] = []
            i = 0
            # A while-loop gives explicit control over the index.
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
        """Return the set of all symbols in the vocab."""
        symbols: set[str] = set()
        for word_symbols in vocab:
            symbols.update(word_symbols)
        return symbols

    def _build_token_mappings(self, vocab: dict[tuple[str, ...], int]) -> None:
        """Build token_to_id and id_to_token from the final vocab."""
        symbols = self._get_symbol_set(vocab)
        # Remove special tokens if they appear, to avoid duplicates.
        symbols = symbols.difference(self.special_tokens)

        sorted_symbols = sorted(symbols)
        # List concatenation keeps special tokens at the front.
        self.id_to_token = list(self.special_tokens) + sorted_symbols

        # Dict comprehension + enumerate builds token -> id mapping.
        self.token_to_id = {
            token: i for i, token in enumerate(self.id_to_token)
        }
        self._is_trained = True

    def _merge_symbols_once(
        self, symbols: list[str], pair: tuple[str, str]
    ) -> list[str]:
        """Apply a single merge pair to one symbol list."""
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
        """Apply all merges to one word and return the final symbol list."""
        symbols = self._word_to_symbols(word)
        for pair in self.merges:
            symbols = self._merge_symbols_once(symbols, pair)
        return symbols

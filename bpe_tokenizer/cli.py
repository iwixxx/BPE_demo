import argparse

from .tokenizer import BPETokenizer


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser.

    argparse builds a tree of commands and options for us, so we do not need
    to parse sys.argv by hand.
    """
    parser = argparse.ArgumentParser(description="Educational BPE tokenizer CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train a BPE model")
    train_parser.add_argument(
        "--text",
        action="append",
        default=[],
        help="Training text (can be repeated)",
    )
    train_parser.add_argument("--text-file", help="Path to a .txt training file")
    train_parser.add_argument("--vocab-size", type=int, help="Target vocab size")
    train_parser.add_argument("--num-merges", type=int, help="Number of merges")
    train_parser.add_argument("--model-out", required=True, help="Output JSON file")
    train_parser.add_argument("--end-of-word", default="</w>")
    train_parser.add_argument("--unk-token", default="<unk>")
    train_parser.add_argument("--pad-token", default=None)

    encode_parser = subparsers.add_parser("encode", help="Encode text")
    encode_parser.add_argument("--model", required=True)
    encode_parser.add_argument("--text", required=True)

    decode_parser = subparsers.add_parser("decode", help="Decode token ids")
    decode_parser.add_argument("--model", required=True)
    decode_parser.add_argument("--ids", nargs="+", required=True)

    return parser


def main() -> None:
    """Entry point for the CLI."""
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "train":
        if not args.text and args.text_file is None:
            raise SystemExit("Provide --text or --text-file for training.")

        tokenizer = BPETokenizer(
            vocab_size=args.vocab_size,
            num_merges=args.num_merges,
            end_of_word=args.end_of_word,
            unk_token=args.unk_token,
            pad_token=args.pad_token,
        )
        tokenizer.train(texts=args.text, text_file=args.text_file)
        tokenizer.save(args.model_out)
        print(f"Saved model to {args.model_out}")
        print(f"Merges learned: {len(tokenizer.merges)}")

    elif args.command == "encode":
        tokenizer = BPETokenizer.load(args.model)
        token_ids = tokenizer.encode(args.text)
        print(" ".join(str(token_id) for token_id in token_ids))

    elif args.command == "decode":
        tokenizer = BPETokenizer.load(args.model)
        token_ids = [int(value) for value in args.ids]
        print(tokenizer.decode(token_ids))


if __name__ == "__main__":
    main()

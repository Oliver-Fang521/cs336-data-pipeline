from __future__ import annotations

import argparse
import json
import multiprocessing
from pathlib import Path

import numpy as np
from tqdm import tqdm


_TOKENIZER = None


def load_tokenizer(tokenizer_dir: str | None):
    if tokenizer_dir:
        from transformers import GPT2TokenizerFast

        tokenizer_path = Path(tokenizer_dir)
        return GPT2TokenizerFast(
            vocab_file=str(tokenizer_path / "vocab.json"),
            merges_file=str(tokenizer_path / "merges.txt"),
        )

    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained("gpt2")


def init_worker(tokenizer_dir: str | None) -> None:
    global _TOKENIZER
    _TOKENIZER = load_tokenizer(tokenizer_dir)


def extract_text(line: str, text_field: str) -> str:
    line = line.rstrip("\n")
    if not line:
        return ""
    try:
        record = json.loads(line)
    except json.JSONDecodeError:
        return line
    if isinstance(record, dict) and text_field in record:
        return str(record[text_field])
    return line


def tokenize_line_and_add_eos(args: tuple[str, str]) -> list[int]:
    line, text_field = args
    text = extract_text(line, text_field)
    if not text:
        return []
    return _TOKENIZER.encode(text) + [_TOKENIZER.eos_token_id]


def main() -> None:
    parser = argparse.ArgumentParser(description="Tokenize filtered text with the GPT-2 tokenizer.")
    parser.add_argument("--input-path", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--tokenizer-dir", default=None)
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--num-workers", type=int, default=multiprocessing.cpu_count())
    parser.add_argument("--chunksize", type=int, default=100)
    args = parser.parse_args()

    input_path = Path(args.input_path)
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with input_path.open() as f:
        lines = f.readlines()

    if args.num_workers <= 1:
        init_worker(args.tokenizer_dir)
        results = [
            tokenize_line_and_add_eos((line, args.text_field))
            for line in tqdm(lines, total=len(lines), desc="Tokenizing lines")
        ]
    else:
        with multiprocessing.Pool(
            args.num_workers,
            initializer=init_worker,
            initargs=(args.tokenizer_dir,),
        ) as pool:
            results = list(
                tqdm(
                    pool.imap(
                        tokenize_line_and_add_eos,
                        ((line, args.text_field) for line in lines),
                        chunksize=args.chunksize,
                    ),
                    total=len(lines),
                    desc="Tokenizing lines",
                )
            )

    all_ids = [token_id for result in results for token_id in result]
    print(f"Tokenized and encoded {input_path} into {len(all_ids)} tokens")
    ids_array = np.array(all_ids, dtype=np.uint16)
    ids_array.tofile(output_path)
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()

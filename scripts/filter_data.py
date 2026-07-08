from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import hashlib
import json
import os
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import tldextract
from fastwarc.warc import ArchiveIterator, WarcRecordType
from tqdm import tqdm

from tests.adapters import run_classify_quality, run_gopher_quality_filter


END_OF_TEXT = 50256
DEFAULT_INPUT_DIR = "/shared-data/english-wet-data"
DEFAULT_OUTPUT_DIR = "data/filtered_lm_data"


def _header_dict(headers: Any) -> dict[str, str]:
    return {key.lower(): value for key, value in headers}


def _normalize_for_dedup(text: str) -> str:
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(char for char in text if unicodedata.category(char) != "Mn")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = text.replace("\ufeff", "")
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    lines = []
    for line_idx, raw_line in enumerate(text.splitlines()):
        line = raw_line.strip()
        if not line:
            continue
        lowered = line.lower()
        if line_idx > 0 and (
            lowered in {"menu", "search", "contact", "home", "login", "register", "subscribe", "working..."}
            or lowered.startswith("skip to ")
            or lowered.startswith("aller au contenu")
            or lowered.startswith("fermer ")
            or lowered.startswith("rechercher")
            or lowered.startswith("copyright ")
        ):
            continue
        lines.append(line)
    return "\n".join(lines).strip()


def _domain_from_url(url: str, extractor: tldextract.TLDExtract) -> str:
    parts = extractor(url)
    return parts.top_domain_under_public_suffix or parts.fqdn or ""


def _looks_like_bad_domain(domain: str) -> bool:
    if not domain:
        return False
    suspicious = (
        ".cn",
        ".ru",
        ".top",
        ".xyz",
        ".click",
        ".loan",
        ".work",
        ".zip",
    )
    return domain.endswith(suspicious)


def _latin_alpha_ratio(text: str) -> float:
    alpha_chars = [char for char in text if char.isalpha()]
    if not alpha_chars:
        return 0.0
    latin_chars = [char for char in alpha_chars if "a" <= char.lower() <= "z"]
    return len(latin_chars) / len(alpha_chars)


def _record_filter_reason(text: str, url: str, domain: str, min_chars: int, max_chars: int) -> str | None:
    if len(text) < min_chars:
        return "too_short"
    if len(text) > max_chars:
        return "too_long"
    if _latin_alpha_ratio(text) < 0.70:
        return "non_english"
    if _looks_like_bad_domain(domain):
        return "bad_domain"
    if not run_gopher_quality_filter(text):
        return "gopher"
    quality_label, quality_confidence = run_classify_quality(text)
    if quality_label != "wiki" and quality_confidence >= 0.75:
        return "quality"
    lowered = text.lower()
    if lowered.count("copyright") >= 5 or lowered.count("all rights reserved") >= 3:
        return "boilerplate"
    if re.search(r"\b(?:login|register|subscribe|privacy policy|terms of use)\b", lowered) and len(text) < 1200:
        return "short_boilerplate"
    if "http://" in lowered or "https://" in lowered:
        url_like = lowered.count("http://") + lowered.count("https://")
        if url_like / max(1, len(text.split())) > 0.03:
            return "too_many_urls"
    return None


def process_single_wet_file(
    input_path: str,
    output_path: str,
    min_chars: int,
    max_chars: int,
) -> dict[str, Any]:
    extractor = tldextract.TLDExtract(cache_dir=False, suffix_list_urls=())
    stats: Counter[str] = Counter()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    error: str | None = None
    try:
        with gzip.open(input_path, "rb") as input_stream, output.open("w") as output_stream:
            for record in ArchiveIterator(input_stream):
                if record.record_type != WarcRecordType.conversion:
                    continue
                stats["seen"] += 1
                headers = _header_dict(record.headers)
                url = headers.get("warc-target-uri", "")
                domain = _domain_from_url(url, extractor)
                payload = record.reader.read()
                text = _clean_text(payload.decode("utf-8", errors="replace"))
                reason = _record_filter_reason(text, url, domain, min_chars, max_chars)
                if reason is not None:
                    stats[f"discard_{reason}"] += 1
                    continue

                stats["kept_before_global_dedup"] += 1
                output_stream.write(json.dumps({"url": url, "domain": domain, "text": text}, ensure_ascii=False) + "\n")
    except (EOFError, OSError) as exc:
        stats["discard_file_read_error"] += 1
        error = str(exc)

    return {"input_path": input_path, "output_path": str(output), "stats": dict(stats), "error": error}


def _load_tokenizer(tokenizer_dir: str | None):
    if tokenizer_dir:
        from transformers import GPT2TokenizerFast

        tokenizer_path = Path(tokenizer_dir)
        return GPT2TokenizerFast(
            vocab_file=str(tokenizer_path / "vocab.json"),
            merges_file=str(tokenizer_path / "merges.txt"),
        )

    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained("gpt2")


def merge_and_tokenize(
    shard_paths: list[Path],
    output_dir: Path,
    tokenizer_dir: str | None,
    max_examples: int | None,
    max_tokens: int | None,
) -> dict[str, Any]:
    output_jsonl = output_dir / "filtered_text.jsonl"
    output_bin = output_dir / "filtered_gpt2.bin"
    tokenizer = _load_tokenizer(tokenizer_dir)

    stats: Counter[str] = Counter()
    seen_hashes: set[str] = set()
    token_chunks: list[int] = []

    with output_jsonl.open("w") as jsonl_out:
        for shard_path in shard_paths:
            with shard_path.open() as shard:
                for line in shard:
                    record = json.loads(line)
                    text = record["text"]
                    dedup_hash = hashlib.sha256(_normalize_for_dedup(text).encode("utf-8")).hexdigest()
                    if dedup_hash in seen_hashes:
                        stats["discard_exact_document_duplicate"] += 1
                        continue
                    seen_hashes.add(dedup_hash)

                    token_ids = tokenizer.encode(text)
                    if not token_ids:
                        stats["discard_empty_after_tokenization"] += 1
                        continue
                    if max_tokens is not None and len(token_chunks) + len(token_ids) + 1 > max_tokens:
                        stats["stopped_at_max_tokens"] += 1
                        break

                    jsonl_out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    token_chunks.extend(token_ids)
                    token_chunks.append(END_OF_TEXT)
                    stats["kept_after_global_dedup"] += 1
                    stats["tokens"] += len(token_ids) + 1

                    if max_examples is not None and stats["kept_after_global_dedup"] >= max_examples:
                        stats["stopped_at_max_examples"] += 1
                        break
            if (
                (max_examples is not None and stats["kept_after_global_dedup"] >= max_examples)
                or (max_tokens is not None and stats["stopped_at_max_tokens"])
            ):
                break

    np.asarray(token_chunks, dtype=np.uint16).tofile(output_bin)
    return {
        "filtered_text_jsonl": str(output_jsonl),
        "filtered_gpt2_bin": str(output_bin),
        "merge_stats": dict(stats),
    }


def discover_wet_files(input_dir: Path, max_files: int | None) -> list[Path]:
    if input_dir.is_file():
        files = [input_dir]
    else:
        files = sorted(input_dir.glob("*.warc.wet.gz"))
        if not files:
            files = sorted(input_dir.rglob("*.warc.wet.gz"))
    if max_files is not None:
        files = files[:max_files]
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter Common Crawl WET files into GPT-2-tokenized LM data.")
    parser.add_argument("--input-dir", default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--num-workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--min-chars", type=int, default=250)
    parser.add_argument("--max-chars", type=int, default=80_000)
    parser.add_argument("--tokenizer-dir", default=None)
    args = parser.parse_args()

    start_time = time.time()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    shard_dir = output_dir / "shards"
    output_dir.mkdir(parents=True, exist_ok=True)
    shard_dir.mkdir(parents=True, exist_ok=True)

    wet_files = discover_wet_files(input_dir, args.max_files)
    if not wet_files:
        raise FileNotFoundError(f"No .warc.wet.gz files found under {input_dir}")

    worker_results: list[dict[str, Any]] = []
    worker_stats: Counter[str] = Counter()
    if args.num_workers <= 1:
        for wet_file in tqdm(wet_files, desc="Filtering WET files"):
            shard_path = shard_dir / f"{wet_file.name}.jsonl"
            result = process_single_wet_file(
                str(wet_file),
                str(shard_path),
                args.min_chars,
                args.max_chars,
            )
            worker_results.append(result)
            worker_stats.update(result["stats"])
    else:
        futures = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.num_workers) as executor:
            for wet_file in wet_files:
                shard_path = shard_dir / f"{wet_file.name}.jsonl"
                futures.append(
                    executor.submit(
                        process_single_wet_file,
                        str(wet_file),
                        str(shard_path),
                        args.min_chars,
                        args.max_chars,
                    )
                )

            for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="Filtering WET files"):
                result = future.result()
                worker_results.append(result)
                worker_stats.update(result["stats"])

    merge_result = merge_and_tokenize(
        shard_paths=sorted(Path(result["output_path"]) for result in worker_results),
        output_dir=output_dir,
        tokenizer_dir=args.tokenizer_dir,
        max_examples=args.max_examples,
        max_tokens=args.max_tokens,
    )

    runtime_seconds = time.time() - start_time
    report = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "num_input_files": len(wet_files),
        "num_workers": args.num_workers,
        "runtime_seconds": runtime_seconds,
        "worker_stats": dict(worker_stats),
        **merge_result,
    }
    report_path = output_dir / "filter_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))

    print(json.dumps(report, indent=2, ensure_ascii=False))
    if len(wet_files) > 0:
        seconds_per_file = runtime_seconds / len(wet_files)
        print(f"Seconds per WET file: {seconds_per_file:.2f}")
        print(f"Estimated seconds for 2,500 WET files: {seconds_per_file * 2500:.2f}")


if __name__ == "__main__":
    main()

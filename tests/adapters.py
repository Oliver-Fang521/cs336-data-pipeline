from __future__ import annotations

import hashlib
import itertools
import os
import re
import unicodedata
from pathlib import Path
from typing import Any

import fasttext
import mmh3
from resiliparse.extract.html2text import extract_plain_text
from resiliparse.parse.encoding import detect_encoding

_LANGID_MODEL = None
_NSFW_MODEL = None
_TOXIC_MODEL = None


def run_extract_text_from_html_bytes(html_bytes: bytes) -> str | None:
    try:
        html = html_bytes.decode("utf-8")
    except UnicodeDecodeError:
        encoding = detect_encoding(html_bytes)
        html = html_bytes.decode(encoding, errors="replace")
    return extract_plain_text(html)


def run_identify_language(text: str) -> tuple[Any, float]:
    global _LANGID_MODEL
    if _LANGID_MODEL is None:
        model_path = Path("lid.176.bin")
        if not model_path.exists():
            model_path = Path("/shared-data/classifiers/lid.176.bin")
        _LANGID_MODEL = fasttext.load_model(str(model_path))

    labels, scores = _LANGID_MODEL.predict(text.replace("\n", " "), k=1)
    language = labels[0].removeprefix("__label__")
    return language, float(scores[0])


def run_mask_emails(text: str) -> tuple[str, int]:
    email_pattern = re.compile(r"\b[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+\b")
    return email_pattern.subn("|||EMAIL_ADDRESS|||", text)


def run_mask_phone_numbers(text: str) -> tuple[str, int]:
    phone_pattern = re.compile(
        r"""
        (?<!\d)
        (?:\+?1[\s.-]*)?
        (?:
            \(\d{3}\)[\s.-]* |
            \d{3}[\s.-]+
        )
        \d{3}[\s.-]*\d{4}
        (?!\d)
        |
        (?<!\d)\d{10}(?!\d)
        """,
        re.VERBOSE,
    )
    return phone_pattern.subn("|||PHONE_NUMBER|||", text)


def run_mask_ips(text: str) -> tuple[str, int]:
    octet = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
    ip_pattern = re.compile(rf"(?<![\d.]){octet}\.{octet}\.{octet}\.{octet}(?!\d|\.\d)")
    return ip_pattern.subn("|||IP_ADDRESS|||", text)


def run_classify_nsfw(text: str) -> tuple[Any, float]:
    global _NSFW_MODEL
    if _NSFW_MODEL is None:
        model_path = Path("dolma_fasttext_nsfw_jigsaw_model.bin")
        if not model_path.exists():
            model_path = Path("/shared-data/classifiers/dolma_fasttext_nsfw_jigsaw_model.bin")
        _NSFW_MODEL = fasttext.load_model(str(model_path))

    labels, scores = _NSFW_MODEL.predict(text.replace("\n", " "), k=1)
    label = labels[0].removeprefix("__label__")
    score = max(0.0, min(1.0, float(scores[0])))
    return label, score


def run_classify_toxic_speech(text: str) -> tuple[Any, float]:
    global _TOXIC_MODEL
    if _TOXIC_MODEL is None:
        model_path = Path("dolma_fasttext_hatespeech_jigsaw_model.bin")
        if not model_path.exists():
            model_path = Path("/shared-data/classifiers/dolma_fasttext_hatespeech_jigsaw_model.bin")
        _TOXIC_MODEL = fasttext.load_model(str(model_path))

    labels, scores = _TOXIC_MODEL.predict(text.replace("\n", " "), k=1)
    label = labels[0].removeprefix("__label__")
    score = max(0.0, min(1.0, float(scores[0])))
    return label, score


def run_classify_quality(text: str) -> tuple[Any, float]:
    if not text or not text.strip():
        return "cc", 1.0

    words = re.findall(r"\b[\w'-]+\b", text.lower())
    if not words:
        return "cc", 1.0

    num_words = len(words)
    unique_ratio = len(set(words)) / num_words
    avg_word_len = sum(len(word) for word in words) / num_words
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    sentence_count = max(1, len(re.findall(r"[.!?](?:\s|$)", text)))
    avg_sentence_words = num_words / sentence_count

    boilerplate_terms = (
        "faq",
        "search",
        "register",
        "login",
        "log in",
        "memberlist",
        "usergroups",
        "powered by",
        "copyright",
        "all rights reserved",
        "forum index",
        "private messages",
    )
    scholarly_terms = (
        "published",
        "revision",
        "theory",
        "argument",
        "critique",
        "therefore",
        "however",
        "although",
        "according",
        "references",
        "bibliography",
    )

    lowered = text.lower()
    boilerplate_hits = sum(lowered.count(term) for term in boilerplate_terms)
    scholarly_hits = sum(lowered.count(term) for term in scholarly_terms)
    numbered_headings = sum(bool(re.match(r"^\d+(?:\.\d+)*\s+\w+", line)) for line in lines)

    repeated_neighbors = sum(a == b for a, b in zip(words, words[1:]))
    repeated_neighbor_rate = repeated_neighbors / max(1, num_words - 1)

    quality_score = 0.0
    quality_score += min(2.0, num_words / 1000)
    quality_score += 0.8 if 0.35 <= unique_ratio <= 0.85 else -0.5
    quality_score += 0.6 if 4.0 <= avg_word_len <= 8.0 else -0.6
    quality_score += 0.6 if 8 <= avg_sentence_words <= 45 else -0.4
    quality_score += min(1.5, scholarly_hits / 8)
    quality_score += min(1.0, numbered_headings / 5)
    quality_score -= min(2.5, boilerplate_hits / 2)
    quality_score -= min(1.0, repeated_neighbor_rate * 20)

    label = "wiki" if quality_score >= 1.25 else "cc"
    confidence = 1 / (1 + pow(2.718281828459045, -abs(quality_score - 1.25)))
    return label, float(max(0.0, min(1.0, confidence)))


def run_gopher_quality_filter(text: str) -> bool:
    words = re.findall(r"\b\w+\b", text)
    num_words = len(words)
    if num_words < 50 or num_words > 100_000:
        return False

    mean_word_length = sum(len(word) for word in words) / num_words
    if mean_word_length < 3 or mean_word_length > 10:
        return False

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines:
        ellipsis_lines = sum(line.endswith("...") for line in lines)
        if ellipsis_lines / len(lines) > 0.3:
            return False

    alphabetic_words = sum(any(char.isalpha() for char in word) for word in words)
    if alphabetic_words / num_words < 0.8:
        return False

    return True


def run_exact_line_deduplication(
    input_files: list[os.PathLike], output_directory: os.PathLike
):
    output_path = Path(output_directory)
    output_path.mkdir(parents=True, exist_ok=True)

    line_counts: dict[bytes, int] = {}
    for input_file in input_files:
        with open(input_file, "rb") as f:
            for line in f:
                line_hash = hashlib.sha1(line).digest()
                line_counts[line_hash] = line_counts.get(line_hash, 0) + 1

    for input_file in input_files:
        input_path = Path(input_file)
        with open(input_path, "rb") as src, open(output_path / input_path.name, "wb") as dst:
            for line in src:
                if line_counts[hashlib.sha1(line).digest()] == 1:
                    dst.write(line)


def run_minhash_deduplication(
    input_files: list[os.PathLike],
    num_hashes: int,
    num_bands: int,
    ngrams: int,
    jaccard_threshold: float,
    output_directory: os.PathLike,
):
    input_paths = sorted(Path(path) for path in input_files)
    output_path = Path(output_directory)
    output_path.mkdir(parents=True, exist_ok=True)

    def normalize(text: str) -> list[str]:
        text = unicodedata.normalize("NFD", text.lower())
        text = "".join(char for char in text if unicodedata.category(char) != "Mn")
        text = re.sub(r"[^\w\s]", " ", text)
        return re.sub(r"\s+", " ", text).strip().split()

    def make_ngrams(words: list[str]) -> set[str]:
        if not words:
            return set()
        if len(words) < ngrams:
            return {" ".join(words)}
        return {" ".join(words[i : i + ngrams]) for i in range(len(words) - ngrams + 1)}

    def minhash_signature(ngram_set: set[str]) -> tuple[int, ...]:
        if not ngram_set:
            return tuple([2**64 - 1] * num_hashes)
        signature = []
        for seed in range(num_hashes):
            signature.append(min(mmh3.hash64(ngram, seed=seed, signed=False)[0] for ngram in ngram_set))
        return tuple(signature)

    documents: list[bytes] = []
    ngram_sets: list[set[str]] = []
    signatures: list[tuple[int, ...]] = []
    for path in input_paths:
        content = path.read_bytes()
        documents.append(content)
        text = content.decode("utf-8", errors="replace")
        doc_ngrams = make_ngrams(normalize(text))
        ngram_sets.append(doc_ngrams)
        signatures.append(minhash_signature(doc_ngrams))

    rows_per_band = num_hashes // num_bands
    buckets: dict[tuple[int, tuple[int, ...]], list[int]] = {}
    for doc_idx, signature in enumerate(signatures):
        for band_idx in range(num_bands):
            start = band_idx * rows_per_band
            band = signature[start : start + rows_per_band]
            buckets.setdefault((band_idx, band), []).append(doc_idx)

    parent = list(range(len(input_paths)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        root_a = find(a)
        root_b = find(b)
        if root_a == root_b:
            return
        parent[max(root_a, root_b)] = min(root_a, root_b)

    candidate_pairs: set[tuple[int, int]] = set()
    for bucket_docs in buckets.values():
        if len(bucket_docs) > 1:
            candidate_pairs.update(tuple(sorted(pair)) for pair in itertools.combinations(bucket_docs, 2))

    for left, right in candidate_pairs:
        union_size = len(ngram_sets[left] | ngram_sets[right])
        similarity = 1.0 if union_size == 0 else len(ngram_sets[left] & ngram_sets[right]) / union_size
        if similarity >= jaccard_threshold:
            union(left, right)

    cluster_members: dict[int, list[int]] = {}
    for doc_idx in range(len(input_paths)):
        cluster_members.setdefault(find(doc_idx), []).append(doc_idx)
    keep = {min(members) for members in cluster_members.values()}

    for doc_idx in sorted(keep):
        (output_path / input_paths[doc_idx].name).write_bytes(documents[doc_idx])

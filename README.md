# CS336 Data Pipeline: Common Crawl Filtering for Language Models

This repository presents my Stanford CS336 Assignment 4 work as a data-engineering project for language model training. The project converts web crawl data into filtered, deduplicated, tokenized training data and includes tests for extraction, language ID, PII masking, toxicity filtering, quality filtering, and deduplication.

## What I Built

- Implemented resilient Common Crawl WET downloading with retries, partial-download recovery, and atomic file publication.
- Built an English WET-file extraction pipeline that filters Common Crawl documents with fastText language identification.
- Implemented HTML-to-text extraction, language classification, PII masking, NSFW/toxicity classification wrappers, Gopher-style quality filters, and a heuristic quality classifier.
- Implemented exact line deduplication and MinHash + LSH document deduplication with Jaccard verification.
- Added scripts for filtering, tokenization, local data generation, and Modal-backed training.

## Sample Pipeline Output

The included sample report in `data/filter_example/filter_report.json` shows a small end-to-end filtering run:

| Metric | Value |
| --- | ---: |
| Input documents seen | 2,756 |
| Non-English discarded | 1,044 |
| Kept before global deduplication | 1,086 |
| Kept after global deduplication in sample run | 5 |
| Tokenized sample size | 3,885 tokens |
| Runtime | 2.69 seconds |

The sample run is intentionally tiny and exists as a reproducible smoke test. Full Common Crawl artifacts, classifier binaries, tokenized datasets, and local shared-data volumes are kept out of Git.

## Technical Highlights

- `cs336_data/wet_files.py`: Common Crawl WET selection, English filtering, Modal parallelism, and Furu-backed artifact caching.
- `tests/adapters.py`: extraction, classification, masking, quality filtering, exact deduplication, and MinHash deduplication implementations used by the test suite.
- `scripts/filter_data.py`: end-to-end filtering pipeline that writes JSONL text, GPT-2 token binaries, and filter reports.
- `scripts/tokenize_data.py`: GPT-2 tokenization pipeline.
- `scripts/train.py`: Modal training entrypoint for evaluating filtered data quality.

## Repository Layout

```text
cs336_data/              Common Crawl and Modal data utilities
cs336_basics/            Reference LM training code used for data evaluation
scripts/                 Download, filter, tokenize, generate, and train scripts
tests/                   Unit tests for extraction, filters, PII, toxicity, and deduplication
data/filter_example/     Small sample filtering report and JSONL output
docs/starter_readme.md   Original course starter README
```

## Running Locally

```bash
uv sync
uv run pytest tests
```

Some tests and full-pipeline runs require external classifier files such as `lid.176.bin` and Dolma fastText classifiers. Those binary assets are intentionally ignored by Git.

For Modal jobs, set a project identifier if desired:

```bash
export CS336_DATA_PROJECT_ID=my-project
```

## Notes

This is coursework-derived code from Stanford CS336 Spring 2026. The original starter README is preserved in `docs/starter_readme.md`; this README describes the implementation as a standalone data-pipeline project.

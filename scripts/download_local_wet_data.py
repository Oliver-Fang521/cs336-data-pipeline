"""Download and English-filter Common Crawl WET files on the local machine."""

from __future__ import annotations

import argparse
import tempfile
import urllib.request
from pathlib import Path

from cs336_data.common import get_shared_assets_path
from cs336_data.wet_files import EnglishWetFiles


LID_MODEL_URL = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin"


def ensure_language_id_model(root_path: Path) -> None:
    """Download only the model required to build English WET files."""
    model_path = root_path / "classifiers/lid.176.bin"
    if model_path.exists():
        print(f"[file] using existing {model_path.relative_to(root_path)}", flush=True)
        return

    model_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(delete=False, dir=model_path.parent, suffix=".partial") as f:
        temporary_path = Path(f.name)
    try:
        print("[file] downloading classifiers/lid.176.bin", flush=True)
        urllib.request.urlretrieve(LID_MODEL_URL, temporary_path)
        temporary_path.replace(model_path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create local-shared-data/english-wet-data from Common Crawl WET files."
    )
    parser.add_argument(
        "--n-files",
        type=int,
        default=8,
        help="Number of raw WET files to sample and process (default: 8).",
    )
    parser.add_argument(
        "--group-size",
        type=int,
        default=4,
        help="Raw WET files handled by one output chunk (default: 4).",
    )
    args = parser.parse_args()
    if args.n_files <= 0 or args.group_size <= 0:
        parser.error("--n-files and --group-size must be positive")
    if args.n_files % args.group_size:
        parser.error("--n-files must be divisible by --group-size")

    root_path = get_shared_assets_path()
    print(f"Writing local data under: {root_path}", flush=True)
    ensure_language_id_model(root_path)

    wet_files = EnglishWetFiles(n_files=args.n_files, group_size=args.group_size)
    output_paths: list[Path] = wet_files.load_or_create()
    print(f"Created {len(output_paths)} English-filtered WET chunks:", flush=True)
    for output_path in output_paths:
        print(output_path, flush=True)


if __name__ == "__main__":
    main()

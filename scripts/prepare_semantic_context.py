"""Verify or explicitly fetch the pinned local semantic-context model files."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from braincore.semantic_artifacts import (
    MODEL_FILES,
    MODEL_REPOSITORY,
    MODEL_REVISION,
    cache_root,
    verify_artifacts,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="download only the pinned model/tokenizer files from Hugging Face",
    )
    args = parser.parse_args()

    if args.fetch:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=MODEL_REPOSITORY,
            revision=MODEL_REVISION,
            cache_dir=str(cache_root()),
            allow_patterns=list(MODEL_FILES),
        )

    report = verify_artifacts()
    report["fetch_requested"] = bool(args.fetch)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

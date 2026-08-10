"""Materialise the embedding model on disk so no request path ever downloads it.

Run at image build time (see the Dockerfile) or once by hand for a direct `python
rag_api_server.py` run:

    EMBEDDING_MODEL_DIR=./models python scripts/download_embedding_model.py

The model is written to ``$EMBEDDING_MODEL_DIR/<hub id with / replaced by __>``, which is
what ``storage.embeddings.resolve_model_source`` looks for. Re-running is a no-op unless
``--force`` is given, so it is safe in a rebuild loop.

Deliberately self-contained: the Dockerfile copies only this file before running it, so the
weights land in a layer that application code changes do not invalidate. It must therefore
not import from the rest of the project.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

DEFAULT_MODEL = "BAAI/bge-large-en-v1.5"
DEFAULT_MODEL_DIR = str(Path(__file__).resolve().parent.parent / "models")


def target_path(model_name: str, model_dir: str) -> Path:
    return Path(model_dir).expanduser() / model_name.replace("/", "__")


def download(model_name: str, model_dir: str, force: bool = False) -> Path:
    from sentence_transformers import SentenceTransformer

    destination = target_path(model_name, model_dir)
    if (destination / "config.json").is_file() and not force:
        print(f"[embeddings] already present: {destination}")
        return destination

    if force and destination.exists():
        shutil.rmtree(destination)

    print(f"[embeddings] downloading {model_name} -> {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    model = SentenceTransformer(model_name)
    model.save(str(destination))
    print(f"[embeddings] saved {model_name} to {destination}")
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default=os.getenv("EMBEDDING_MODEL", DEFAULT_MODEL),
        help=f"Hugging Face model id (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--model-dir",
        default=os.getenv("EMBEDDING_MODEL_DIR", DEFAULT_MODEL_DIR),
        help="Directory to materialise the model into (default: ./models)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if the model is already present",
    )
    args = parser.parse_args(argv)

    try:
        download(args.model, args.model_dir, force=args.force)
    except Exception as exc:  # noqa: BLE001 - surfaced to a build log, not a caller
        print(f"[embeddings] failed to download {args.model}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

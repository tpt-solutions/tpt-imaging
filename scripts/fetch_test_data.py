#!/usr/bin/env python3
"""Download and verify public test data listed in scripts/test_data_manifest.json.

Only entries that meet all of these rules are downloaded:

- ``status`` is ``"pinned"``: a reviewer has checked the licence and recorded the SHA-256.
- ``licence`` is one of ``ALLOWED_LICENCES`` (CC0, public domain, or a permissive licence).
- ``sha256`` matches the downloaded bytes. A mismatch deletes the download.

Files go to ``test-data/`` by default, which is git-ignored. Nothing is committed.

Usage::

    python scripts/fetch_test_data.py list
    python scripts/fetch_test_data.py fetch NAME [--dest test-data]
    python scripts/fetch_test_data.py verify NAME [--dest test-data]

Adding an entry: download the file once, record its SHA-256 and size, check the licence
at the source, then set ``status`` to ``"pinned"`` in the manifest. See
``docs/test-data.md``.

Standard library only, so it runs before any Python package is installed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = REPO_ROOT / "scripts" / "test_data_manifest.json"
DEFAULT_DEST = REPO_ROOT / "test-data"

# Licences accepted for downloaded data. Copyleft and non-commercial terms are excluded,
# because the project's licence policy is permissive only.
ALLOWED_LICENCES = {
    "CC0-1.0",
    "public-domain",
    "CC-BY-4.0",
    "MIT",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "Apache-2.0",
}

CHUNK = 1 << 20


class FetchError(Exception):
    """A rule was broken. The message says which rule and which entry."""


def load_manifest(path: Path = DEFAULT_MANIFEST) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        manifest = json.load(fh)
    if manifest.get("schema") != 1:
        raise FetchError(f"{path}: unsupported manifest schema {manifest.get('schema')!r}")
    return manifest


def find_entry(manifest: dict[str, Any], name: str) -> dict[str, Any]:
    for entry in manifest.get("entries", []):
        if entry.get("name") == name:
            return entry
    raise FetchError(f"no manifest entry named {name!r}")


def check_entry(entry: dict[str, Any]) -> None:
    """Raise FetchError unless the entry may be downloaded."""
    name = entry.get("name", "<unnamed>")
    if entry.get("status") != "pinned":
        raise FetchError(f"{name}: status is not 'pinned'; review the licence and pin the checksum first")
    if not entry.get("sha256"):
        raise FetchError(f"{name}: no sha256 recorded")
    if entry.get("licence") not in ALLOWED_LICENCES:
        raise FetchError(f"{name}: licence {entry.get('licence')!r} is not in the allowed list")
    if not entry.get("url"):
        raise FetchError(f"{name}: no url")


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(entry: dict[str, Any], dest: Path) -> Path:
    """Download ``entry`` into ``dest`` and verify it. Returns the final path."""
    check_entry(entry)
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / entry["name"]
    expected = entry["sha256"].lower()

    if target.exists() and sha256_of(target) == expected:
        return target  # already present and correct

    partial = target.with_name(target.name + ".part")
    try:
        with urllib.request.urlopen(entry["url"]) as response, partial.open("wb") as out:
            for chunk in iter(lambda: response.read(CHUNK), b""):
                out.write(chunk)
        actual = sha256_of(partial)
        if actual != expected:
            raise FetchError(
                f"{entry['name']}: sha256 mismatch (expected {expected}, got {actual}); "
                "download discarded"
            )
        os.replace(partial, target)
    finally:
        if partial.exists():
            partial.unlink()
    return target


def verify(entry: dict[str, Any], dest: Path) -> bool:
    check_entry(entry)
    target = dest / entry["name"]
    return target.exists() and sha256_of(target) == entry["sha256"].lower()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="list manifest entries and whether each may be fetched")
    for name in ("fetch", "verify"):
        p = sub.add_parser(name)
        p.add_argument("name")
        p.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    args = parser.parse_args(argv)

    try:
        manifest = load_manifest(args.manifest)
        if args.command == "list":
            entries = manifest.get("entries", [])
            if not entries:
                print("No entries yet. Add pinned, licence-reviewed entries to the manifest (docs/test-data.md).")
            for entry in entries:
                try:
                    check_entry(entry)
                    state = "ready"
                except FetchError as err:
                    state = f"blocked ({err})"
                print(f"{entry['name']}: {entry.get('description', '')} [{state}]")
            return 0
        entry = find_entry(manifest, args.name)
        if args.command == "fetch":
            path = fetch(entry, args.dest)
            print(f"ok: {path}")
            return 0
        if verify(entry, args.dest):
            print(f"ok: {args.dest / entry['name']} matches the pinned sha256")
            return 0
        print(f"FAILED: {args.dest / entry['name']} is missing or does not match", file=sys.stderr)
        return 1
    except FetchError as err:
        print(f"error: {err}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

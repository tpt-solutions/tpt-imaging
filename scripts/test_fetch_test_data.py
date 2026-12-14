"""Tests for fetch_test_data.py. They use local file:// URLs, so they need no network."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import fetch_test_data as ftd


def write_manifest(directory: Path, entries: list[dict]) -> Path:
    path = directory / "manifest.json"
    path.write_text(json.dumps({"schema": 1, "entries": entries}), encoding="utf-8")
    return path


class FetchTestDataTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.payload = b"tpt-imaging test payload\n" * 100
        self.source = self.root / "source.bin"
        self.source.write_bytes(self.payload)
        self.digest = hashlib.sha256(self.payload).hexdigest()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def entry(self, **overrides) -> dict:
        base = {
            "name": "sample.bin",
            "description": "test payload",
            "url": self.source.as_uri(),
            "sha256": self.digest,
            "licence": "CC0-1.0",
            "status": "pinned",
        }
        base.update(overrides)
        return base

    def test_pinned_entry_downloads_and_verifies(self) -> None:
        dest = self.root / "dest"
        path = ftd.fetch(self.entry(), dest)
        self.assertEqual(path.read_bytes(), self.payload)
        self.assertTrue(ftd.verify(self.entry(), dest))

    def test_second_fetch_skips_download_when_present(self) -> None:
        dest = self.root / "dest"
        ftd.fetch(self.entry(), dest)
        # Remove the source: a second fetch must still succeed from the local copy.
        self.source.unlink()
        self.assertEqual(ftd.fetch(self.entry(), dest).read_bytes(), self.payload)

    def test_checksum_mismatch_is_rejected_and_nothing_is_kept(self) -> None:
        dest = self.root / "dest"
        with self.assertRaisesRegex(ftd.FetchError, "sha256 mismatch"):
            ftd.fetch(self.entry(sha256="0" * 64), dest)
        self.assertFalse((dest / "sample.bin").exists())
        self.assertFalse((dest / "sample.bin.part").exists())

    def test_unpinned_entry_is_refused_before_any_download(self) -> None:
        dest = self.root / "dest"
        with self.assertRaisesRegex(ftd.FetchError, "not 'pinned'"):
            ftd.fetch(self.entry(status="candidate"), dest)
        self.assertFalse(dest.exists())

    def test_missing_checksum_is_refused(self) -> None:
        with self.assertRaisesRegex(ftd.FetchError, "no sha256"):
            ftd.fetch(self.entry(sha256=None), self.root / "dest")

    def test_disallowed_licence_is_refused(self) -> None:
        with self.assertRaisesRegex(ftd.FetchError, "not in the allowed list"):
            ftd.fetch(self.entry(licence="CC-BY-NC-4.0"), self.root / "dest")

    def test_unknown_name_is_reported(self) -> None:
        manifest = ftd.load_manifest(write_manifest(self.root, [self.entry()]))
        with self.assertRaisesRegex(ftd.FetchError, "no manifest entry"):
            ftd.find_entry(manifest, "other.bin")

    def test_shipped_manifest_is_valid_and_has_no_unreviewed_entries(self) -> None:
        manifest = ftd.load_manifest(ftd.DEFAULT_MANIFEST)
        for entry in manifest["entries"]:
            ftd.check_entry(entry)


if __name__ == "__main__":
    unittest.main()

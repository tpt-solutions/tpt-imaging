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


class ImportLocalTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.src = self.root / "mine.nii.gz"
        self.src.write_bytes(b"user data\n" * 50)
        self.dest = self.root / "test-data"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_copies_file_and_records_checksum(self) -> None:
        record = ftd.import_local(self.src, self.dest)
        copied = self.dest / "user" / "mine.nii.gz"
        self.assertEqual(copied.read_bytes(), self.src.read_bytes())
        self.assertEqual(record["sha256"], hashlib.sha256(self.src.read_bytes()).hexdigest())
        index = json.loads((self.dest / "user" / "index.json").read_text(encoding="utf-8"))
        self.assertEqual(index, [record])

    def test_index_keeps_earlier_imports(self) -> None:
        ftd.import_local(self.src, self.dest, "first.nii.gz")
        ftd.import_local(self.src, self.dest, "second.nii.gz")
        index = json.loads((self.dest / "user" / "index.json").read_text(encoding="utf-8"))
        self.assertEqual({item["name"] for item in index}, {"first.nii.gz", "second.nii.gz"})

    def test_index_records_no_source_path(self) -> None:
        ftd.import_local(self.src, self.dest)
        text = (self.dest / "user" / "index.json").read_text(encoding="utf-8")
        self.assertNotIn(str(self.root), text)
        self.assertNotIn("mine.nii.gz", text.replace('"name": "mine.nii.gz"', ""))

    def test_existing_name_is_not_overwritten(self) -> None:
        ftd.import_local(self.src, self.dest)
        with self.assertRaisesRegex(ftd.FetchError, "already exists"):
            ftd.import_local(self.src, self.dest)

    def test_names_with_separators_are_rejected(self) -> None:
        for bad in ("../escape.nii", "sub/dir.nii", "..", ""):
            with self.subTest(name=bad):
                with self.assertRaisesRegex(ftd.FetchError, "invalid name|already exists|not a file"):
                    ftd.import_local(self.src, self.dest, bad)
        self.assertFalse((self.root / "escape.nii").exists())

    def test_missing_source_is_rejected(self) -> None:
        with self.assertRaisesRegex(ftd.FetchError, "not a file"):
            ftd.import_local(self.root / "absent.nii", self.dest)


if __name__ == "__main__":
    unittest.main()

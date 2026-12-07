"""Exercise historical GGUF acquisition using tiny files and a fake decoder and transport."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import warnings
import zipfile
import zlib

import historical_ids as h


class HistoricalSources(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.delivery = self.root / "relocated"
        self.direct = self.delivery / "gguf" / "control.gguf"
        self.direct.parent.mkdir(parents=True)
        self.out = self.root / "out"
        self.scratch = self.root / "scratch"
        self.dll = self.root / "dummy.dll"
        self.dll.write_bytes(b"test decoder")
        self.data = b"small registered GGUF"
        self.key = hashlib.sha256(self.data).hexdigest()
        self.source = ("original/repo", "1" * 40, "published.gguf")
        self.member = "offline/control/published.gguf"
        self.calls = []
        self.fetcher = mock.Mock()
        self.fetcher.fetch.side_effect = self.remote_fetch
        mocks = contextlib.ExitStack()
        self.addCleanup(mocks.close)
        self.patch = lambda obj, key, value: mocks.enter_context(mock.patch.object(obj, key, value))
        self.patch(h, "catalogue", lambda: {self.key: ("qwen", len(self.data), [self.source])})
        register = self.root / "registration"
        register.mkdir()
        (register / "known-identities.json").write_text('{"by_file_sha256":{}}', encoding="utf-8")
        self.patch(h.watch, "HERE", register)
        self.patch(h.identity, "fingerprint", self.fingerprint)
        self.fetch_import = self.patch(h, "fetch_module", mock.Mock(return_value=self.fetcher))

    def write_json(self, name, obj):
        raw = json.dumps(obj).encode("utf-8")
        (self.delivery / name).write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    def seal(self, payload=None, crc=None, duplicate=False):
        payload = self.data if payload is None else payload
        archive = self.delivery / (h.ARCHIVE + ".zip")
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("unrelated.gguf", b"unrelated")
            z.writestr(self.member, payload)
            if duplicate:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    z.writestr(self.member, payload)
        plan_sha = self.write_json("market-complete.plan.json", {"additions": [{
            "name": self.member, "sha256": self.key, "size": len(self.data),
            "source": "C:/old-delivery/gguf/control.gguf"}]})
        members_sha = self.write_json("market-complete.verification.json", {"plan_sha256": plan_sha,
            "members": [{"name": self.member, "bytes": len(self.data), "sha256": self.key,
                         "crc32": format(zlib.crc32(payload) if crc is None else crc, "08x")}]})
        archive_sha = self.write_json(h.ARCHIVE + ".verification.json",
                                      {"identity": {"joined_bytes": archive.stat().st_size}})
        self.patch(h, "MEMBERS_RECEIPT_SHA", members_sha)
        self.patch(h, "ARCHIVE_RECEIPT_SHA", archive_sha)

    def fingerprint(self, family, path, expected, dll):
        self.calls.append(path)
        self.assertEqual(expected, self.key)
        if h.identity.file_sha(path) != expected:
            raise ValueError("Wrong complete GGUF SHA-256")
        return {"file_sha256": expected, "bytes": path.stat().st_size, "family": family,
                "decoder_dll_sha256": h.identity.file_sha(dll), "status": "compatible"}

    def remote_fetch(self, work, proxy, workers):
        [catalog] = json.loads((work / "inputs.json").read_bytes())["catalogs"]
        self.assertEqual((catalog["repo"], catalog["revision"], catalog["files"][0]["file"]), self.source)
        weights = work / "weights"
        weights.mkdir()
        (weights / (self.key + ".gguf")).write_bytes(self.data)

    def collect(self, roots=()):
        with contextlib.redirect_stdout(io.StringIO()):
            h.run(self.out, self.scratch, self.dll, roots, None, 1, delivery=self.delivery)
        receipt = json.loads((self.out / (self.key + ".json")).read_bytes())
        self.assertEqual(receipt["historical_source"], dict(zip(("repo", "revision", "path"), self.source)))
        self.assertFalse(self.scratch.exists() and list(self.scratch.iterdir()))

    def test_direct_precedes_zip_and_network(self):
        self.seal()
        self.direct.write_bytes(self.data)
        with mock.patch.object(h, "extract_member", side_effect=AssertionError("archive was opened")):
            self.collect()
        self.assertEqual(self.calls, [self.direct])
        self.fetch_import.assert_not_called()

    def test_existing_receipt_precedes_any_local_order_or_remote(self):
        self.seal()
        self.direct.write_bytes(self.data)
        self.collect()
        with mock.patch.object(h, "delivery_index", side_effect=AssertionError("delivery was opened")):
            self.collect()
        self.assertEqual(self.calls, [self.direct])
        self.fetch_import.assert_not_called()

    def test_missing_direct_reads_exactly_one_member(self):
        self.seal()
        members_read = []
        original = zipfile.ZipFile.open
        def observe(z, member, *args, **kwargs):
            members_read.append(member.filename)
            return original(z, member, *args, **kwargs)
        with mock.patch.object(zipfile.ZipFile, "open", observe):
            self.collect()
        self.assertEqual(members_read, [self.member])
        self.assertEqual(len(self.calls), 1)
        self.fetch_import.assert_not_called()

    def test_wrong_direct_sha_uses_archive(self):
        self.seal()
        self.direct.write_bytes(b"x" * len(self.data))
        self.collect()
        self.assertEqual(self.calls[0], self.direct)
        self.assertEqual(len(self.calls), 2)
        self.fetch_import.assert_not_called()

    def test_explicit_local_weights_and_missing_delivery_indexes(self):
        extra = self.root / "alternate"
        extra.mkdir()
        model = extra / "arbitrary.gguf"
        model.write_bytes(self.data)
        self.collect([extra])
        self.assertEqual(self.calls, [model])
        self.fetch_import.assert_not_called()

    def test_wrong_crc_uses_registered_remote(self):
        self.seal(crc=0)
        self.collect()
        self.assertEqual(len(self.calls), 1)
        self.fetcher.fetch.assert_called_once()

    def test_good_crc_wrong_complete_sha_uses_registered_remote(self):
        self.seal(payload=b"x" * len(self.data))
        self.collect()
        self.assertEqual(len(self.calls), 2)
        self.fetcher.fetch.assert_called_once()

    def test_duplicate_member_is_rejected(self):
        self.seal(duplicate=True)
        self.collect()
        self.assertEqual(len(self.calls), 1)
        self.fetcher.fetch.assert_called_once()

    def test_changed_plan_cannot_direct_archive_extraction(self):
        self.seal()
        (self.delivery / "market-complete.plan.json").write_bytes(b"{}")
        self.collect()
        self.assertEqual(len(self.calls), 1)
        self.fetcher.fetch.assert_called_once()


if __name__ == "__main__":
    unittest.main()

"""Schema, extent and deduplication checks using small synthetic receipts."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import identity_summary as audit


def h(text):
    return hashlib.sha256(text.encode()).hexdigest()


class SummaryTest(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory=Path(self.temp.name)
        self.keys=list(map(h,("original","repack","wrong geometry","wrong type")))
        self.alias=("vendor/gpt2", "a"*40,"m-Q4_K_M.gguf")
        self.entries={k:dict(family="gpt2",bytes=88,sources={self.alias},in_snapshot=True) for k in self.keys}
        self.control=dict(status="compatible",family="gpt2",bytes=88,file_sha256=self.keys[0],file_type=15,
                          full_named_bytes_sha256=h("named"),signature=h("effective"),
                          decoder_dll_sha256=audit.DLL_SHA,active_tensor_count=100)
        self.known={self.keys[0]:self.control}
        self.counts={"gpt2":4,"qwen":0}

    def additional(self,i,**changes):
        r=dict(self.control,file_sha256=self.keys[i],historical_source=dict(zip(("repo","revision","path"),self.alias)))
        r.update(changes)
        return r

    def run_summary(self,incomplete=False):
        return audit.summarize(self.entries,self.known,self.counts,self.directory,incomplete)

    def write(self,k,data):
        (self.directory/(k+".json")).write_text(json.dumps(data),encoding="utf-8")

    def test_missing_kept_separate_and_unknown_or_control_files_rejected(self):
        self.assertEqual(self.run_summary(True)["missing"],3)
        with self.assertRaisesRegex(ValueError,"still missing"):
            self.run_summary()
        for k in (h("unregistered"),self.keys[0]):
            self.write(k,self.control)
            with self.assertRaisesRegex(ValueError,"Unexpected"):
                self.run_summary(True)
            (self.directory/(k+".json")).unlink()

    def test_duplicate_signature_wrong_preset_and_incompatible_identity(self):
        self.write(self.keys[1],self.additional(1))
        rejected=self.additional(2,status="incompatible",reason="geometry mismatch")
        del rejected["signature"]
        del rejected["active_tensor_count"]
        self.write(self.keys[2],rejected)
        self.write(self.keys[3],self.additional(3,file_type=12,signature=h("different active weights")))
        r=self.run_summary()
        self.assertEqual(r["status"],"complete")
        self.assertEqual(r["prospective_events"],0)
        g=r["families"]["gpt2"]
        self.assertEqual((g["eligible_q4_k_m_files"],g["distinct_effective_signatures"],
                          g["duplicate_files_after_first_per_signature"],g["incompatible"]),(2,1,1,2))
        self.assertEqual(g["incompatible_objects"][self.keys[3]]["class"],"incompatible_preset")

    def test_wrong_provenance_binding_and_malformed_types(self):
        for change in ({"historical_source":{"repo":"another","revision":self.alias[1],"path":self.alias[2]}},
                 {"family":"qwen"},{"file_sha256":h("other")},{"bytes":89},{"decoder_dll_sha256":h("other")},
                 {"file_type":True},{"signature":"?"},{"active_tensor_count":False},{"status":"pending"}):
            with self.subTest(change=change):
                self.write(self.keys[1],self.additional(1,**change))
                with self.assertRaises(ValueError):self.run_summary(True)
        with self.assertRaisesRegex(ValueError,"Duplicate JSON field"):
            audit.parse(b'{"file_type":15,"file_type":12}')

    def test_registered_union_and_original_ten(self):
        entries,known,counts=audit.load_inventory()
        base=json.loads((audit.HERE/"baseline.json").read_bytes())
        expected={v["sha256"] for g in base["families"].values() for r in g["repos"].values()
                  for v in r["files"] if v["sha256"]} | set(base["earlier_known_file_objects"])
        self.assertEqual(set(entries),expected)
        self.assertEqual((len(known),len(entries),counts),(10,56,{"gpt2":27,"qwen":74}))
        self.assertEqual(sum(not x["in_snapshot"] for x in entries.values()),3)
        self.assertEqual(sum(v["family"]=="qwen" for v in entries.values()),43)


if __name__=="__main__":
    unittest.main()

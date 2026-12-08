"""Offline enrollment/receipt regression. Every release and tensor in this file is synthetic."""
import base64
import copy
from pathlib import Path
import json
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import enrollment as e
import test_watch as f


def fake_poll(events, date):
    p = f.poll(events)
    def rows(family):
        v={event["repo"]:dict(head=event["first_commit"], created_utc=event["created_utc"],files=[])
           for event in events if event["family"]==family}
        return dict(repos=v,search_hits=len(v),search_ids_sha256=e.hash_obj(sorted(v)))
    p.update(kind="observation",snapshot=dict(started_utc=date+"T02:00:00Z",finished_utc=date+"T03:00:00Z",
                  families={family:rows(family) for family in e.FAMILIES}))
    return p


def add_record(m,event):
    ev=f.origin(event)
    blobs={url:("fixture:"+url+event["repo"]).encode() for url in ev["sources"]}
    ev["source_sha256"]={u:e.watch.sha(body) for u,body in blobs.items()}
    for u,body in blobs.items():m["sources_b64"][ev["source_sha256"][u]]=base64.b64encode(body).decode()
    m["evidence"][event["key"]]=ev
    ident=f.ident(event)
    ident.update(bytes=event["bytes"],decoder_dll_sha256=e.DLL_BASE_SHA)
    m["identities"][event["sha256"]]=ident


def inputs():
    entries=[f.event(i,"qwen" if i<=7 else "gpt2") for i in range(2,14)]
    m=e.materials([fake_poll([],"2040-01-01"),fake_poll(entries,"2040-01-16"),
                   fake_poll(entries,"2040-01-17")],{}, {})
    for ev in entries:add_record(m,ev)
    return m,entries


class ArchivedPollTest(unittest.TestCase):
    def test_seal_and_reconcile_require_a_known_earlier_poll(self):
        m, _ = inputs()
        initial = m["polls"][0]
        earlier = f.event(1)
        add_record(m, earlier)
        missing = fake_poll([earlier], "2040-01-15")
        roster = e.build_roster(m, initial)
        self.assertEqual(len(roster["events"]), 12)
        all_scans = dict(m, polls=[initial, missing, *m["polls"][1:]])
        with self.assertRaisesRegex(ValueError, "same full roster"):
            e.build_roster(all_scans, initial)
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "observation-000.json").write_text(json.dumps(initial), encoding="utf8")
            archive = d / "observations" / "poll-20400115"
            archive.mkdir(parents=True)
            (archive / "observation.json").write_text(json.dumps(missing), encoding="utf8")
            args = ["--poll", "synthetic.json", "--identities", "ids", "--evidence", "records",
                    "--source-dir", "sources", "--out", str(d / "result.json")]
            for stage in ("seal", "reconcile"):
                cli = ["enrollment.py", stage, *args]
                if stage == "reconcile":
                    cli.extend(["--roster-commit", "a" * 40])
                with self.subTest(stage=stage), patch.object(e, "HERE", d), \
                        patch.object(e, "read_inputs", return_value=m), \
                        patch.object(e, "verified_public", return_value=(roster, {"sha256": e.hash_obj(roster)})), \
                        patch("sys.argv", cli):
                    with self.assertRaisesRegex(ValueError, "archiv"):
                        e.main()
            self.assertFalse((d / "result.json").exists())

    def test_public_replay_uses_only_observations_archived_at_roster_commit(self):
        m, _ = inputs()
        initial = m["polls"][0]
        roster = e.build_roster(m, initial)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = root / "research" / "prospective-audit" / "forward-window"
            d.mkdir(parents=True)
            def git(*args):
                return subprocess.check_output(["git", "-C", str(root), *args],
                                               text=True, stderr=subprocess.PIPE).strip()
            def snapshot():
                git("add", ".")
                git("-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid",
                    "-c", "commit.gpgSign=false", "commit", "-qm", "record observation")
                return git("rev-parse", "HEAD")
            git("init", "-q")
            (d / "known-identities.json").write_text('{"by_file_sha256": {}}', encoding="utf8")
            (d / "observation-000.json").write_text(json.dumps(initial), encoding="utf8")
            before = snapshot()
            missing = fake_poll([], "2040-01-10")
            archive = d / "observations" / "poll-20400110"
            archive.mkdir(parents=True)
            (archive / "observation.json").write_text(json.dumps(missing), encoding="utf8")
            after = snapshot()
            receipt = {"server_utc": "2040-01-18T00:00:00Z"}
            with patch.object(e, "HERE", d), patch.object(e.publication, "require_ancestor"), \
                    patch.object(e.publication, "published_json", return_value=(roster, receipt)):
                self.assertEqual(e.verified_public(before, "records/roster.json", None)[0], roster)
                with self.assertRaisesRegex(ValueError, "archiv"):
                    e.verified_public(after, "records/roster.json", None)
                e.require_archived_polls([*m["polls"], missing], revision=after)
                changed = copy.deepcopy(missing)
                changed["snapshot"]["families"]["qwen"]["search_hits"] += 1
                with self.assertRaisesRegex(ValueError, "archiv"):
                    e.require_archived_polls([*m["polls"], changed], revision=after)


class EnrollmentTest(unittest.TestCase):
    def setUp(self):
        self.m,self.entries=inputs()
        self.initial=self.m["polls"][0]
        self.roster=e.build_roster(self.m,self.initial)
        self.receipt=dict(commit="f"*40,sha256=e.hash_obj(self.roster))
        self.key=self.entries[-1]["key"]

    def test_slot_ledger_and_source_binding(self):
        self.assertEqual(len(self.roster["events"]),12)
        for fam in e.FAMILIES:
            slots=self.roster["slots"][fam]
            self.assertEqual(self.roster["primary_triples"][fam],[slots[:3],slots[3:]])
        self.m["sources_b64"][next(iter(self.m["sources_b64"]))]="TU9ESUZJRUQ="
        with self.assertRaisesRegex(ValueError,"digest"):
            e.build_roster(self.m,self.initial)

    def test_confirmatory_scan_needs_next_day_and_stable_roster(self):
        m=copy.deepcopy(self.m)
        m["polls"][-1]["snapshot"].update(started_utc="2040-01-16T04:00:00Z",finished_utc="2040-01-16T05:00:00Z")
        with self.assertRaisesRegex(ValueError,"later UTC day"):e.build_roster(m,self.initial)
        m=copy.deepcopy(self.m)
        m["polls"][1]=fake_poll(self.entries[:-1],"2040-01-16")
        with self.assertRaisesRegex(ValueError,"same full roster"):e.build_roster(m,self.initial)
        m=copy.deepcopy(self.m)
        m["polls"][-1]=fake_poll(self.entries[:-1],"2040-01-17")
        with self.assertRaisesRegex(ValueError,"same full roster"):e.build_roster(m,self.initial)

    def test_recovered_earlier_event_invalidates_but_does_not_replace(self):
        later=copy.deepcopy(self.m)
        early=f.event(1)
        add_record(later,early)
        later["polls"].append(fake_poll([early,*self.entries],"2040-01-18"))
        rec=e.reconcile(self.roster,later,self.initial)
        self.assertEqual(rec["status"],"invalidated")
        self.assertEqual(rec["affected_families"],["qwen"])
        self.assertEqual(rec["roster_slots"],self.roster["slots"])
        with patch.object(e.watch,"read",return_value=self.initial):
            with self.assertRaisesRegex(ValueError,"invalidate"):
                e.validate_reconciliation(dict(rec,roster_sha256=self.receipt["sha256"]),self.roster,self.receipt["sha256"])
            later["polls"][-1]=fake_poll(self.entries,"2040-01-18")
            ok=e.reconcile(self.roster,later,self.initial)
            ok["roster_sha256"]=self.receipt["sha256"]
            e.validate_reconciliation(ok,self.roster,self.receipt["sha256"])
            ok["poll_sha256"]=[]
            with self.assertRaises(ValueError):e.validate_reconciliation(ok,self.roster,self.receipt["sha256"])

    def test_validation_before_capture(self):
        # Production CLI obtains the published roster before touching the GGUF.
        with patch.object(e.publication,"published_json",side_effect=ValueError("not public")),patch.object(e,"native") as native:
            with patch("sys.argv",["enrollment.py","capture","--roster-commit","0"*40,"--capture-root","unused",
                                   "--key",self.key,"--gguf","unused.gguf","--dll-dir","unused"]):
                with self.assertRaisesRegex(ValueError,"not public"):e.main()
            native.assert_not_called()

    def test_absent_failed_and_interrupted_stay_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            def capture(close=False):
                return e.capture(root,self.roster,self.receipt,self.key,None,None,close_interrupted=close)
            with self.assertRaises(FileNotFoundError):e.open_capture(root,self.roster,*self.receipt.values(),self.key)
            with self.assertRaisesRegex(ValueError,"unattempted"):capture(True)
            with patch.object(e,"native",side_effect=RuntimeError("fixture loader failed")):
                with self.assertRaisesRegex(RuntimeError,"fixture loader"):capture()
            d,rec=e.open_capture(root,self.roster,*self.receipt.values(),self.key)
            self.assertEqual(rec["status"],"failed")
            self.assertIn("fixture loader",rec["error"])
            with self.assertRaises(FileExistsError):capture()
            # Simulate the OS terminating a separate capture immediately after its start marker.
            alt=root/"interrupted"
            d2=alt/d.name;d2.mkdir(parents=True)
            (d2/"started.json").write_bytes((d/"started.json").read_bytes())
            with self.assertRaises(FileNotFoundError):e.open_capture(alt,self.roster,*self.receipt.values(),self.key)
            e.capture(alt,self.roster,self.receipt,self.key,None,None,close_interrupted=True)
            self.assertEqual(e.open_capture(alt,self.roster,*self.receipt.values(),self.key)[1]["status"],"failed")

    def test_costs_preserve_measured_zero_missing_and_failed_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            p=root/"acquisition.json"
            sha=self.entries[-1]["sha256"]
            e.publication.write_new(p,dict(file_sha256=sha,download_bytes=0,download_seconds=None))
            stored=e.acquisition(p,sha)
            self.assertEqual(stored["download_bytes"],0)
            self.assertIsNone(stored["download_seconds"])
            self.assertIsNone(e.acquisition(None,sha)["download_bytes"])
            with self.assertRaisesRegex(ValueError,"another GGUF"):e.acquisition(p,"0"*64)
            def fail_after_read(event,model,dll,out,hist):
                e.meter(out,"partial_fixture_read",.04,bytes=123)
                raise RuntimeError("fixture interruption")
            with patch.object(e,"native",side_effect=fail_after_read):
                with self.assertRaises(RuntimeError):
                    e.capture(root,self.roster,self.receipt,self.key,None,None,acquisition_receipt=p)
            _,rec=e.open_capture(root,self.roster,*self.receipt.values(),self.key)
            c=rec["costs"]
            self.assertEqual(c["external_acquisition"]["receipt_sha256"],e.hash_file(p))
            self.assertEqual(c["local_stages"][0]["bytes"],123)
            self.assertIsNone(c["physical_disk_bytes"])

    def test_real_native_interface_uses_all_registered_tokens_and_four_threads(self):
        # Mock the weights and C ABI only. The actual native() input/position/shape validation runs.
        import sys
        import types
        import numpy as np
        from unittest.mock import Mock
        event=self.roster["events"][self.key]
        spec=e.expected_cases("gpt2")[0]
        ids=e.watch.read(e.OLD/"rows.json")["gpt2"]["tokens"]
        rows=[("onnx",ids,spec["positions0"])]
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            (d/"unused.gguf").write_bytes(b"synthetic model")
            for name in ("ggml-base.dll","llama.dll"):(d/name).write_bytes(name.encode())
            dig={p.name:e.hash_file(p) for p in d.glob("*.dll")}
            mod=types.SimpleNamespace(inputs=lambda _:rows, Runtime=Mock(),Model=Mock())
            mod.Model.return_value.v=e.V["gpt2"]
            mod.Model.return_value.decode.return_value=(np.zeros((len(spec["positions0"]),e.V["gpt2"]),dtype="<f4"),None)
            ident=types.SimpleNamespace(fingerprint=Mock(return_value=dict(signature=event["signature"],status="compatible",
                bytes=event["bytes"],file_type=15,file_sha256=event["sha256"])))
            with patch.dict(sys.modules,{"capture_late":mod,"identity":ident}),patch.object(e,"DLL_SET_SHA",e.hash_obj(dig)):
                out=e.native(event,d/"unused.gguf",d,d)
            self.assertEqual(mod.Model.call_args.kwargs["threads"],4)
            self.assertEqual(mod.Model.call_args.kwargs["embeddings"],False)
            mod.Model.return_value.decode.assert_called_once_with(ids,[i+1 for i in spec["positions0"]])
            self.assertEqual(out["documents"][0]["token_ids_sha256"],spec["token_ids_sha256"])
            self.assertEqual(out["documents"][0]["n_positions"],8)

    def test_committed_native_manifest_needs_original_order_and_output_bytes(self):
        import numpy as np
        def fake(event,model,dll,out,hist):
            pf=out/"preflight.json"
            e.publication.write_new(pf,dict(status="compatible",signature=event["signature"],file_sha256=event["sha256"]))
            docs=[]
            for spec in e.expected_cases("gpt2"):
                p=out/(spec["case"]+".npy")
                np.save(p,np.zeros((len(spec["positions0"]),e.V["gpt2"]),dtype="<f4"))
                docs.append(dict(spec,n_positions=len(spec["positions0"]),bytes=p.stat().st_size,sha256=e.hash_file(p)))
            return dict(documents=docs,runtime_sha256=e.DLL_LLAMA_SHA,runtime_files_sha256={"ggml-base.dll":e.DLL_BASE_SHA},
                        preflight_sha256=e.hash_file(pf))
        with tempfile.TemporaryDirectory() as tmp,patch.object(e,"native",side_effect=fake),\
                patch.object(e,"DLL_SET_SHA",e.hash_obj({"ggml-base.dll":e.DLL_BASE_SHA})):
            root=Path(tmp)
            e.capture(root,self.roster,self.receipt,self.key,None,None)
            d,rec=e.open_capture(root,self.roster,*self.receipt.values(),self.key)
            self.assertEqual(rec["threads"],4)
            with (d/"onnx.npy").open("ab") as h:h.write(b"x")
            with self.assertRaisesRegex(ValueError,"output bytes"):e.open_capture(root,self.roster,*self.receipt.values(),self.key)


if __name__=="__main__":
    unittest.main()

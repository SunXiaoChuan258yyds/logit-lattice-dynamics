"""Offline regression fixtures; all dates and releases in these tests are invented."""
from datetime import datetime,timezone
import hashlib
import unittest
from unittest.mock import patch
from unittest.mock import Mock
import watch

def h(s):return hashlib.sha256(s.encode()).hexdigest()
T="2040-01-01T00:00:00Z"
def event(i,fam="qwen",sha=None,owner=None):
    repo=(owner or f"maker{i}")+"/"+watch.BASES[fam]+"-GGUF"
    oid=sha or h(str(i));ref=h(repo)[:40];path="model-Q4_K_M.gguf"
    return dict(family=fam,repo=repo,path=path,sha256=oid,bytes=100,first_commit=ref,
        first_utc=f"2040-01-{i+1:02d}T01:00:00Z",created_utc=f"2040-01-{i+1:02d}T00:00:00Z",key=repo+"@"+ref+"/"+path)
def ident(e,sig=None):
    return dict(status="compatible",family=e["family"],file_sha256=e["sha256"],signature=sig or h(e["key"]),file_type=15)
def origin(e):
    return dict(decision="independent",producer=e["repo"].split("/")[0],license="fixture license",base_revision="4"*40,
                sources=["https://example.invalid/pinned-card","https://example.invalid/pinned-recipe"])
def poll(events,old=()):
    return dict(registration_commit="r",activation_commit="a",activation_sha256="s",cutoff_utc=T,witness={"id":"fixture"},
                events=events,old_objects={"qwen":list(old),"gpt2":[]})

class TestWatch(unittest.TestCase):
    def test_complete_one_slot_per_external_producer(self):
        es=[event(i,"qwen" if i<=6 else "gpt2") for i in range(1,13)]
        obs=poll(list(reversed(es)));r=watch.assign([obs,obs],{e["sha256"]:ident(e) for e in es},{e["key"]:origin(e) for e in es})
        self.assertEqual(r["status"],"ready");self.assertEqual(len(r["ledger"]),12)
        self.assertEqual(r["primary_triples"]["gpt2"],[[e["key"] for e in es[6:9]],[e["key"] for e in es[9:]]])

    def test_cutoff_alias_repack_producer_and_pending(self):
        es=[event(i) for i in range(1,8)];es[0]["created_utc"]=T;es[4]["sha256"]=es[1]["sha256"]
        ids={e["sha256"]:ident(e) for e in es}
        old=h("historical");ids[old]=dict(ident(es[2]),file_sha256=old)
        origins={e["key"]:origin(e) for e in es}
        origins[es[5]["key"]]["producer"]=origins[es[3]["key"]]["producer"];del origins[es[6]["key"]]
        r=watch.assign([poll(es,[old,es[1]["sha256"]])],ids,origins)
        self.assertEqual([x["status"] for x in r["ledger"]],["before cutoff","previous exact bytes","same decoded active weights",
            "enrolled","previous exact bytes","repeated underlying producer","pending identity or independent producer"])
        self.assertEqual(r["status"],"awaiting external releases")

    def test_missing_old_object_does_not_leapfrog(self):
        x,y=event(1),event(2,"gpt2")
        r=watch.assign([poll([y,x],[h("missing")])],{e["sha256"]:ident(e) for e in (x,y)},{e["key"]:origin(e) for e in (x,y)})
        self.assertEqual([row["status"] for row in r["ledger"]],["pending baseline weight comparison","waiting for an earlier unresolved event"])

    def test_file_filters_and_integrity(self):
        self.assertTrue(watch.slug_ok("gpt2","third-party/openai-community-gpt2-i1-GGUF"))
        self.assertFalse(watch.slug_ok("qwen","example/Qwen3.5-0.8B-Base-GGUF"))
        self.assertTrue(watch.path_ok("sub/model.i1-Q4_K_M.gguf"))
        for name in ["mmproj-Q4_K_M.gguf","m-Q4_K_M-00001-of-00002.gguf","m-Q4_K_S.gguf"]:
            self.assertFalse(watch.path_ok(name))
        e=event(1);bad=ident(e);bad["file_sha256"]=h("other")
        with self.assertRaises(ValueError):watch.assign([poll([e])],{e["sha256"]:bad},{e["key"]:origin(e)})
        with self.assertRaises(ValueError):watch.assign([poll([]),dict(poll([]),activation_commit="different")],{},{})

    def test_future_cutoff_and_unpublished_project(self):
        observed=datetime(2040,1,2,13,20,tzinfo=timezone.utc)
        with patch.object(watch,"public_registration",return_value=(observed,{"x":"y"})):
            self.assertEqual(watch.activate("1"*40,None)["cutoff_utc"],"2040-01-04T00:00:00Z")
        with patch.object(watch,"public_registration",side_effect=ValueError("private")):
            with self.assertRaises(ValueError):watch.activate("2"*40,None)
        with self.assertRaises(ValueError):watch.public_registration("main",None)

    def test_invalid_or_late_public_event(self):
        a={"cutoff_utc":T}
        earlier={"activation_commit":"a","cutoff_utc":T,"witness":{"kind":"GitHub public PushEvent","head":"a","utc":"2039-12-31T21:00:00Z","id":"1"}}
        self.assertEqual(watch.witness(a,"a",None,earlier)["id"],"1")
        earlier["witness"]["utc"]=T
        with self.assertRaises(ValueError):watch.witness(a,"a",None,earlier)

    def test_public_server_activity_and_push_event_fallback(self):
        a={"cutoff_utc":T};past="2039-12-31T21:00:00Z"
        activity=[{"id":71,"after":"a","activity_type":"push","timestamp":past}]
        feed=[{"id":"78","public":True,"type":"PushEvent","created_at":past,"payload":{"head":"a"}}]
        with patch.object(watch,"get",return_value=Mock(json=lambda:activity)):
            self.assertEqual(watch.witness(a,"a",None)["id"],"71")
        with patch.object(watch,"get",side_effect=[Mock(json=lambda:[]),Mock(json=lambda:feed)]):
            self.assertEqual(watch.witness(a,"a",None)["id"],"78")
        feed[0]["created_at"]=T
        with patch.object(watch,"get",side_effect=[Mock(json=lambda:[]),Mock(json=lambda:feed)]):
            with self.assertRaises(ValueError):watch.witness(a,"a",None)

    def test_frozen_packet_budgets(self):
        b=watch.read(watch.HERE/"baseline.json");s=watch.read(watch.HERE/"budgets.json")
        for f,x in s["families"].items():
            self.assertEqual(x["qeval128_sha256"],b["teacher_packets"]["packets/"+f+"/all/qeval.bin"])
            for m in x["tiers"].values():
                self.assertEqual(m["actual_bytes"],x["n"]*(12*m["k"]+4))
                self.assertLessEqual(m["actual_bytes"],m["cap_bytes"])
                self.assertLess(m["cap_bytes"]-m["actual_bytes"],12*x["n"])

    def test_no_releases_and_new_repository_copying_prior_update(self):
        empty=watch.assign([poll([])],{},{})
        self.assertEqual(empty["status"],"awaiting external releases")
        self.assertFalse(any(empty["slots"].values()))
        old,new=event(1),event(2)
        old["created_utc"]=T
        ids={e["sha256"]:ident(e,h("unchanged active tensor values")) for e in (old,new)}
        report=watch.assign([poll([old,new])],ids,{new["key"]:origin(new)})
        self.assertEqual([e["status"] for e in report["ledger"]],["before cutoff","same decoded active weights"])

if __name__=="__main__":unittest.main()

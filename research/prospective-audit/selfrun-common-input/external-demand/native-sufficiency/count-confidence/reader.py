"""Produce intervals from the two physical augmented messages and authenticated future candidate arrays only."""
import json
import os
from pathlib import Path
import sys

from wire import COUNT, FLASH, HERE, np, open_record, sha
from certificate import row_stats,scope
from evaluate import candidate_arrays
from runtime import CROSS, RAW, kernel, load, oracle, save

FLASH_RAW=oracle.ROOT.parent/"flash-next-raw"
PAIRS=(("target","naive"),("target-B","bartowski"),("target-U","unsloth"))
FLASH_NAMES=("A","B")


class AuditedInputs:
    """Track study data reads in this process; candidate-only allowlist excludes all teacher/truth receipts."""
    def __init__(self):
        self.allowed={p.resolve() for p in (HERE/"qwen.qcert",HERE/"flash.qcert",FLASH/"frame.json",FLASH_RAW/"vocab.json")}
        self.allowed.update((CROSS/"forwards"/(name+".json")).resolve() for pair in PAIRS for name in pair)
        self.allowed.update((FLASH/(name+"-rows.json")).resolve() for name in FLASH_NAMES)
        self.seen=set()
        self.roots=[oracle.ROOT.resolve(),RAW.resolve(),FLASH_RAW.resolve()]
        self.extensions={".json",".jsonl",".bin",".npy",".raw",".qcert",".rwc",".qsa",".nka",".gz",".csv",".kld"}
        sys.addaudithook(self.audit)

    def audit(self,event,args):
        if event!="open" or not isinstance(args[0],(str,os.PathLike)):
            return
        p=Path(args[0])
        if p.suffix.lower() not in self.extensions:
            return
        path=p.resolve()
        if not any(path.is_relative_to(root) for root in self.roots):
            return
        mode=args[1]
        if isinstance(mode,str) and mode.startswith(("w","x","a")):
            return
        if path not in self.allowed:
            raise PermissionError(f"Candidate-only reader attempted undeclared data input {path}")
        self.seen.add(path)

    def record(self):
        return sorted(p.relative_to(oracle.ROOT.parent).as_posix() for p in self.seen)


def intervals_for_pair(rows,v,endpoint,zs,groups,norm):
    computed={key:row_stats(*zs(key),rows[key],v,endpoint,norm) for key in rows}
    return {name:scope([computed[key] for key in keys]) for name,keys in groups.items()}


def native_array_pair(record,first_manifest,first_folder,second_manifest,second_folder,normalizer):
    """Score future native-format forward manifests, using all positions supplied by a stochastic count message."""
    rows,v,endpoint,_=open_record(record)
    a=candidate_arrays(load(first_manifest),first_folder)
    b=candidate_arrays(load(second_manifest),second_folder)
    def get(key):
        c,j=key
        return tuple(arr[c][0][arr[c][1][j]] for arr in (a,b))
    return intervals_for_pair(rows,v,endpoint,get,{"all":list(rows)},normalizer)["all"]


def study():
    audit=AuditedInputs()
    results={}
    controls={}
    with kernel() as (_,norm,meta):
        rows,v,end,receipt=open_record(HERE/"qwen.qcert")
        controls["qwen"]=receipt
        for a,b in PAIRS:
            inputs=[]
            for name in (a,b):
                f=CROSS/"forwards"/(name+".json")
                index=load(f)
                folder=RAW/"candidate-rows"/name
                audit.allowed.update((folder/r["file"]).resolve() for r in index["arrays"])
                inputs.extend((f,folder))
            results["qwen/"+a+"-"+b]=native_array_pair(HERE/"qwen.qcert",*inputs,norm)
        rows,v,end,receipt=open_record(HERE/"flash.qcert")
        controls["flash"]=receipt
        manifest=load(FLASH/"frame.json")
        digest=sha((FLASH/"frame.json").read_bytes())
        assert all(r[1]==digest for r in rows.values())
        valid=np.asarray(load(FLASH_RAW/"vocab.json")["valid_token_ids"])
        assert len(valid)==v and sha((FLASH_RAW/"vocab.json").read_bytes())==manifest["vocab_sha256"]
        arrays={}
        for name in FLASH_NAMES:
            index=load(FLASH/(name+"-rows.json"))
            assert index["frame_sha256"]==digest
            for r in index["rows"]:
                case,j=r["case"],r["scored_index"]
                path=FLASH_RAW/"rows"/name/(case+"-"+str(j)+".bin")
                audit.allowed.add(path.resolve())
                payload=path.read_bytes()
                assert sha(payload)==r["payload_sha256"]
                z=np.frombuffer(payload,"<f4")[valid]
                assert sha(z.tobytes())==r["valid_sha256"]
                arrays[int(case.split("_r")[1]),j,name]=z
        groups={"all":list(rows)}
        for case in manifest["docs"]:
            c=int(case.split("_r")[1])
            groups[case]=[key for key in rows if key[0]==c]
        scoped=intervals_for_pair(rows,v,end,lambda key:tuple(arrays[key+(n,)] for n in FLASH_NAMES),groups,norm)
        results.update({"flash/"+key:ret for key,ret in scoped.items()})
    assert len(results)==14
    return dict(registration="719352b",requests=results,archives=controls,nominal_alpha=".05",
                family_sizes=[1,14,28],runtime=meta,read_input_paths=audit.record())


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native-pair",metavar=("ARCHIVE","A_MANIFEST","A_ARRAY_DIR","B_MANIFEST","B_ARRAY_DIR"),nargs=5,type=Path)
    args=p.parse_args()
    if args.native_pair:
        with kernel() as (_,norm,_):
            result=native_array_pair(*args.native_pair,norm)
        print(json.dumps(result,indent=2))
    else:
        result=study()
        save(HERE/"intervals.json",result)
        print("fixed requests",len(result["requests"]),"permitted distinct study inputs",len(result["read_input_paths"]),flush=True)


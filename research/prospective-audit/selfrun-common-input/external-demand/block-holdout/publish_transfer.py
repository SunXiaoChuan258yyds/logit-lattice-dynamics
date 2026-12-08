"""Compact public endpoint range ledger, including unsuccessful and recovered attempts."""
from collections import Counter
from hashlib import sha256
import gzip
import json
from plan import HERE,RAW,read,freeze

def run():
    native=read(HERE/"teacher.json");weight=read(HERE/"weight.json");all_events={}
    for k,source in (("teacher",native),("weight",weight)):
        events=[json.loads(line) for line in (RAW/(k+"-transfer.ndjson")).read_bytes().splitlines()]
        successes=[r for r in events if "bytes" in r]
        for a in successes:assert a["bytes"]==a["stop"]-a["start"]
        assert len(successes)==source["successful_http_ranges"]
        assert sum(a["bytes"] for a in successes)==source["successful_response_payload_bytes"]
        assert len(events)-len(successes)==source["attempts_with_errors"]
        if k=="weight":
            seq=sorted(successes,key=lambda a:a["start"])
            assert seq[0]["start"]==0 and all(x["stop"]==y["start"] for x,y in zip(seq,seq[1:]))
            assert seq[-1]["stop"]==weight["weight_bytes"]
        all_events[k]=events
    data=json.dumps(all_events,separators=(",",":"),allow_nan=False).encode()
    dest=HERE/"transfers.json.gz"
    if dest.exists():assert gzip.decompress(dest.read_bytes())==data
    else:dest.write_bytes(gzip.compress(data,mtime=0))
    summary={k:dict(successful_bytes=sum(a.get("bytes",0) for a in e),successful_ranges=sum("bytes" in a for a in e),
                 failed_attempts=dict(Counter(a["error"] for a in e if "error" in a)),
                 first_recorded_event=e[0]["time"],last_recorded_event=e[-1]["time"],span_seconds=e[-1]["time"]-e[0]["time"])
             for k,e in all_events.items()}
    freeze(HERE/"transfer-summary.json",dict(ledger_sha256=sha256(data).hexdigest(),summary=summary,extra_successful_range_probe_bytes=128))
    return summary

if __name__=="__main__":print(run())

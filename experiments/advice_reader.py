"""Read a prepared U4 budget index using only packed bytes and the vocabulary size."""
import argparse
import json
from pathlib import Path


def decide(index, vocabulary, read_group):
    if (not index or index[0] >> 4 != 10 or index[0] & 15 > 2 or
            (len(index)-1) % 3 or vocabulary < 1 or vocabulary > 65536):
        raise ValueError("Invalid reference index")
    count = (len(index)-1)//3
    first, last = 0, count
    loaded = {}
    while first < last:
        pivot = (first + last)//2
        pos = 1 + 3*pivot
        token = index[pos] + (index[pos+1] << 8)
        packed = index[pos+2]
        lower = packed & 15
        if token >= vocabulary or lower == 15 or packed >> 4 > 2:
            raise ValueError("Invalid boundary")
        group = token//64
        if group not in loaded:
            block = read_group(group)
            if len(block) != (min(vocabulary-group*64,64)+1)//2:
                raise ValueError("Truncated cache block")
            loaded[group] = block
        byte = loaded[group][(token%64)//2]
        code = (byte >> (4*(token%2))) & 15
        if code not in (lower, lower+1):
            raise ValueError("Read pivot violates its two-code contract")
        if code == lower+1:
            first = pivot+1
        else:
            last = pivot
    return index[0]&15 if first == 0 else index[3*first]>>4


def run(jobs, payload, output):
    tasks=json.loads(jobs.read_text(encoding="utf8"))
    results=[]
    with payload.open("rb",buffering=0) as stream:
        for t in tasks:
            n=t["vocabulary"]
            blocks=[]
            def read(group):
                stream.seek(t["start"]+32*group)
                data=stream.read((min(64,n-64*group)+1)//2)
                blocks.append((group,len(data)))
                return data
            verdict=decide(bytes.fromhex(t["index"]), n, read)
            results.append(dict(id=t["id"],verdict=verdict,blocks=blocks))
    output.write_text(json.dumps(results,separators=(",",":")),"utf8")


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("jobs","payload","output"):
        ap.add_argument("--"+name,required=True,type=Path)
    args=ap.parse_args()
    run(args.jobs,args.payload,args.output)

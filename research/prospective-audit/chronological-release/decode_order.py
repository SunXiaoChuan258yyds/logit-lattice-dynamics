"""Read the rank index from stdin; only the catalogue labels are common input."""
from itertools import combinations,permutations
import json
import sys

def decode(names,payload):
    orders=tuple(permutations(sorted(names)))
    if len(payload)!=((len(orders)-1).bit_length()+7)//8:raise ValueError("Invalid byte width")
    index=int.from_bytes(payload,"big")
    if index>=len(orders):raise ValueError("Invalid index")
    order=orders[index]
    return {"+".join(p):min(p,key=order.index) for k in range(1,len(names)+1) for p in combinations(sorted(names),k)}

if __name__=="__main__":
    print(json.dumps(decode(sys.argv[1:],sys.stdin.buffer.read()),sort_keys=True))

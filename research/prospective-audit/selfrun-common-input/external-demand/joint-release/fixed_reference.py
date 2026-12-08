"""Physically encode the 512 first IDs with and without an already known comparator top stream."""
from hashlib import sha256
from math import comb
from pathlib import Path
import json
import struct
from replay import HERE,BLOCK,VOCAB,tops,read

NAME="oct-bartowski"


def radix(digits,base):
    out=0
    for d in digits:
        if not 0<=d<base:
            raise ValueError("Digit outside base")
        out=out*base+d
    return out


def digits(num,base,n):
    seq=[]
    for i in range(n):
        num,r=divmod(num,base);seq.append(r)
    assert not num
    return seq[::-1]


def payload_size(states):
    return ((states-1).bit_length()+7)//8


def physical():
    draw=read(BLOCK/"draw.json")
    ledger=read(HERE/"candidate-tops.json")
    panel,base,frame=[],[],sha256()
    for k in draw["blocks"]:
        side=sha256((BLOCK/"messages"/(str(k)+".qcert")).read_bytes()).digest()
        y=tops((HERE/"messages"/(str(k)+".topid")).read_bytes(),k,side)
        for j in ledger[str(k)]["positions"]:
            frame.update(struct.pack("<II",k,j))
        panel+=y;base+=ledger[str(k)]["ids"][NAME]
    n=len(panel);assert n==len(base)==512
    v=VOCAB
    ids=[i for i,(x,b) in enumerate(zip(panel,base)) if x!=b]
    k=len(ids);r=n-k
    bsum=sha256(struct.pack("<"+"I"*n,*base)).digest()
    # Header and whole-stream checksum on both files. Charge the reference digest to the conditional code.
    plain=struct.pack("<8sII32s",b"TOPFULL1",n,v,frame.digest())
    plain+=radix(panel,v).to_bytes(payload_size(v**n),"little")
    plain+=sha256(plain).digest()
    code=struct.pack("<8sII32s32sH",b"TOPREF01",n,v,frame.digest(),bsum,r)
    family=comb(n,k)*(v-1)**k
    rank=sum(comb(i,j+1) for j,i in enumerate(ids))
    offset=radix([panel[i]-int(panel[i]>base[i]) for i in ids],v-1)
    code+=(rank*(v-1)**k+offset).to_bytes(payload_size(family),"little")
    code+=sha256(code).digest()
    assert sha256(code[:-32]).digest()==code[-32:] and sha256(plain[:-32]).digest()==plain[-32:]
    assert digits(int.from_bytes(plain[48:-32],"little"),v,n)==panel
    magic,count,width,frame2,bsum2,stored=struct.unpack_from("<8sII32s32sH",code)
    assert (magic,count,width,frame2,bsum2,stored)==(b"TOPREF01",n,v,frame.digest(),bsum,r)
    rank,offset=divmod(int.from_bytes(code[82:-32],"little"),(v-1)**k)
    at=[];cursor=n-1
    for j in range(k,0,-1):
        while comb(cursor,j)>rank:
            cursor-=1
        at.append(cursor);rank-=comb(cursor,j);cursor-=1
    assert rank==0
    recovered=base[:]
    for i,x in zip(reversed(at),digits(offset,v-1,k)):
        recovered[i]=x+int(x>=base[i])
    assert recovered==panel
    return dict(comparator=NAME,positions=n,matches=r,mismatches=k,conditional_bits=(family-1).bit_length(),
                full_bits=(v**n-1).bit_length(),conditional_bytes=len(code),full_bytes=len(plain),
                conditional_sha256=sha256(code).hexdigest(),full_sha256=sha256(plain).hexdigest(),
                known_reference_gate_worst_bits=(sum(comb(n,j)*(v-1)**(n-j) for j in range(n//200+1,n+1))).bit_length(),
                candidate_positions_sha256=bsum.hex()),plain,code


def main():
    result,plain,code=physical()
    for name,bytes_ in [("october-all.topid",plain),("october-conditional.topid",code),
                         ("fixed-reference.json",(json.dumps(result,indent=2)+"\n").encode())]:
        path=HERE/name
        if path.exists():
            assert path.read_bytes()==bytes_
        else:
            path.write_bytes(bytes_)
    print(result)


if __name__=="__main__":
    main()

"""Build teacher-only first-maximum sidecars and independently extract first IDs from candidate logits."""
from hashlib import sha256
from pathlib import Path
import struct
import sys

HERE=Path(__file__).resolve().parent
from replay import MAGIC
BLOCK=HERE.parent/"block-holdout"
sys.path.insert(0,str(BLOCK))
from seal_records import native_row,oracle
from plan import read,freeze,file_hash,RAW,NAMES,V
from predict import indexes,candidates,meter



def store(path,blob):
    if path.exists():
        assert path.read_bytes()==blob
    else:
        path.write_bytes(blob)


def main():
    plan,_,signed=indexes()
    ledger=read(BLOCK/"teacher.json")
    for seg in ledger["captured"]:
        assert file_hash(RAW/"teacher"/seg["file"])==seg["sha256"]
    work=HERE/"messages"
    work.mkdir(exist_ok=True)
    # Complete every teacher-only write before opening candidate arrays.
    for c in plan["blocks"]:
        js=plan["frames"][str(c)]["positions"]
        word=0
        for i,j in enumerate(js):
            blob=native_row(ledger["captured"],c,j)
            decoded=oracle.subset(blob,V)[1]
            word |= int(decoded.argmax())<<((V-1).bit_length()*i)
        origin=sha256((BLOCK/"messages"/(str(c)+".qcert")).read_bytes()).digest()
        data=MAGIC+struct.pack("<III",c,len(js),V)+origin+word.to_bytes(((V-1).bit_length()*len(js)+7)//8,"little")
        store(work/(str(c)+".topid"),data+sha256(data).digest())
    output={}
    for c in plan["blocks"]:
        arr=candidates(NAMES,c,signed,meter())
        output[str(c)]=dict(positions=plan["frames"][str(c)]["positions"],
                       ids={n:list(map(int,arr[n].argmax(axis=1))) for n in NAMES},
                       arrays={n:signed[n,c]["sha256"] for n in NAMES})
    freeze(HERE/"candidate-tops.json",output)


if __name__=="__main__":
    main()

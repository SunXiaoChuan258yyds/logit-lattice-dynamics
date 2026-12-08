"""Build a deterministic executable replay with its compact receipts, all first messages and native scored fields."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
import json

HERE=Path(__file__).resolve().parent
MAIN=b'''import runpy,sys,tempfile
from pathlib import Path
from zipfile import ZipFile
with tempfile.TemporaryDirectory(prefix="block-replay-") as folder:
    with ZipFile(sys.argv[0]) as bundle:
        for name in bundle.namelist():
            if name.startswith("inputs/") and not name.endswith("/"):
                rel=Path(name).relative_to("inputs")
                if any(p in ("..","") for p in rel.parts):raise ValueError("Invalid archive path")
                path=Path(folder)/rel
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(bundle.read(name))
    for script in ("verify_block.py","block_tables.py"):
        runpy.run_path(str(Path(folder)/script),run_name="__main__")
'''

def main():
    fixed=["verify_block.py","block_tables.py","draw.json","public-panel.json","predictions.json","reveal.json","results.json",
           "native-fields.f64.gz","sealed.json","teacher.json","weight.json","timing.json","costs.json"]
    files={name:(HERE/name).read_bytes() for name in fixed}
    for path in sorted((HERE/"forwards").glob("*.json"))+sorted((HERE/"messages").glob("*.qcert")):
        files[path.relative_to(HERE).as_posix()]=path.read_bytes()
    assert len(files)==len(fixed)+8+16
    mem=BytesIO()
    with ZipFile(mem,"w",compression=ZIP_DEFLATED,compresslevel=9) as z:
        for key,data in [("__main__.py",MAIN)]+[("inputs/"+k,v) for k,v in sorted(files.items())]:
            entry=ZipInfo(key,date_time=(2020,1,1,0,0,0));entry.compress_type=ZIP_DEFLATED;entry.external_attr=0o644<<16
            z.writestr(entry,data,compresslevel=9)
    blob=mem.getvalue();dest=HERE/"block-tables.pyz"
    if dest.exists():assert dest.read_bytes()==blob
    else:dest.write_bytes(blob)
    print(len(blob),sha256(blob).hexdigest())
if __name__=="__main__":main()

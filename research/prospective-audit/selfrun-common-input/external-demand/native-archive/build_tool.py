"""Build a reproducible, portable Python zipapp containing the packer and shared row codec."""
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

HERE=Path(__file__).resolve().parent


def build(output):
    with ZipFile(output,"w") as z:
        for filename,source in (("__main__.py",HERE/"archive.py"),("codec.py",HERE.parent/"cross-evaluator/codec.py")):
            item=ZipInfo(filename,date_time=(1980,1,1,0,0,0))
            item.create_system=3
            item.external_attr=0o100644<<16
            data=source.read_bytes().replace(b"\r\n",b"\n")
            z.writestr(item,data,compress_type=ZIP_DEFLATED,compresslevel=9)


if __name__=="__main__":
    build(HERE/"native-archive.pyz")

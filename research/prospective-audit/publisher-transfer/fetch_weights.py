"""Use the existing resumable HF range downloader on this study's pinned inventory."""
import argparse
from pathlib import Path

from study import HERE,WORK
import fetch


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",default=WORK,type=Path)
    p.add_argument("--proxy")
    p.add_argument("--workers",default=20,type=int)
    a=p.parse_args()
    fetch.HERE=HERE
    fetch.fetch(a.work,a.proxy,a.workers)


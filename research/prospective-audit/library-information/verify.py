"""Portable check of the theory examples, physical rank witnesses and message table."""
import subprocess
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
CHECKS=[
    ("small_cases.py",),
    ("replay.py",),
    ("physical.py",),
    ("mixed.py",),
    ("extend.py",),
    ("filled.py","--width","4"),
    ("filled.py","--width","6"),
    ("six_bit.py",),
    ("decisions.py",),
]


if __name__=="__main__":
    for name,*args in CHECKS:
        subprocess.run([sys.executable,"-B",str(HERE/name),*args],check=True)


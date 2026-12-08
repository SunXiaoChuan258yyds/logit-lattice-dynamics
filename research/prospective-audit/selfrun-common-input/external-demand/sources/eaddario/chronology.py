"""Find the earliest README revision with today's exact labelled comparison rows."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import tempfile

from capture import BASE, read, write
from extract import extract


def chronological_receipts(proxy):
    inv, ledger = read("inventory.json"), read("tables.json")
    def one(item):
        repo, entry = item
        targets = {line for p in entry["primary"] for line in (p["optimized_line"], p["comparator_line"])}
        def key(row):
            return tuple(row.get(k) for k in ("label", "ppl", "rho", "kld"))
        expected = {key(r) for t in entry["tables"] for r in t["rows"] if r["line"] in targets}
        with tempfile.TemporaryDirectory(prefix="hfcard-") as td:
            path = Path(td)/"h.git"
            cmd = ["git","-c","core.longpaths=true"]
            if proxy:
                cmd += ["-c",f"http.proxy={proxy}"]
            def git(*args):
                return subprocess.check_output(cmd+list(args),env={**os.environ,"GIT_TERMINAL_PROMPT":"0"})
            git("clone","--quiet","--bare",f"{BASE}/{repo}",str(path))
            ref = inv[repo]["head"]
            history = git("-C",str(path),"log","--reverse","--format=%H%x09%cI",ref,"--","README.md").decode().splitlines()
            seen = []
            for commit in history:
                sha, date = commit.split("\t")
                card = git("-C",str(path),"show",sha+":README.md").decode("utf-8-sig")
                tables = extract(repo,{"head":sha},card)
                keys = {key(r) for t in tables for r in t["rows"]}
                matches = len(expected & keys)
                stamp = datetime.fromisoformat(date.replace("Z","+00:00")).astimezone(timezone.utc).isoformat().replace("+00:00","Z")
                seen.append(dict(revision=sha,date=stamp,matching_rows=matches))
            full = next(x for x in seen if x["matching_rows"]==len(expected))
            assert seen[-1]["matching_rows"]==len(expected)
            return repo,dict(expected_rows=len(expected),first_complete=full,card_history=seen)
    with ThreadPoolExecutor(4) as pool:
        out=dict(pool.map(one,[(k,v) for k,v in ledger.items() if v["primary"]]))
    write("chronology.json",out)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--proxy")
    chronological_receipts(parser.parse_args().proxy)

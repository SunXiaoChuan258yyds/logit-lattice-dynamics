"""Fetch twelve fixed Project Gutenberg titles and select two hashed English paragraphs per book."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import time
import urllib.error
import urllib.request

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[4]
BOOKS = (11, 1342, 84, 2701, 1661, 98, 76, 120, 35, 174, 219, 1260)
SALT = "postcache-natural-v1"
WORD = re.compile(r"[A-Za-z]+(?:[’'-][A-Za-z]+)*")
END = re.compile(r"""[.!?…][”’"'\)\]\*_]*$""")
EXCLUDE = re.compile(r"\b(gutenberg|illustration[s]?|table of contents|contents|transcriber[’']?s?)\b", re.I)
BOUND = r"(?im)^\s*\*{3}\s*{which} OF (?:THE|THIS) PROJECT GUTENBERG EBOOK\b[^\n]*?\*{3}[ \t]*$"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing {path.name} differs")
    else:
        temp = path.with_suffix(path.suffix+".part")
        temp.write_bytes(data)
        temp.replace(path)


def json_file(path, obj):
    save(path, (json.dumps(obj, indent=2, ensure_ascii=False)+"\n").encode("utf-8"))


def unpack(raw):
    text = raw.decode("utf-8-sig").replace("\r\n","\n").replace("\r","\n")
    start = re.search(BOUND.replace("{which}", "START"), text)
    stop = re.search(BOUND.replace("{which}", "END"), text)
    if not start or not stop or start.end() >= stop.start():
        raise ValueError("Missing Gutenberg body bounds")
    header = text[:start.start()]
    def field(name):
        match = re.search("^"+name+r":\s*(.+?)(?=\n\s*\n|\Z)", header, re.M|re.S)
        if not match:
            raise ValueError(f"Missing {name} header")
        return " ".join(match.group(1).split())
    return field("Title"), field("Author"), text[start.end():stop.start()]


def fetch(book, source_dir):
    source = source_dir/f"pg{book}.txt"
    receipt = source_dir/f"pg{book}.json"
    if source.is_file() and receipt.is_file():
        record = json.loads(receipt.read_bytes())
        if sha(source.read_bytes()) != record["source_sha256"]:
            raise ValueError(f"Cached book {book} has changed")
        return record
    urls = (f"https://www.gutenberg.org/cache/epub/{book}/pg{book}.txt",
            f"https://www.gutenberg.org/ebooks/{book}.txt.utf-8")
    failures = []
    for url in urls:
        for attempt in range(2):
            try:
                req = urllib.request.Request(url, headers={"User-Agent":"Fixed public-domain research corpus/1.0"})
                with urllib.request.urlopen(req, timeout=45) as response:
                    raw = response.read()
                    resolved = response.geturl()
                title, author, _ = unpack(raw)
                record = dict(book_id=book, title=title, author=author, requested_url=url, url=resolved,
                              catalog_url=f"https://www.gutenberg.org/ebooks/{book}", source_file=source.name,
                              source_sha256=sha(raw), source_bytes=len(raw), status="ok")
                save(source,raw)
                json_file(receipt,record)
                print(f"Fetched {book}: {len(raw)} bytes", flush=True)
                return record
            except (OSError, ValueError, urllib.error.URLError) as exc:
                failures.append(f"{url} attempt {attempt+1}: {exc}")
                time.sleep(1)
    return dict(book_id=book,status="failed",errors=failures)


def selected(book, body):
    accepted = []
    chunks = [p for p in re.split(r"\n[ \t]*\n(?:[ \t]*\n)*", body.strip()) if p.strip()]
    for ordinal, raw in enumerate(chunks, start=1):
        para = " ".join(raw.split())
        words = WORD.findall(para)
        if not (50 <= len(words) <= 110 and END.search(para) and re.search("[a-z]",para)
                and re.search("[A-Z]",para) and not EXCLUDE.search(para)):
            continue
        key = (SALT+str(book)+str(ordinal)+para).encode("utf-8")
        accepted.append((sha(key),ordinal,para,len(words)))
    chosen = []
    for rank, ordinal, para, count in sorted(accepted):
        if any(old["text"] == para for old in chosen):
            continue
        chosen.append(dict(ordinal1=ordinal, text=para, words=count, text_sha256=sha(para.encode("utf-8")),
                           selection_sha256=rank))
        if len(chosen)==2:
            break
    if len(chosen) != 2:
        raise ValueError(f"Book {book}: fewer than two distinct eligible paragraphs")
    return len(chunks),len(accepted),chosen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", type=Path, default=BASE/"selfrun-common-input/natural/sources")
    p.add_argument("--output", type=Path, default=HERE)
    args = p.parse_args()
    with ThreadPoolExecutor(max_workers=2) as pool:
        books = list(pool.map(lambda b: fetch(b,args.sources), BOOKS))
    panels = [[],[]]
    for i, record in enumerate(books):
        if record["status"] != "ok":
            continue
        b = record["book_id"]
        raw = (args.sources/record["source_file"]).read_bytes()
        _, _, body = unpack(raw)
        try:
            n,k,selection = selected(b,body)
        except ValueError as exc:
            record.update(status="failed",error=str(exc))
            continue
        record.update(nonempty_body_paragraphs=n,eligible_paragraphs=k,selected=[])
        for panel, paragraph in enumerate(selection):
            text = paragraph.pop("text")
            doc_id = f"doc{i+1:02d}"
            panels[panel].append(dict(id=doc_id,text=text))
            record["selected"].append(dict(panel=panel+1,id=doc_id,**paragraph))
    for panel, docs in enumerate(panels,start=1):
        json_file(args.output/f"panel{panel}/documents.json",docs)
    json_file(args.output/"sources.json", dict(salt=SALT,books=books,
              panel_documents_sha256={f"panel{i}":sha((args.output/f"panel{i}"/"documents.json").read_bytes())
                                      for i in (1,2)}))
    print(f"Retrieved and selected {len(panels[0])}/{len(BOOKS)} titles", flush=True)


if __name__ == "__main__":
    main()

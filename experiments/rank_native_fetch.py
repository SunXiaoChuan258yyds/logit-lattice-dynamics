"""Fetch the pinned public model, corpus and Windows CPU binaries into one local directory."""
import argparse
from pathlib import Path
import shutil
from urllib.request import Request, urlopen
from zipfile import ZipFile

from rank_native_gguf import digest_file


BINARY = '04c1a3b5716e9b84843325049d6acca03e5a5ade3a8d2345f6e1546f155c1d68'
WEIGHT = '9d00c56fe60a70659db0d905dfec6b95ea52b8d5f3f8c9b1229448b04402e6bf'
CORPUS = '0612e45914359e4b36d187ef2bfeaf66fc8933210925be985c5fbf6a9e311036'


def fetch(dest, url, sha):
    if dest.is_file():
        if digest_file(dest) != sha:
            raise ValueError(f'Unexpected existing file: {dest}')
        return
    temp = dest.with_suffix(dest.suffix+'.part')
    with urlopen(Request(url, headers={'User-Agent':'native-ranking-reproduction/1.0'}), timeout=180) as response:
        with temp.open('wb') as out:
            shutil.copyfileobj(response, out, length=1<<20)
    if digest_file(temp) != sha:
        raise ValueError(f'Checksum mismatch for {url}')
    temp.replace(dest)


def inputs(root):
    root.mkdir(parents=True,exist_ok=True)
    model = 'SmolLM2-135M-BF16.gguf'
    fetch(root/model, 'https://huggingface.co/ggml-org/SmolLM2-135M-GGUF/resolve/'
          +'1076b85d135017971845b19b8d07df1479155988/'+model, WEIGHT)
    fetch(root/'en_ewt-ud-test.conllu', 'https://raw.githubusercontent.com/UniversalDependencies/'
          +'UD_English-EWT/r2.15/en_ewt-ud-test.conllu', CORPUS)
    archive=root/'llama-b13032-bin-win-cpu-x64.zip'
    fetch(archive,'https://github.com/ggml-org/llama.cpp/releases/download/b13032/'+archive.name,BINARY)
    binary=root/'llama-bin'
    binary.mkdir(exist_ok=True)
    with ZipFile(archive) as z:
        for entry in z.infolist():
            file=Path(entry.filename).name
            if file.endswith('.dll') or file=='llama-quantize.exe':
                with z.open(entry) as source,(binary/file).open('wb') as dest:
                    shutil.copyfileobj(source,dest)
    archive.unlink()


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    inputs(parser.parse_args().output)

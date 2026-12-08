"""Replay the locked Windows llama.cpp forwards and the source-compiled native KL score."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np

HERE = Path(__file__).resolve().parent
COMMIT = 'c9333c17839f61690004985972fb17619f7cd497'
PROTOCOL = {'PROTOCOL.md': '12f4f4479881547c85ea175eb0e99f8ed121d7130f81af3cc73663d5c2cf7e43',
            'PROTOCOL-ADDENDUM.md': '504a4746ffeaa56b802893b7d64f94f521759376a7e943486d690484aeb1bdd6'}


def digest(p):
    hash_ = hashlib.sha256()
    with p.open('rb') as stream:
        for chunk in iter(lambda:stream.read(4 << 20), b''):
            hash_.update(chunk)
    return hash_.hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def save(p, data):
    blob = (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    tmp = p.with_suffix('.partial')
    tmp.write_bytes(blob)
    tmp.replace(p)


def check(check, reason):
    if not check:
        raise RuntimeError(reason)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True, type=Path)
    parser.add_argument('--raw-base', type=Path)
    parser.add_argument('--output', type=Path, default=HERE)
    parser.add_argument('--stage', choices=('score', 'forward'), required=True)
    parser.add_argument('--zig', type=Path)
    args = parser.parse_args()
    repo = args.repo.resolve()
    raw = (args.raw_base or repo.parent).resolve()
    out = args.output.resolve()
    out.mkdir(exist_ok=True, parents=True)
    # The shared checkout can advance while this run is in progress. Bind all
    # source and acquisition trees actually consumed to the requested commit.
    prefix = 'research/prospective-audit/'
    trees = ['experiments', prefix+'native/orbits', prefix+'geometry/progressive',
             prefix+'selfrun-common-input/service-trial', prefix+'selfrun-common-input/publisher-forecast',
             prefix+'selfrun-common-input/external-demand/native-sufficiency',
             prefix+'selfrun-common-input/external-demand/finite-menu-game']
    subprocess.run(['git','-C',str(repo),'diff','--quiet','--no-renames',
                    '--diff-filter=DMT',COMMIT,'--',*trees],check=True)
    for name, binding in PROTOCOL.items():
        check(digest(HERE/name) == binding, 'protocol binding differs')
    study = repo/'research/prospective-audit/selfrun-common-input'
    acquisition = study/'service-trial/acquisition'
    trial = raw/'selfrun-service-trial'
    raws = trial/'captures'
    names = sorted(read(acquisition/'sources.json')['objects'])
    sources = read(acquisition/'sources.json')
    frame = read(raws/'rows.json')
    recorded = read(acquisition/'tokenizer-audit.json')
    check(digest(raws/'rows.json') == digest(acquisition/'rows.json') == recorded['rows_sha256'], 'row binding differs')
    check(digest(trial/'documents.json') == sources['documents_sha256'], 'document binding differs')
    check(digest(trial/'sources/inaugural.zip') == sources['corpus_sha256'], 'corpus binding differs')
    check(len(set(o['data_section_sha256'] for o in recorded['layouts'].values())) == len(names) == 8, 'distinct Gemma payloads required')
    check(len(set(o['tokenizer_keys_sha256'] for o in recorded['layouts'].values())) == 1, 'vocabulary differs')
    captures = read(acquisition/'candidates-capture.json')['candidates']
    captures['teacher'] = read(acquisition/'teacher-capture.json')
    arrays, bindings = {}, {}
    for n in names:
        cap = read(raws/(n+'-capture.json'))
        weight = trial/'weights'/(n+'.gguf')
        p = raws/(n+'.npy')
        check(cap == captures[n] and digest(weight) == sources['objects'][n]['sha256'] == cap['model_sha256'] and weight.stat().st_size == sources['objects'][n]['size'], 'weight/capture mismatch '+n)
        check(digest(p) == cap['sha256'] and cap['rows_sha256'] == recorded['rows_sha256'], 'array binding differs '+n)
        arrays[n] = np.load(p, allow_pickle=False, mmap_mode='r')
        check(arrays[n].shape == (24,262144) and arrays[n].dtype.str == '<f4', 'wrong shape')
        bindings[n] = {'array_sha256':cap['sha256'], 'weight':sources['objects'][n], 'tensor_data_sha256':recorded['layouts'][n]['data_section_sha256']}
    if args.stage == 'forward':
        sys.path.insert(0,str(acquisition))
        import live_worker
        live_worker.BIN = raw/'native-cache/bin'
        live_worker.WEIGHTS = trial/'weights'
        for lib, binding in recorded['runtime_binaries'].items():
            check(digest(live_worker.BIN/lib) == binding, 'runtime differs '+lib)
        done = {}
        for n in names:
            z, time = live_worker.forward(n,frame['documents'],recorded['context_size'])
            check(np.array_equal(z.view('<u4'),arrays[n].view('<u4')), 'fresh logits differ '+n)
            done[n] = {'raw_sha256': hashlib.sha256(z.tobytes()).hexdigest(), 'array_file_sha256':bindings[n]['array_sha256'], 'elapsed_seconds':time['total']['wall_s']}
            del z
            save(out/'fresh-forwards.json', {'commit':COMMIT, 'protocols':PROTOCOL, 'runtime_binaries':recorded['runtime_binaries'], 'required':names, 'completed':done})
            print('fresh forward matched',n, flush=True)
        return
    sys.path.insert(0,str(study/'external-demand/native-sufficiency'))
    sys.path.insert(0,str(repo/'research/prospective-audit/native/orbits'))
    from native_oracle import compiled_oracle, ZIG, subset
    from check_cpp_writer import compiled_writer
    source = raw/'native-cache/upstream-perplexity.cpp'
    compiler = (args.zig or ZIG).resolve()
    pframe = read(study/'publisher-forecast/frame.json')
    psource = read(study/'publisher-forecast/sources.json')['models']
    inventory = {}
    for fam, rec in pframe.items():
        items = {}
        for n,obj in psource[fam]['objects'].items():
            weight = raw/'publisher-forecast-raw/weights'/(obj['sha256']+'.gguf')
            check(digest(weight) == rec['models'][n]['file_sha256'] == obj['sha256'] and weight.stat().st_size == obj['size'], 'publisher file differs')
            items[n] = {'named_sha256':rec['models'][n]['named_sha256'], 'file_sha256':obj['sha256'], 'source':obj}
        inventory[fam] = {'files':items, 'distinct_named_weights':len(set(q['named_sha256'] for q in items.values())), 'eligible_disjoint_3_by_3':len(set(q['named_sha256'] for q in items.values()))>=6}
    check(not any(v['eligible_disjoint_3_by_3'] for v in inventory.values()), 'publisher catalogue eligibility changed')
    rows = []
    docs = {d['id']:d for d in frame['documents']}
    with compiled_writer(source, compiler) as (write, writer), compiled_oracle(source, compiler) as oracle:
        for pos, row in enumerate(frame['rows']):
            check(row['row'] == pos and row['target_id'] == docs[row['doc']]['token_ids'][row['position0']+1], 'target changed')
            matrix, word_hash = [], []
            for t in names:
                words = write(arrays[t][pos]); v = arrays[t].shape[1]
                _, lp, ids = subset(words, v)
                word_hash.append(hashlib.sha256(words.tobytes()).hexdigest())
                scores = []
                for a in names:
                    if a == t:
                        scores.append(None)
                        continue
                    z, target = arrays[a][pos], row['target_id']
                    s = oracle.score(z, words, target)['kld']
                    s2 = oracle.sparse_score(z,ids,lp[ids],target,lp[target],int(lp.argmax()))['kld']
                    check(s.hex() == s2.hex() and np.isfinite(s), 'native implementations differ')
                    scores.append(s.hex())
                matrix.append(scores)
            rows.append(dict(row, scores_hex=matrix, native_word_sha256=word_hash))
            print('native row', pos + 1, 'of', len(frame['rows']), flush=True)
        metadata = oracle.metadata
    save(out/'native-ledger.json', {'commit':COMMIT,'protocols':PROTOCOL,'inputs':bindings,'rows_sha256':recorded['rows_sha256'], 'documents_sha256':sources['documents_sha256'],'corpus_source':sources['corpus_source'],'source_revision':sources['model_revision'],'publisher_inventory':inventory,'names':names,'writer':writer,'scorer':metadata,'native_matches':len(rows)*len(names)*(len(names)-1),'rows':rows})


if __name__ == '__main__':
    main()


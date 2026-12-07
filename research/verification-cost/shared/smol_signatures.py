"""Compare the equivalence classes of one WikiText article to the complete template."""
import json
import hashlib
import numpy as np
from shared_permutation import OUT,load,partition

def run():
    z,_,_,cases=load('smol')
    cutoff=np.partition(z,-512,axis=1)[:,-512]
    movable=np.flatnonzero((z<cutoff[:,None]).all(axis=0))
    def grouped(rows):
        return sorted([sorted(map(int,g)) for g in partition(z,movable,rows)])
    all_groups=grouped(np.arange(len(z)))
    entries=[]
    for article in np.unique(cases):
        rows=np.flatnonzero(cases==article)
        g=grouped(rows)
        entries.append(dict(article=article,rows=rows.tolist(),all_remaining_groups_equal_across_entire_template=g==all_groups))
    assert all(r['all_remaining_groups_equal_across_entire_template'] for r in entries)
    report=dict(panel='smol',template_rows=len(z),movable=len(movable),singleton_count=len(movable)-sum(map(len,all_groups)),
                complete_nonsingleton_groups=all_groups,articles=entries)
    (OUT/'smol-signatures.json').write_text(json.dumps(report,indent=2),'utf8')
    print(all_groups,len(entries))

if __name__=='__main__':
    run()

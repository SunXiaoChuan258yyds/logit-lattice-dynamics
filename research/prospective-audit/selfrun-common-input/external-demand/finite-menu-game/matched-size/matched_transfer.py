"""Apply the frozen 32-position fit to the previously evaluated sixteen 32-position blocks."""
from fractions import Fraction as F
from pathlib import Path
from statistics import median
import sys
from hashlib import sha256

HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from fit_matched import GAME,read,write,sha
from transfer import ledgers,block_analysis,transfer,members

def summary(records,label):
    rows=[r[label] for r in records];v=[F(r["worst"]) for r in rows]
    return dict(passed=sum(x<=F(1,10000) for x in v),passing_blocks=[r["block"] for r,x in zip(records,v) if x<=F(1,10000)],
                median_worst=str(median(v)),maximum_worst=str(max(v)),maximum_blocks=[r["block"] for r,x in zip(records,v) if x==max(v)])
def main():
    locked=read(HERE/"train.json");names,unit,tables,published,order=ledgers()
    assert names==locked["names"] and tuple(locked["published_encoder"])==published
    matched=tuple(locked["minimum"]["best_cells"]);old=read(GAME/"transfer.json")
    def actions(key):
        return {(int(c),int(m)):a for c,menu in locked[key].items() for m,a in menu.items()}
    fitted=actions("frozen_reader");refit=actions("published_encoder_matched_reader")
    _,actions383,_=block_analysis(tables[147]);out=[]
    for c in order:
        costs,adaptive,gaps=block_analysis(tables[c])
        def risk(part,act):
            val,t,m,a=transfer(part,act,gaps)
            return dict(worst=str(F(val,unit)),pass_threshold=(10000*val<=unit),teacher=names[t],
                        menu=[names[j] for j in members(m)],chosen=names[a])
        row=dict(block=c,matched_frozen=risk(matched,fitted),matched_conditional_oracle=risk(matched,adaptive),
                 published_frozen=risk(published,actions383),published_conditional_oracle=risk(published,adaptive),
                 published_cells_matched_actions=risk(published,refit))
        baseline=next(r for r in old["blocks"] if r["block"]==c)
        assert row["published_frozen"]["worst"]==baseline["old_decoder_excess"]["exact"]
        assert row["published_conditional_oracle"]["worst"]==baseline["same_encoder_oracle"]["exact"]
        assert F(row["matched_conditional_oracle"]["worst"])==F(max(costs[k] for k in matched),unit)
        assert F(row["matched_conditional_oracle"]["worst"])<=F(row["matched_frozen"]["worst"])
        out.append(row)
    fields=[k for k in out[0] if k!="block"]
    groups={k:summary(out,k) for k in fields}
    changes={}
    for new,base in (("matched_frozen","published_frozen"),("matched_conditional_oracle","published_conditional_oracle")):
        changes[new]=dict(newly_passing=[r["block"] for r in out if r[new]["pass_threshold"] and not r[base]["pass_threshold"]],
                          newly_failing=[r["block"] for r in out if not r[new]["pass_threshold"] and r[base]["pass_threshold"]])
    result=dict(post_hoc_design="a4eb163",fit_commit="b9e8f75",fit_sha256=sha((HERE/"train.json").read_bytes()),
        published_transfer_sha256=sha((GAME/"transfer.json").read_bytes()),heldout_ledger_index_sha256=sha((GAME/"cross.json").read_bytes()),
        roster=names,published_partition=[[names[j] for j in members(c)] for c in published],
        matched_partition=[[names[j] for j in members(c)] for c in matched],threshold="1/10000",block_menu_inputs=399,
        blocks=out,aggregate=groups,pass_changes=changes)
    write(HERE/"results.json",result)
    for k,g in groups.items():
        print(k,g["passed"],float(F(g["median_worst"])),float(F(g["maximum_worst"])),g["passing_blocks"])
    print(changes)
if __name__=="__main__":main()

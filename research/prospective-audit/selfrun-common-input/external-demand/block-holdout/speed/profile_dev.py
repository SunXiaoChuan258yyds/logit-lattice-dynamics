"""Profile only the first development block's October request in the original reader."""
from collections import Counter
import cProfile
from pathlib import Path
import pstats
from compiled import HERE
from plan import freeze
from predict import indexes,candidates,count_session,meter,kernel

def main():
    plan,public,signed=indexes();c=plan["blocks"][0];js=plan["frames"][str(c)]["positions"]
    charge=meter();arr=candidates(plan["menus"][3],c,signed,charge);prof=cProfile.Profile()
    with kernel() as (_,norm,meta):
        prof.runcall(count_session,c,js,plan["teacher"]["sha256"],[3],public,arr,norm,charge)
    st=pstats.Stats(prof)
    items=[]
    for (fn,line,func),(cc,n,own,cum,_) in st.stats.items():
        if func in ("row_stats","squared_norm","ticks","sum_int","read","read_varint","normalizer") or (Path(fn).name=="certificate.py" and func=="<genexpr>"):
            items.append(dict(file=Path(fn).name,line=line,function=func,calls=n,self_seconds=own,inclusive_seconds=cum))
    freeze(HERE/"profile-dev.json",dict(block=c,session="October three-candidate menu",profiled_total_seconds=st.total_tt,
        note="One diagnostic invocation. cProfile overhead is included; nested times do not add. Candidate files were already loaded.",functions=items))
    print(st.total_tt)
if __name__=="__main__":main()

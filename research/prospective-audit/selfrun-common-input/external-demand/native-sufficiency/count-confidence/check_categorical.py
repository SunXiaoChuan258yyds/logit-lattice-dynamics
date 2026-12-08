"""Exact small examples for stratification, a one-draw boundary and single-archive reader replay."""
from fractions import Fraction as F
from itertools import chain

from categorical_reader import HERE, CROSS, RAW, coefficients, intervals, kernel, native_pair, np, observed
from validate import f,read


def fixture():
    # Row sizes, masses and supports differ. Expand all physical samples by hand.
    za=np.array([1,-2,3,0],dtype="<f4")
    zb=np.array([3,-1,-1,0],dtype="<f4")
    values=[2,1,-4,0]
    masses=[F(1,2),F(3,4)]
    lists=[[0,0,1],[2,3]]
    rows=[]
    for m,ids in zip(masses,lists):
        coefs=coefficients(za,zb,4,0.,m,lambda z:0.)
        row=(0,int(m*2**47),len(ids),{j:ids.count(j) for j in set(ids)})
        rows.append(observed(row,coefs))
    out=intervals(rows)
    n,total=2,5
    center=F(min(values)+max(values),2)
    samples=list(chain.from_iterable((F(total,n)*m/len(ids)*(values[j]-center) for j in ids)
                                     for m,ids in zip(masses,lists)))
    var=sum((x-sum(samples)/total)**2 for x in samples)/(total-1)
    point=sum(m*sum(values[j] for j in ids)/len(ids) for m,ids in zip(masses,lists))/n
    assert f(out["point"])==point and out["observed_scaled_variance"]==float(var)
    hoeff=sum((m*6)**2/len(ids) for m,ids in zip(masses,lists))/n**2
    assert out["hoeffding_coefficient"]==float(hoeff)
    for count in (0,1):
        m=F(count)
        coefs=coefficients(za,zb,4,0.,m,lambda z:0.)
        row=(0,int(m*2**47),count,{1:1} if count else {})
        result=intervals([observed(row,coefs)])
        radius=f(result["intervals"]["128"]["empirical_bernstein"]["sampling_radius"])
        assert radius==(6 if count else 0)
    print("Expanded weighted sample variance, stratified coefficient, zero- and one-draw boundaries checked.")


if __name__=="__main__":
    fixture()
    a,b="target","naive"
    with kernel() as (_,norm,_):
        ans=native_pair(HERE/"qwen-310400.catcert",CROSS/"forwards"/(a+".json"),RAW/"candidate-rows"/a,
                        CROSS/"forwards"/(b+".json"),RAW/"candidate-rows"/b,norm)
    issued=read(HERE/"categorical-intervals.json")["requests"]["qwen/target-naive"]["310400"]
    assert ans==issued
    print("A single received histogram and one candidate pair reproduce the full issued menu record.")

"""Exact capacity for arbitrary support with one independent binary32 slot per retained ID."""
from math import comb, lgamma, log


def maximum_head(vocab, grid):
    # Removing the shared 44-byte frame leaves 8+V available bytes for each row.
    bits=8*(8+vocab-(8+vocab//2 if grid else 4))
    # The approximation only locates the boundary; final checks use integer binomial coefficients.
    def approximate(k):
        return 32*k+(lgamma(vocab+1)-lgamma(k+1)-lgamma(vocab-k+1))/log(2)
    lo,hi=0,min(bits//32,vocab//2)+1
    while hi-lo>1:
        k=(lo+hi)//2
        if approximate(k)<=bits:
            lo=k
        else:
            hi=k
    def required(k):
        return 32*k+(comb(vocab,k)-1).bit_length()
    while required(lo)>bits:
        lo-=1
    while required(lo+1)<=bits:
        lo+=1
    return lo,required(lo),bits


if __name__=="__main__":
    for v in (49152,151936):
        for grid in (False,True):
            upper,bits,available=maximum_head(v,grid)
            kbitmap=(available-8*((v+7)//8))//32
            print(v,"mixed" if grid else "sparse","bitmap",kbitmap,"optimal support encoding",upper,
                  "actual / attainable",f"{kbitmap/upper:.6f}","used and available bits",bits,available)

# A bound on the logarithm in the pinned Windows writer

For the scalar double \(\log\) entry of the x64 UCRT file with SHA-256 \(\texttt{dedb7611e1abc1ff3852dcac3d4c93a048d729e25b061973b9969f22698f14ca}\), the observed nonzero dispatch flag selects the FMA path. Under round-to-nearest, for every binary64 argument \(0.9\le x\le 2^{25}\) its returned value differs from \(\log x\) by less than \(10^{-7}\) in absolute value. This is a bound on this function, binary and path. It does not give the error of NumPy, another CRT, or a different dispatch. The finite-row counterexamples and the portable mass packet can be reproduced without this platform assertion.

## General positive branch

The export has RVA 0xa8c60. Its dispatch at 0xa8c6a selects 0xa8f20 on this machine (nonzero flag, observed value 3). The two relevant instruction ranges and the mathematical constants and tables are bound in [the checker](ucrt_log.py). The supported interval contains only positive normal inputs. Extract the binary exponent \(e\) and set \(m=x/2^{e+1}\in[1/2,1)\). The input branch at 0xa8fa1 sends \(|x-1|<1/16\) to the near-one computation. The comparison is exact near either boundary by Sterbenz's lemma.

On the other branch, the high eight fraction bits and the next bit at 0xa8f7b–0xa8faf select \(j=\lfloor256(2m-1)+1/2\rfloor\in\{0,\ldots,256\}\). The bitwise OR with the exponent for \(1/2\) gives \(F=(1+j/256)/2\); at \(j=256\) it gives exactly 1. Subtracting \(F-m\) is exact. The table reciprocal \(R_j\) differs from \(1/F\) by at most \(2^{-52}\), checked as a rational identity for each of the 257 entries. Put \(r=(F-m)/F\). We have \(|F-m|\le1/1024\), \(|r|\le1/512\), and the computed \(r'=\mathrm{RN}((F-m)R_j)\) differs from it by at most \(4u/512\) for \(u=2^{-53}\).

The polynomial instructions from 0xa8fdb through 0xa9017 implement, with the binary64 coefficients,
\[
r' +(r')^2(1/2+r'/3)+(r')^4(1/4+r'(1/5+r'/6)).
\]
The signed result after 0xa9048 is the split-table sum for \(e\log2+\log(2F)\) minus this polynomial. The exact logarithm equals \(e\log 2+\log(2F)+\log(1-r)\). The analytic truncation error is at most \((1/512)^7/[7(1-1/512)]\). Each split table pair for \(\log(2F)\) and \(\log2\) is within \(2^{-52}\) of its target, verified using the neighboring 85-significant-digit Decimal values around the correctly rounded natural logarithm; all the arguments are exact terminating dyadics. The split-table error in the result is bounded by \(26\cdot2^{-52}\).

## Near one

Here \(d=x-1\) is exact, \(q=d/(2+d)\) and \(v=2q\). We have \(|q|\le1/31\), \(|v|\le2/31\). The instructions at 0xa9060–0xa90c3 compute, before rounding,
\[
d-dq+v^3(c_0+c_1v^2)+v^7(c_2+c_3v^2).
\]
The first difference is \(v\); \(\log x=2\operatorname{atanh}(v/2)\). The coefficient check gives \(|c_0-1/12|<10^{-10}\), \(|c_1|<0.013\), \(|c_2|<0.003\), \(|c_3|<0.0005\). Even allowing the last three terms to have adverse signs, the difference from the exact logarithm is no larger than
\[
10^{-10}|v|^3+\frac{|v|^5}{80(1-v^2/4)}
 +0.013|v|^5+0.003|v|^7+0.0005|v|^9
\]
before arithmetic roundoff. The denominator \(2+d\) is at least \(31/16\), so rounding that sum and dividing introduces at most \(4u/31\) absolute error in \(q\).

## Arithmetic and replay

The routine \(\texttt{bound_steps}\) traces both scalar arithmetic expressions in exact rational arithmetic. A node carries a magnitude bound and an absolute error. For multiplication the propagated error is \(M_1E_2+M_2E_1+E_1E_2\); addition sums errors. Rounding adds at most \(u(M+E)+2^{-1074}\). Treating a fused multiply-add as a rounded product followed by a rounded addition supplies a conservative bound using the sum of absolute magnitudes. All intermediate magnitudes here are below 27. The checker permits the above coefficient and reduction errors; both branches' floating evaluation error bounds are less than \(2^{-35}\). Combined with the analytic terms the bounds are below \(1.5\cdot10^{-14}\) on the general branch and \(2.86\cdot10^{-8}\) near one.

On the pinned Windows host run \(\texttt{python -B ucrt_log.py --capture}\) in this directory to verify the DLL and dispatch, extract the coefficients and repeat every check. The default invocation checks the recorded constants with the Python standard library on other platforms. This is an instruction-level audit with a hand-derived correspondence between the machine sequence and the two real expressions. The proof requires the recorded floating-point environment and does not claim machine-checked instruction semantics.

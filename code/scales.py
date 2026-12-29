"""Sufficient dimensions for the two explicit estimates. Natural logarithms."""
from math import log,sqrt
from decimal import Decimal as D, getcontext
getcontext().prec=48
def slack(n,r,power):
    return (r/n)*(1+(n/r).ln())*(2*n).ln()*13*10**power
def threshold(rfunc,power):
    # Search on the decreasing branch with n > r, including r proportional to n^(2/3).
    a,b=D(10),D(180)
    for _ in range(120):
        z=(a+b)/2
        n=D(10)**z
        r=rfunc(n)
        if r>n or slack(n,r,power)>1: a=z
        else: b=z
    n=D(10)**b
    print('crossing',format(n,'.7E'))
    assert abs(slack(n,rfunc(n),power)-1)<D('1e-25')
for s in [1,19940]:
    threshold(lambda n:D(20000*s),16)
threshold(lambda n:20000*n**(D(2)/3),16)
p=120000000000
t=40001*p
print('p,t,r',p,t,25000000*(t+p))
threshold(lambda n:D(25000000*(t+p)),24)
for power,alpha,lip in [(16,.001,1),(24,.00002,40)]:
    V=sqrt(86*10.**(-power))/alpha
    print('V, background, relative',V,32*lip*V+3*alpha+4e-6,108*V+24*alpha+4e-12)
print('intensity',sqrt(2*.96)-2*sqrt(2)*(.04+10/sqrt(20000)))
print('detector',1024**2/log(2*1024**2)/log(log(4*1024**2)))
print('subgroup',int(8192+127*(sqrt(8192)+2)))
print('iteration',2*(.4277+2.36*(.0005+.005*.715)),2*2.36*1.005*41)

level=D('1.72e29')
ratio=slack(level,D(20000*19940),16)
assert ratio<1 and slack(D('1.71e29'),D(20000*19940),16)>1
print("Table 1 sufficient size",level,"scaled left side",ratio)

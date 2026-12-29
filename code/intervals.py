"""Table 1. Optional interval check with python-flint, adapted to both budgets.
Use exact unit directions for stored complex samples. Mask angles are
the binary64 draws in radians, interpreted as real numbers.
"""
import os
for key in ['OMP','VECLIB_MAXIMUM','MKL','OPENBLAS','NUMEXPR','BLIS']:
    os.environ[key+'_NUM_THREADS']='1'
import csv, json, sys, resource
from pathlib import Path
import numpy as np
from flint import ctx, arb, acb
ctx.prec=96
ctx.threads=1
root=Path(__file__).resolve().parent
if len(sys.argv)>1: root=Path(sys.argv[1])
A=1024
n=A*A
rng=np.random.default_rng(20261228)
theta,other=rng.uniform(0,2*np.pi,(2,A,A))
shift=np.concatenate([theta[:,-1:],theta[:,:-1]],axis=1)
def unit(a):
    return a/abs(a)
def mask(x):
    return acb(0,float(x)).exp()
def square(z):
    return z.real*z.real+z.imag*z.imag
def saved(tag,s):
    with np.load(root/(tag+'.npz'),allow_pickle=False) as f:
        i,v=f['index'],f['value']
    assert len(i)==len(v)==len(set(i))==s and 0<=min(i)<=max(i)<n
    d={}
    for j,z in zip(i,v):
        a=acb(float(z.real),float(z.imag))
        assert abs(abs(a)-1)<arb('1e-14') and abs(a.imag)>0
        d[int(j)]=unit(a)
    return d
def initial():
    f={}
    for c in range(128):
        idx=[int(i) for i in np.arange(n).reshape(A,A)[c::128].flat]
        w=[mask(theta.flat[i]) for i in idx]
        if c==0:
            for i,z in zip(idx,w):
                f[i]=z.conjugate()
            continue
        H=sum(w)
        scores=[(z*H.conjugate()).real for z in w]
        perm=sorted(range(len(w)),key=lambda i:float(scores[i]),reverse=True)
        assert all(scores[a]>scores[b] for a,b in zip(perm,perm[1:]))
        for k,j in enumerate(perm,1):
            H-=w[j]
            if k>=2:
                if abs(H)<k: break
                assert abs(H)>k
        assert abs(H)>0 and abs(H)<k
        y=-unit(H)
        r=(abs(H)-k%2)/(2*(k//2))
        h=acb(r,(1-r*r).sqrt())
        z=[y]*(k%2)+[y*h]*(k//2)+[y*h.conjugate()]*(k//2)
        for j,t in zip(perm,z):
            f[idx[j]]=t*w[j].conjugate()
        assert abs(sum(z)+H)<arb('1e-15')
    g=f.copy()
    for i in list(f):
        if (i//A)%128==0:
            g[i]=-g[i]
    assert len(f)==len(g)==13428 and all(abs(a.imag)>0 for a in list(f.values())+list(g.values()))
    return f,g
def intensity(w,x):
    # In-place list-of-rows transform, then columns. Store only real intensities.
    u=[]
    for i in range(A):
        u.append(acb.dft([mask(t)*x.get(i*A+j,1) for j,t in enumerate(w[i])]))
    for j in range(A):
        col=acb.dft([row[j] for row in u])
        for i,z in enumerate(col):
            u[i][j]=square(z)/n
    energy=sum(map(sum,u))
    assert abs(energy-n)<arb('1e-6')
    return u
def view(w,x,y):
    a=intensity(w,x)
    b=intensity(w,y)
    return sum(sum((c-d)**2 for c,d in zip(r,s)) for r,s in zip(a,b))
def check(name,x,y,stage,cols):
    print(name,stage,len(x),len(y),flush=True)
    rec=json.loads((root/(name+'.json')).read_text())[stage]
    D=sum(square(x.get(i,1)-y.get(i,1)) for i in x.keys()|y.keys())
    assert D>10000 and abs(D.sqrt()-rec['distance'])<arb('1e-9')
    assert [len(x),len(y)]==rec['counts']
    print('sample distance',D.sqrt(),flush=True)
    stats=[]
    for j,M in enumerate([theta,other if name.startswith('independent') else shift]):
        if stage=='start' and j==0:
            # DFT of exact subgroup change lives where the common field vanishes.
            assert abs(D-4*8192)<arb('1e-12')
            stat=arb(0)
        else:
            stat=view(M,x,y)/D
        stats.append(stat)
        print('single',j+1,stat.sqrt(),flush=True)
        assert abs(stat.sqrt()-rec['views'][j])<arb('1e-10')
    joint=sum(stats).sqrt()
    raw=[D.sqrt()]+[(D*x).sqrt() for x in stats]
    print("distances",*raw,flush=True)
    print("joint",joint,"printed minus computed",arb(cols["joint"])-joint,flush=True)
    assert abs(joint-rec["ratio"])<arb("1e-10")
    for key,val in zip(("sample","first","second"),raw):
        assert abs(val-arb(cols[key]))<arb("0.005")
    for key,val in zip(("ratio1","ratio2","joint"),[z.sqrt() for z in stats]+[joint]):
        if cols[key]=="0": assert val==0
        else: assert 0 < arb(cols[key])-val < arb("0.0001")
    print("RSS",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
if __name__=="__main__":
    print("precision",ctx.prec,"threads",ctx.threads,flush=True)
    f,g=initial()
    rows=list(csv.DictReader((Path(__file__).parent/"table1.csv").open()))
    assert len(rows)==6
    for row in rows:
        s=int(row["s"])
        tag=row["design"]+("_13428" if s==13428 else "")
        x,y=(f,g) if row["stage"]=="start" else (saved(tag+"_f",s),saved(tag+"_g",s))
        check(tag,x,y,row["stage"],row)
    print("PASS. All six rows, nearest distances and upward ratios.")

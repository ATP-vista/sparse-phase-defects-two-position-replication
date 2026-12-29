"""All arrays use a leading trial dimension. No oracle support or noise level."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import csv, sys, time, resource, itertools
from pathlib import Path
import numpy as np
from scipy.fft import fftn, ifftn
from numpy.linalg import norm
ROOT=Path(__file__).resolve().parent
STEPS=100
REPS=8
def unit(z):
    return np.divide(z,abs(z),out=np.ones_like(z),where=(z!=0))
def proj(z,s):
    gain=abs(z)-z.real
    j=np.argpartition(gain,-s,axis=-1)[...,-s:]
    out=np.ones_like(z)
    np.put_along_axis(out,j,unit(np.take_along_axis(z,j,axis=-1)),axis=-1)
    return out
def trim(a,t):
    if t:
        idx=np.argpartition(abs(a),-t,axis=-1)[...,-t:]
        np.put_along_axis(a,idx,0.,axis=-1)
    return a
class Scene:
    def __init__(self,shape,w):
        self.shape=shape
        self.axes=tuple(range(-len(shape),0))
        self.w=w
        self.wc=w.conj()
        self.B,self.K,self.n=w.shape
        self.W=self.fwd(np.ones((self.B,self.n),complex))
    def fourier(self,z,inv=False):
        return (ifftn if inv else fftn)(z.reshape(z.shape[:-1]+self.shape),
                       axes=self.axes,norm='ortho',workers=1).reshape(z.shape)
    def fwd(self,x):
        return self.fourier(self.w*x[:,None,:])
    def back(self,z):
        return (self.wc*self.fourier(z,True)).sum(axis=1)
    def run(self,y,s,method,steps=STEPS):
        K=self.K
        x=np.ones((self.B,self.n),complex)
        mag=np.sqrt(np.maximum(y,0))
        ntrim=int(.005*self.n)
        gate=(abs(self.W)>=.025)
        v=self.W.copy()
        for j in range(steps):
            if method in ('amp','amp17'):
                z=self.fwd(x)
                r=trim(gate*(mag-abs(z)),ntrim)
                x=proj(x+((2.36 if method=='amp' else 1.7)/K)*self.back(unit(z)*r),s)
            elif method=='DM_PG' and j<75:
                x=proj(self.back(v)/K,s)
                Z=self.fwd(x)
                v+=mag*unit(2*Z-v)-Z
            else:
                b=self.back(mag*unit(self.fwd(x)))/K
                eta=1.7
                x=proj((1-eta)*x+eta*b,s)
        return x
def grids(n):
    r=1<<((n.bit_length()-1)//2)
    return [(n,),(r,n//r)]
def masks(shape,reps,rng):
    n=int(np.prod(shape))
    w=np.exp(2j*np.pi*rng.random((reps,2,n)))
    shift=np.roll(w[:,0].reshape((reps,)+shape),1,axis=-1).reshape(reps,n)
    return dict(one=w[:,:1],ind=w,shift=np.stack([w[:,0],shift],axis=1))
def objects(n,s,reps,rng):
    f=np.ones((reps,n),complex)
    for x in f:
        x[rng.choice(n,s,replace=False)]=np.exp(2j*np.pi*rng.random(s))
    return f
def sample(kind,distinct=False):
    hold=kind=='fresh'
    shot=kind=='poisson'
    for n in ([256,512,1024,2048,4096] if kind=='clean' else [256,1024,4096]):
        for sh in grids(n):
            for pct in ([10,30,40] if hold else [3,10,20] if shot else [1,3,6,10,20,30]):
                d=len(sh)
                seed=(79190000+100*n+10*d+pct if hold else
                      1000000*n+10000*d+10*pct+1000*int(shot))
                if distinct:
                    assert hold
                    if d==1 and pct==40: seed+=5000000
                    else: continue
                rng=np.random.default_rng(seed)
                w=masks(sh,REPS,rng)
                if hold:
                    u=w['one'][:,0]
                    v=np.roll(u.reshape((REPS,)+sh),sh[-1]//2,axis=-1).reshape(REPS,n)
                    w={'ind':w['ind'],'half':np.stack([u,v],axis=1)}
                s=round(n*pct/100)
                f=objects(n,s,REPS,rng)
                for mode,a in w.items():
                    c=Scene(sh,a)
                    ideal=abs(c.fwd(f))**2
                    cases=['spikes',10] if hold and pct==10 else []
                    for tag in ([10,100] if shot else ['clean']+cases):
                        y=ideal.copy()
                        if tag=='spikes':
                            p=max(1,int(.002*n))
                            for channel in y.reshape((-1,n)):
                                channel[rng.choice(n,p,replace=False)]=rng.uniform(4,9,p)
                        if isinstance(tag,int):
                            y=rng.poisson(y*(tag/c.K))/(tag/c.K)
                        if mode=='one': continue  # preserve the RNG stream of the pilot
                        for method in ['amp','amp17','PG','DM_PG']:
                            x=c.run(y,s,method)
                            assert np.isfinite(x).all() and np.max(abs(abs(x)-1))<1.e-10
                            assert np.max((x!=1).sum(axis=1))<=s
                            error=norm(x-f,axis=1)/norm(f-1,axis=1)
                            for i,val in enumerate(error):
                                yield [kind,n,d,pct,s,mode,seed,i,tag,method,val]

def summary(file):
    from collections import defaultdict
    data=defaultdict(list)
    for row in csv.DictReader(file.open()):
        group=row['pct'] if row['set']=='fresh' else 'all'
        data[(row['set'],group,row['mode'],row['case'],row['method'])].append(float(row['error']))
    for key in sorted(set(k[:-1] for k in data)):
        v=[np.array(data[key+(m,)]) for m in ('amp','amp17','PG','DM_PG')]
        assert len(set(map(len,v)))==1
        print(*key,len(v[0]),*(int((z<=1.e-5).sum()) if key[-1] in ('clean','spikes') else round(float(np.median(z)),6) for z in v))

if __name__=='__main__':
    rng=np.random.default_rng(97)
    c=Scene((16,16),masks((16,16),8,rng)['shift'])
    x=objects(256,13,8,rng)
    assert norm(c.back(c.fwd(x))/2-x)<1.e-10
    assert proj(np.array([[8+0j,-.6+0j,1j,0j]]),1)[0,1]==-1
    assert np.all(trim(np.array([[-90.,1.,2.,99.]]),2)==[0,1,2,0])
    file=Path('trials.csv')
    with file.open('x',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('set n dim pct s mode seed trial case method error'.split())
        for kind in ('clean','poisson','fresh'):
            writer.writerows(sample(kind))
    summary(file)

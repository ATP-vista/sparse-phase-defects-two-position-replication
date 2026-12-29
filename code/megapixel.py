"""Two fields on Z_1024 x Z_1024. Reproduce Table 1. Run in a fresh directory."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS',
          'MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import json,sys,resource
from pathlib import Path
import numpy as np
from scipy import fft,optimize

def sq(x): return float(np.vdot(x,x).real)
def phase(t): return np.exp(1j*t)
def F(x): return fft.fft2(x,norm='ortho',workers=1)
def A(x): return fft.ifft2(x,norm='ortho',workers=1)

def cancel(w,step):
    # In every nonzero coset remove the entries most aligned with the sum.
    # Replace them by unit phasors with exactly the required sum.
    f=np.ones_like(w)
    f[::step]=w[::step].conj()
    for j in range(1,step):
        a=w[j::step].flatten()
        idx=np.argsort(-(a*a.sum().conjugate()).real)
        rem=a.sum()-a[idx].cumsum()
        k=2+int(np.flatnonzero(abs(rem[1:])<=np.arange(2,a.size+1))[0])
        z=-rem[k-1]
        ang=np.angle(z)
        delta=np.arccos(np.clip((abs(z)-k%2)/(2*(k//2)),-1,1))
        repl=phase(ang+np.repeat([0.,delta,-delta],[k%2,k//2,k//2]))
        b=np.ones_like(a)
        b[idx[:k]]=repl*a[idx[:k]].conj()
        assert abs((a*b).sum())<1.e-9
        f[j::step]=b.reshape(f[j::step].shape)
    g=f.copy()
    g[::step]*=-1
    return f,g

def objective(f,g,ws):
    # derivative of the squared ratio w.r.t. the two real phase arrays
    D=sq(f-g)
    assert D>1.e-10
    L=0.
    df=np.zeros(f.shape)
    dg=df.copy()
    for w in ws:
        u,v=w*f,w*g
        a,b=F(u),F(v)
        d=abs(a)**2-abs(b)**2
        L+=sq(d)/D
        df+=(4/D)*(u.conj()*A(d*a)).imag
        dg-=(4/D)*(v.conj()*A(d*b)).imag
        del u,v,a,b,d
    h=(2*L/D)*(f.conj()*g).imag
    return L,df+h,dg-h

def evaluate(f,g,ws,s):
    counts=[int((x!=1).sum()) for x in (f,g)]
    assert max(counts)<=s and all(abs(abs(x)-1).max()<2.e-12 for x in (f,g))
    dist=np.sqrt(sq(f-g))
    ratios=[]
    for w in ws:
        diff=(abs(F(w*f))**2-abs(F(w*g))**2)/dist
        alt=(F(w*(f-g)/dist).conj()*F(w*(f+g))).real
        assert sq(diff-alt)<1.e-20
        ratios.append(float(np.sqrt(sq(diff))))
    return dict(counts=counts,distance=float(dist),views=ratios,ratio=float(np.linalg.norm(ratios)))

def refine(f,g,ws,s):
    # One projected step per round, then unconstrained phases on these two supports.
    hist=[]
    best,df,dg=objective(f,g,ws)
    shape=f.shape
    for scale in [.025,.09,.09]:
        inds=[]; angles=[]
        for x,dx in [(f,df),(g,dg)]:
            theta=(np.angle(x)-scale*sq(f-g)*dx).ravel()
            i=np.argpartition(abs(phase(theta)-1),-s)[-s:]
            inds.append(i)
            angles.append(theta[i])
        del theta,x,dx,df,dg
        def field(i,z):
            a=np.ones(shape,complex)
            a.flat[i]=phase(z)
            return a
        def pair(z):
            return field(inds[0],z[:s]),field(inds[1],z[s:])
        def fun(z):
            loss,u,v=objective(*pair(z),ws)
            return loss,np.r_[u.flat[inds[0]],v.flat[inds[1]]]
        res=optimize.minimize(fun,np.concatenate(angles),jac=True,method='L-BFGS-B',
            options=dict(maxiter=35,maxcor=5,ftol=1.e-13,gtol=1.e-10))
        hist.append((int(res.nit),int(res.nfev),int(res.status),float(res.fun)))
        if res.fun<best:
            f,g=pair(res.x)
        best,df,dg=objective(f,g,ws)
        print('round',hist[-1],flush=True)
    return f,g,hist

def test():
    r=np.random.default_rng(87)
    a,b,w,v=[phase(r.normal(size=(8,8))) for _ in range(4)]
    u=r.normal(size=a.shape); h=1.e-6
    _,x,y=objective(a,b,[w,v])
    fn=lambda t: objective(a*phase(t*u),b*phase(-t*u),[w,v])[0]
    d=(fn(h)-fn(-h))/(2*h)
    ref=float(((x-y)*u).sum())
    assert abs(d-ref)<1.e-7 and abs(d+ref)>1.e-3
    f,g=cancel(w,4)
    assert evaluate(f,g,[w],64)['ratio']<1.e-12
    f[1,1]*=-1; g[1,1]*=-1
    assert evaluate(f,g,[w],64)['ratio']>.001

if __name__=='__main__':
    test()
    r=np.random.default_rng(20261228)
    w,v=[phase(r.uniform(0,2*np.pi,(1024,1024))) for _ in range(2)]
    if len(sys.argv)>2 or (len(sys.argv)==2 and sys.argv[1] not in ('13428','19940')):
        raise SystemExit('Use python megapixel.py [13428|19940]')
    s=int(sys.argv[1]) if len(sys.argv)>1 else 13428
    f,g=cancel(w,128)
    for name,b in [('independent',v),('shift',np.roll(w,1,axis=1))]:
        if s==13428: name+='_13428'
        ws=[w,b]
        data={'start':evaluate(f,g,ws,s)}
        assert data['start']['views'][0]<1.e-12
        assert data['start']['counts']==[13428,13428]
        print(name,data,flush=True)
        x,y,data['trace']=refine(f,g,ws,s)
        data['end']=evaluate(x,y,ws,s)
        assert data['end']['counts']==[s,s]
        assert data['end']['ratio']<data['start']['ratio']
        print(name,data['end'],flush=True)
        data['peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1048576 if sys.platform=='darwin' else 1024)
        print('peak MiB',data['peak_rss_mib'],flush=True)
        with open(name+'.json','x') as fp: json.dump(data,fp,indent=2)
        for key,z in [('f',x),('g',y)]:
            i=np.flatnonzero(z!=1)
            np.savez(name+'_'+key+'.npz',index=i,value=z.flat[i])
        del x,y

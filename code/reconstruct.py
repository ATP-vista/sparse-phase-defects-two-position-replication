"""Single-sample implementation of (15). Inputs have shape (K, n1, ..., nd)."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS',
            'MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import numpy as np
from scipy.fft import fftn, ifftn

def phase(x):
    return np.divide(x,abs(x),out=np.ones_like(x),where=(x!=0))

def reconstruct(w,y,s,t,steps=100):
    """Real intensity data, unit complex masks, integer support and trim budgets.
    t is the number removed in EACH pattern. No error array is supplied."""
    w=np.asarray(w,dtype=np.complex128)
    y=np.asarray(y)
    if (w.ndim<2 or w.shape!=y.shape or len(w)<2 or not np.isrealobj(y) or
        not np.all(np.isfinite(y)) or not np.allclose(abs(w),1,rtol=0,atol=1.e-10)):
        raise ValueError('Check masks and real intensity arrays')
    k,n=len(w),w[0].size
    if not (all(isinstance(j,(int,np.integer)) for j in (s,t,steps))
            and 1<=s<=n and 0<=t<=n and steps>=0):
        raise ValueError('Check integer budgets or iteration count')
    axes=tuple(range(1,w.ndim))
    def forward(z): return fftn(z,axes=axes,workers=1,norm='ortho')
    def back(z): return ifftn(z,axes=axes,workers=1,norm='ortho')
    gate=abs(forward(w))>=.025
    b=np.sqrt(np.maximum(y.astype(float),0))
    v=np.ones(w.shape[1:],complex)
    for _ in range(steps):
        z=forward(w*v)
        residual=gate*(b-abs(z))
        if t:
            for row in residual.reshape(k,n):
                row[np.argsort(-abs(row),kind='stable')[:t]]=0.
        x=v+(2.36/k)*(w.conj()*back(phase(z)*residual)).sum(axis=0)
        selected=np.argsort((x.real-abs(x)).ravel(),kind='stable')[:s]
        v.fill(1.)
        v.flat[selected]=phase(x.ravel()[selected])
    return v

if __name__=='__main__':
    from trials import Scene,masks,objects
    rng=np.random.default_rng(2828)
    for shape in [(1024,), (32,32)]:
        for design in ('ind','shift'):
            w=masks(shape,1,rng)[design]
            c=Scene(shape,w)
            f=objects(1024,53,1,rng)
            y=abs(c.fwd(f))**2
            y[:,:,2]=-51
            y[:,:,20]=2.e5
            for it in (1,5,100):
                v=reconstruct(w.reshape((2,)+shape),y.reshape((2,)+shape),53,5,it)
                other=c.run(y,53,'amp',it)[0]
                assert np.max(abs(abs(v)-1))<1.e-12 and np.count_nonzero(v!=1)<=53
                np.testing.assert_allclose(v.ravel(),other,atol=1.e-10,rtol=0)
            try: reconstruct(w,y,53,1025)
            except ValueError: pass
            else: raise AssertionError('out-of-range trim not rejected')
            print(shape,design,'matches batched steps, invalid trim rejected')

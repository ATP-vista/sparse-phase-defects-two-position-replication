"""Check saved pairs with NumPy's FFT on the raw two-dimensional arrays.
Usage: python verify.py [output-directory]. No optimisation required."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS',
            'MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import csv, json, sys
from pathlib import Path
import numpy as np
from megapixel import cancel,test
from trials import summary
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent

def sample(name,s):
    with np.load(root/(name+'.npz'),allow_pickle=False) as d:
        j,z=d['index'],d['value']
        assert j.size==np.unique(j).size==z.size==s
        assert j.min()>=0 and j.max()<1024**2 and np.max(np.abs(np.abs(z)-1))<2.e-12
        a=np.ones((1024,1024),complex)
        a.flat[j]=z/abs(z)
        return a

def verify(f,g,ws,entry,s):
    assert [np.count_nonzero(x!=1) for x in (f,g)]==entry['counts']
    assert entry['counts']==[s,s]
    dist=np.linalg.norm(f-g)
    assert dist>100 and abs(dist-entry['distance'])<1.e-8
    def data(w,x):
        return np.abs(np.fft.fft2(w*x))**2/x.size
    views=[np.linalg.norm(data(w,f)-data(w,g))/dist for w in ws]
    total=float(np.hypot(*views))
    np.testing.assert_allclose(views,entry['views'],rtol=0,atol=1.e-10)
    assert abs(entry['ratio']-total)<1.e-10
    return total

if __name__=='__main__':
    test()
    rng=np.random.default_rng(20261228)
    w,v=[np.exp(1j*rng.uniform(0,2*np.pi,(1024,1024))) for _ in range(2)]
    rows=list(csv.DictReader((Path(__file__).parent/'table1.csv').open()))
    assert len(rows)==6
    for design,mask in [('independent',v),('shift',np.roll(w,1,axis=1))]:
        for s in (13428,19940):
            name=design+('_13428' if s==13428 else '')
            record=json.loads((root/(name+'.json')).read_text())
            ws=(w,mask)
            f,g=cancel(w,128)
            a=verify(f,g,ws,record['start'],13428)
            assert record['start']['views'][0]<1.e-12
            try: verify(f,g,(w,w),record['start'],13428)
            except AssertionError: pass
            else: raise AssertionError('did not detect repeated mask')
            f,g=sample(name+'_f',s),sample(name+'_g',s)
            b=verify(f,g,ws,record['end'],s)
            assert abs(b*b-min(x[3] for x in record['trace']))<1.e-9 and b<a
            assert len(record['trace'])==3 and all(r[0]==35 for r in record['trace'])
            for stage,cap in [('start',13428),('end',s)]:
                point=record[stage]
                row,=[r for r in rows if r['design']==design and r['stage']==stage and int(r['s'])==cap]
                d=point['distance']
                u,v2=point['views']
                if stage=='start': u=0
                for key,t in zip(('sample','first','second'),(d,d*u,d*v2)):
                    assert abs(float(row[key])-t)<.005
                for key,t in zip(('ratio1','ratio2','joint'),(u,v2,point['ratio'])):
                    assert 0<=float(row[key])-t<.0001
            print(name,s,a,b,'repeated mask rejected')
            del f,g
    trials=root/'trials.csv'
    records=list(csv.DictReader(trials.open()))
    keys={(r['set'],r['mode'],r['case'],r['seed'],r['dim'],r['pct'],r['trial'],r['method']) for r in records}
    assert len(keys)==len(records)==8064
    assert all(np.isfinite(float(r['error'])) and float(r['error'])>=0 for r in records)
    print('set group design case count amp amp17 PG DM_PG')
    summary(trials)

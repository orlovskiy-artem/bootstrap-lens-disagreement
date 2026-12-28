"""Independent reproduction from the saved individual-position arrays. No project imports."""
import json, numpy as np
from pathlib import Path
from scipy.linalg import lstsq
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata
from itertools import combinations
r=Path('results/phaseA')
def js(n): return json.loads((r/(n+'.json')).read_text())
def data(n): return dict(np.load(r/(n+'_measures.npz')))
f,n,s=data('a1_fresh'),data('a1_norm'),data('s0')
counts=np.load(r/'token_counts_fit_docs.npy')
lev=np.load(r/'s0_leverage.npz')
assert all(np.array_equal(lev[k],s[k]) for k in ('pos','window'))
s['leverage']=lev['leverage']
a,b,c=js('a1_norm'),js('a1_model_flag'),js('a1_fresh')
out={'synthetic_flag':b['synthetic_case'],'comparisons':{},'max_errors':{},'diagnostics':{}}
def check(which,x,y):
    delta=np.abs(np.asarray(x)-np.asarray(y))
    out['max_errors'][which]=max(out['max_errors'].get(which,0.),float(delta.max()))
    out['comparisons'][which]=out['comparisons'].get(which,0)+int(delta.size)
def weights(groups,B=500,seed=0):
    _,index=np.unique(groups,return_inverse=True)
    k=index.max()+1
    return index,np.random.default_rng(seed).multinomial(k,np.full(k,1/k),size=B).astype(float)
def setup(z,name):
    d,w=z['doc'],z['window']
    i,wts=weights(d)
    order=np.random.default_rng(0).permutation(wts.shape[1])
    fold=np.argsort(order)[i]%5
    z['_splits']=[]
    for purge in (False,True):
        pairs=[]
        for k in range(5):
            test=fold==k
            train=~test
            if purge: train &= ~np.isin(w,w[test])
            pairs.append((train,test))
        z['_splits'].append(pairs)
    z['_boot']=(i,wts)
    out['diagnostics'][name]={'test_positions_sharing_train_window':sum(int(np.isin(w[te],w[tr]).sum()) for tr,te in z['_splits'][0]),'n':len(i)}
    z['_cnt']=np.log1p(counts[z['token']].astype(float))
for z,name in [(s,'s0'),(f,'fresh'),(n,'new')]: setup(z,name)
# Components of the sampled positions sharing document or window. Sensitivity only.
i=n['_boot'][0]
w=np.unique(n['window'],return_inverse=True)[1]+i.max()+1
graph=coo_matrix((np.ones(len(w)),(i,w)),shape=(w.max()+1,)*2)
nc,cl=connected_components(graph,directed=False)
groups=cl[i]
out['components']={'n':int(nc),'largest_positions':int(np.bincount(groups).max()),'effective_by_size':float(len(i)**2/(np.bincount(groups)**2).sum())}
block=weights(groups,2000,47)
def rows(z,l,kind):
    pre='main_' if z is s else 'kl_' if kind=='KL' else ''
    j=list(z['kl_layers' if kind=='KL' else 'layers']).index(l)
    get=lambda key:z[pre+key][j]
    early=kind=='early'
    base=[get('ale'),get('pmax')] if early else [get(x) for x in ['s_ent','s_pmax','s_margin']]
    base += [z['leverage'][list(z['layers']).index(l)],z['_cnt']]
    norm=[] if early else [get('s_est_norm')]
    if kind in ('ridge','KL'): norm+=[get('s_cnorm')]
    dis=[get('epi'),get('epi')/get('tot'),get('d_h'),get('d_z')]
    y=get('lens_kl' if early else 's_kl')
    return [base,base+norm,base+norm+dis,base+dis],np.stack([y,1.-z['model_ok']],axis=1)
def matrix(v):
    return np.column_stack([np.ones(len(v[0])),*v,*[t*t for t in v],*[t**3 for t in v],*[x*y for x,y in combinations(v,2)]])
def score(xs,xt,ys):
    train=[rankdata(x,method='max')/len(x)-.5 for x in xs]
    test=[np.searchsorted(np.sort(x),t,'right')/len(x)-.5 for x,t in zip(xs,xt)]
    return matrix(test)@lstsq(matrix(train),ys,lapack_driver='gelsy')[0]
def cross(z,x,y,purge):
    pred=np.empty(len(y))
    for tr,te in z['_splits'][purge]:
        pred[te]=score([v[tr] for v in x],[v[te] for v in x],y[tr])
    return pred
def risk(y,score,boot,q=.2):
    idx,ws=boot
    keep=np.ones(len(y),bool)
    if score is not None: keep[np.argsort(score,kind='stable')[-round(len(y)*q):]]=False
    sums=np.bincount(idx[keep],y[keep],minlength=ws.shape[1])
    num=np.bincount(idx[keep],minlength=ws.shape[1])
    return np.r_[np.mean(y[keep]),(ws@sums)/(ws@num)]
def ci(v): return [float(v[0]),*np.quantile(v[1:],[.025,.975]).tolist()]
def gain(new,base): return ci(1-new/base)
# Additional sensitivity: contiguous, circular moving blocks of complete windows.
# Fixed fits and fixed acceptances as in paper. No tuning by outcome.
series=[]
orders=[]
for l in range(8,21):
    x,y=rows(f,l,'single');u,v=rows(n,l,'single')
    for j in [0,1,2]:
        pred=score(x[j],u[j],y[:,0])
        ii=np.argsort(pred,kind='stable')
        orders.append((n['window'][ii],v[ii,0]))
        accept=np.argsort(pred,kind='stable')[:-round(len(pred)*.2)]
        w=n['window'][accept]
        series.extend([np.bincount(w,v[accept,0],minlength=884),np.bincount(w,minlength=884)])
a=np.stack(series,axis=1)
def gains(s):
    r=s.reshape(-1,13,3,2)
    risks=r[:,:,:,0]/r[:,:,:,1]
    return 1-risks[:,:,1:]/risks[:,:,:2]
orig=gains(a.sum(0))[0]
out={'point':orig.tolist()}
for length in [16,32,64]:
    rng=np.random.default_rng(965+length)
    wts=[]
    for _ in range(4000):
        starts=rng.integers(884,size=(884+length-1)//length)
        windows=(starts[:,None]+np.arange(length)).ravel()[:884]%884
        wts.append(np.bincount(windows,minlength=884))
    sims=gains(np.array(wts,float)@a)
    ci=np.quantile(sims,[.025,.975],axis=0)
    maxdev=np.quantile(np.abs(sims-orig).max(axis=1),.95,axis=0)
    out[length]={'n':4000,'pointwise':ci.tolist(),'positive_layers':(ci[0]>0).sum(0).tolist(),'upper_below_5pct':(ci[1]<.05).sum(0).tolist(),'max_upper':ci[1].max(0).tolist(),'simultaneous_abs_radius':maxdev.tolist(),'ensemble_simultaneous_max_upper':float(orig[:,1].max()+maxdev[1])}
    if length==32:
        # In each resample, keep the lowest-risk 80% anew, with fractional ties by multiplicity.
        kept=21216-round(.2*21216)
        results=[]
        for win,loss in orders:
            parts=[]
            for start in range(0,1000,25):
                m=np.array(wts[start:start+25],np.int32)[:,win]
                m=np.clip(kept-np.cumsum(m,axis=1,dtype=np.int32)+m,0,m)
                parts.extend((m@loss)/kept)
            results.append(parts)
        risks=np.array(results).T.reshape(-1,13,3)
        g=1-risks[:,:,1:]/risks[:,:,:2]
        ci=np.quantile(g,[.025,.975],axis=0)
        out['reselect_32']={'n':len(g),'pointwise':ci.tolist(),'positive_layers':(ci[0]>0).sum(0).tolist(),'upper_below_5pct':(ci[1]<.05).sum(0).tolist(),'max_upper':ci[1].max(0).tolist()}
print(json.dumps(out,indent=2,allow_nan=False))

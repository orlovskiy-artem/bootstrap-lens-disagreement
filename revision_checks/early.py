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
out['rows']={}
for l in range(8,21):
    X,Y=rows(s,l,'early')
    T,U=rows(f,l,'early')
    V,W=rows(f,l,'single')
    scores=[risk(U[:,0],score(X[j],T[j],Y[:,0]),f['_boot']) for j in [0,3]]
    res={'2':gain(scores[1],scores[0])}
    check('row2',res['2'],c['part_a'][str(l)]['T1']['G_FULL']['0.2'])
    for purge,suffix in [(0,''),(1,'_purged')]:
        rr=[risk(Y[:,0],cross(s,X[j],Y[:,0],purge),s['_boot']) for j in [0,3]]
        rf=[risk(W[:,0],cross(f,v,W[:,0],purge),f['_boot']) for v in V]
        for name,base,new in [('1',rr[0],rr[1]),('3',rf[0],rf[3]),('4a',rf[0],rf[1]),('4b',rf[1],rf[2])]:
            res[name+suffix]=gain(new,base)
            res[name+suffix+'_ratio']=ci(new/risk(Y[:,0],None,s['_boot']) if name=='1' else new/risk(W[:,0],None,f['_boot']))
    check('row3',res['3'],c['part_b'][str(l)]['S1']['G_FULL1']['0.2'])
    out['rows'][l]=res
print(json.dumps(out,indent=2,allow_nan=False))

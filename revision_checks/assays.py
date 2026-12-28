"""Independent S0, S1, S5a, S5b checks. No project imports."""
import json,re
import numpy as np
from pathlib import Path
from scipy.stats import rankdata
r=Path('results/phaseA')
def data(name):return dict(np.load(r/(name+'_measures.npz')))
def js(name):return json.loads((r/(name+'.json')).read_text())
o={}
z=data('s0')
q=js('s0_summary')
def bins(x,k):return (rankdata(x,method='ordinal').astype(int)-1)*k//len(x)
def ctrl(x,b):
    v=rankdata(x)
    return v-(np.bincount(b,v)/np.bincount(b))[b]
def measures(z,i,p=''):
    epi=z[p+'epi'][i]
    return dict(zip(['U_epi','U_epi/U_tot','D_h','D_z'],[epi,epi/z[p+'tot'][i],z[p+'d_h'][i],z[p+'d_z'][i]]))
out={}
for l in range(8,21):
    ale=z['main_ale'][l]
    g=bins(ale,q['bins'])
    g2=bins(ale,10)*10
    for j in range(10):
        m=g2==j*10
        g2[m]+=bins(z['model_ent'][m],10)
    for name,x in measures(z,l,'main_').items():
        for t,b,y in [('t1',g,z['model_nll']),('t2',g,z['main_lens_kl'][l]),('t1_also_model_entropy',g2,z['model_nll'])]:
            a=np.corrcoef(ctrl(x,b),ctrl(y,b))[0,1]
            out.setdefault(t,[]).append((a,abs(a-q['results'][t][name][str(l)][0])))
o['s0']={k:{'n':len(v),'min':float(min(a for a,b in v)),'max':float(max(a for a,b in v)),'max_error':float(max(b for a,b in v))} for k,v in out.items()}
f={int(row['id']):row for row in js('s1_facts')['facts']}
def score(z,gens,c):
    original=[]; strict=[]; examples=[]
    for i,text in zip(z['ids'],gens):
        row=f[int(i)]
        matches=[a for a in row['answers'] if len(a)>1 and a.lower() in text.lower()]
        good=any(re.search(r'(?<!\w)'+re.escape(a)+r'(?!\w)',text,re.I) for a in matches)
        original.append(bool(matches));strict.append(good)
        if matches and not good:examples.append([int(i),matches,str(text)])
    return {'n':len(gens),'substring':sum(original),'strict':sum(strict),'original_errors':int((c!=original).sum()),'dropped':examples}
z=data('s1')
o['s1']=score(z,z['generations'],z['correct'])
rel=np.array([f[i]['prop'] for i in z['ids']])
def rank(v):
    p=np.zeros(len(v))
    for name in set(rel):
        m=rel==name; t=rankdata(v[m]); p[m]=(t-t.mean())/len(t)
    return p
y=rank(np.array([f[i]['count_s'] for i in z['ids']]))
a=[rank(z[k]) for k in ['n_subj_tok','subj_logfreq_mean','subj_logfreq_min']]
d=js('s1_summary')['results']['final']['F1']
idx=list(z['positions']).index('final')
o['table1']={}
errors=[]
for l in range(8,21):
    ale=rank(z['ale'][idx,l])
    ms={k:rank(v) for k,v in measures(z,(idx,l)).items()}
    ms['U_ale']=ale
    for control,cov in [('K0',[]),('K1',a),('K2',a+[ale])]:
        X=np.column_stack([np.ones(len(y)),*cov])
        for k,x in ms.items():
            if k=='U_ale' and control=='K2': continue
            Z=np.column_stack([x,y])
            res=Z-X@np.linalg.lstsq(X,Z,rcond=None)[0]
            rho=float(np.corrcoef(res.T)[0,1])
            errors.append(abs(rho-d[control][k][str(l)][0]))
            o['table1'].setdefault(control+' '+k,[]).append(rho)
o['table1']={k:float(np.median(v)) for k,v in o['table1'].items()}
o['s1_point_check']=[len(errors),max(errors)]
z=data('s5a')
for i,k in enumerate(z['conds']):o['s5a_'+k]=score(z,z['generations'][i],z['correct'][i])
z=data('s5b')
o['table2']={}
for i,j in [(0,2),(1,2),(4,2),(3,2),(0,1)]:
    row=[]
    for pos,l in [(1,10),(1,17),(0,17)]:
        x,y=z['d_h'][[i,j],pos,l]
        delta=x-y
        w=rankdata(abs(delta))
        row.append([float(np.average(np.sign(delta),weights=w)),float(np.median(x/y))])
    o['table2'][z['conds'][i]+'-'+z['conds'][j]]=row
o['s5b_top1']={k:z[k].mean(1).tolist() for k in ['top_is_fo','top_is_go']}
o['s5b_unequal_prompt_lengths']=int(np.any(z['n_prompt_tok']!=z['n_prompt_tok'][0],axis=0).sum())
o['identities']={}
for name in ['s0','s1','s5a','s5b','a1_fresh','a1_norm','a4f']:
    z=data(name)
    for p in (['main_','alt_'] if name=='s0' else ['','kl_'] if name=='a1_norm' else ['']):
        e=z[p+'epi']
        o['identities'][name+p]=[int(e.size),float(e.min()),float(e.max()),float(np.max(np.abs(z[p+'tot']-z[p+'ale']-e)))]
print(json.dumps(o,indent=2,allow_nan=False))

"""Cached-only scoring revision. Never alters results/phaseA or loads a model.

Policies reproduce lexical matcher repair and the two strict whole-response
checks in outputs/integrity/{facts.py,provenance.py}. New sensitivity analyses
are not historical preregistrations. Intervals condition on within-relation ranks.
"""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from bayeslens.scoring import POLICIES, score, matched_answers, legacy_substring, legacy_whole_words


def rank(x, rel):
    out = np.zeros(len(x), float)
    for r in np.unique(rel):
        m = rel == r
        values = rankdata(np.asarray(x)[m])
        out[m] = (values-values.mean())/m.sum()
    return out


def boot_weights(rel, repetitions, seed):
    rng=np.random.default_rng(seed)
    weights=np.zeros((repetitions,len(rel)))
    for r in np.unique(rel):
        j=np.flatnonzero(rel==r)
        weights[:,j]=rng.multinomial(len(j),np.full(len(j),1/len(j)),size=repetitions)
    return weights


def interval(a,b,X,weights):
    """Partial rank correlation, refitting nuisance coefficients in every resample.

    Direct Gram solves follow the archived statistic; singular resamples are counted
    and use an explicit pseudoinverse fallback.
    Both ranks and the informative-relation selection remain conditional/fixed.
    """
    Z=np.column_stack([X,a,b]);q=Z.shape[1];p=q-2
    outer=(Z[:,:,None]*Z[:,None,:]).reshape(len(Z),q*q)
    grams=(weights@outer).reshape(-1,q,q)
    def correlations(G):
        cross=G[:,:p,p:]
        try:
            solved=np.linalg.solve(G[:,:p,:p],cross)
        except np.linalg.LinAlgError:
            solved=np.empty_like(cross)
            for i in range(len(G)):
                try: solved[i]=np.linalg.solve(G[i,:p,:p],cross[i])
                except np.linalg.LinAlgError:
                    singular[0]+=1
                    solved[i]=np.linalg.pinv(G[i,:p,:p],rcond=1e-14)@cross[i]
        residual=G[:,p:,p:]-cross.swapaxes(1,2)@solved
        variance=residual[:,0,0]*residual[:,1,1]
        ans=np.full(len(G),np.nan)
        valid=variance>1e-20
        ans[valid]=residual[valid,0,1]/np.sqrt(variance[valid])
        return ans
    singular=[0]
    values=correlations(grams);finite=values[np.isfinite(values)]
    residual=lambda v:v-X@np.linalg.lstsq(X,v,rcond=None)[0]
    ra,rb=residual(a),residual(b);den=np.linalg.norm(ra)*np.linalg.norm(rb)
    point=float(ra@rb/den) if den>1e-12 else None
    bounds=[float(v) for v in np.percentile(finite,[2.5,97.5])] if len(finite) else [None,None]
    return {'rho':point,'ci95':bounds,'valid_bootstraps':len(finite),'n_bootstraps':len(weights),'control_rank':int(np.linalg.matrix_rank(X)),'control_columns':p,'singular_bootstrap_fallbacks':singular[0]}


def informative(labels,rel,names):
    return [k for k in range(len(names)) if labels[rel==k].sum()>=10 and (rel==k).sum()-labels[rel==k].sum()>=10]


def gate(labels,fm,facts,names,boots,seed):
    rel=fm['rel'].astype(int);inf=informative(labels,rel,names)
    mask=fm['source']=='s1'; rr=rel[mask]
    counts=np.array([facts[(str(s),int(i))].get('count_so') or 0 for s,i in zip(fm['source'],fm['ids'])])
    corr=interval(rank(labels[mask],rr),rank(np.log10(1+counts[mask]),rr),np.ones((mask.sum(),1)),boot_weights(rr,boots,seed))
    upper=corr['ci95'][0];count=int(labels[np.isin(rel,inf)].sum())
    conditions=[bool(labels.mean()>=.15),bool(len(inf)>=5 and count>=150),bool(corr['rho'] is not None and corr['rho']>0 and upper is not None and upper>0)]
    return {'verdict':'PASS' if all(conditions) else 'FAIL','conditions':conditions,'n':len(labels),'correct':int(labels.sum()),'share':float(labels.mean()),'informative_relations':[names[k] for k in inf],'correct_in_informative':count,'count_so_correct':corr}


def partials(labels,fm,z,names,boots,seed):
    rel=fm['rel'].astype(int);inf=informative(labels,rel,names);mask=np.isin(rel,inf)
    if mask.sum()<40:return {'status':'insufficient informative facts','n':int(mask.sum())}
    rr=rel[mask]; y=rank(labels[mask],rr);w=boot_weights(rr,boots,seed);out={}
    for li,layer in enumerate(z['layers']):
        controls=[z['n_subj_tok'][0],z['subj_logfreq_mean'][0],z['subj_logfreq_min'][0],fm['model_ent'],fm['model_pmax'],z['ale'][0,li],z['leverage'][0,li],z['s_est_norm'][0,li]]
        cols=[np.ones(mask.sum())]
        for c in controls:
            v=rank(c[mask],rr)
            if np.any(v):cols.extend([v,v*v,v*v*v])
        X=np.column_stack(cols)
        measures={'U_epi':z['epi'][0,li],'U_epi/U_tot':z['epi'][0,li]/z['tot'][0,li],'D_h':z['d_h'][0,li],'D_z':z['d_z'][0,li],'raw_spread':z['raw_spread'][0,li]}
        out[str(int(layer))]={name:interval(rank(v[mask],rr),y,X,w) for name,v in measures.items()}
    return {'status':'descriptive rescoring sensitivity; not a new confirmatory test','n':int(mask.sum()),'correct':int(labels[mask].sum()),'informative_relations':[names[k] for k in inf],'per_layer':out}


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',default='revision_results/scoring/cached-v1');ap.add_argument('--bootstraps',type=int,default=1000);ap.add_argument('--seed',type=int,default=0);args=ap.parse_args()
    out=Path(args.out)
    if out.exists():raise SystemExit('Output already exists; choose a fresh --out (archived results are never overwritten).')
    root=Path('results/phaseA'); inputs=[]
    def js(name):
        p=root/(name+'.json');inputs.append(p);return json.loads(p.read_text())
    def npz(name):
        p=root/(name+'.npz');inputs.append(p)
        with np.load(p,allow_pickle=False) as data:return {k:data[k] for k in data.files}
    specs={'s1':js('s1_facts'),'s5b':js('s5b_facts')}
    facts={(s,int(f['id'])):f for s,spec in specs.items() for f in spec['facts']}
    a4=js('a4f_gate');bare=npz('a4_facts_model');few=npz('a4f_facts_model');z=npz('a4f_measures')
    if not np.array_equal(few['ids'],z['ids']):raise ValueError('Fact/measure ID mismatch')
    if list(z['positions'].astype(str))!=['final','subject']:raise ValueError('Unexpected read positions')
    report={'policy_definitions':{'lexical':'case-insensitive alias mention bounded by non-word lookarounds; not semantic correctness','strict':'entire response equals an alias after strip/lower/rstrip periods','strict_article':'strict plus removal of one initial a/an/the'},'bootstraps':args.bootstraps,'seed':args.seed,'inputs':{},'gate':{},'primary_14b':{},'summary_410m':{}}
    review=[];key=[];review_index=0
    def labels_and_review(name,data,keys,texts,legacy):
        nonlocal review_index
        labels={p:np.array([score(facts[k]['answers'],t,p) for k,t in zip(keys,texts)],float) for p in POLICIES}
        for i,(factkey,text) in enumerate(zip(keys,texts)):
            flags=[labels[p][i] for p in POLICIES]
            f=facts[factkey]; hits=matched_answers(f['answers'],text)
            short_alias_hit=any(isinstance(a,str) and len(a)==1 and re.search(r'(?<!\w)'+re.escape(a)+r'(?!\w)',text,re.I) for a in f['answers'])
            ambiguous=(len(set(flags+[float(legacy[i])]))>1 or short_alias_hit or bool(hits) and bool(re.search(r'\b(not|never|no|or|but)\b',text,re.I)))
            if not ambiguous:continue
            review_index+=1;rid=f'R{review_index:05d}'
            # No automated labels, source model, or numeric fact ID in the reviewer sheet.
            review.append({'review_id':rid,'question':f['prompt'],'accepted_answers':json.dumps(f['answers'],ensure_ascii=False),'response':text,'human_correct':'','human_reason':''})
            key.append({'review_id':rid,'dataset':name,'source':factkey[0],'fact_id':factkey[1],'row':i,'legacy':bool(legacy[i]),**{p:bool(labels[p][i]) for p in POLICIES}})
        return labels
    for name,data in [('bare_14b',bare),('fewshot_14b',few)]:
        keys=[(str(s),int(i)) for s,i in zip(data['source'],data['ids'])];texts=[str(t) for t in data['generations']]
        labels=labels_and_review(name,data,keys,texts,data['correct'])
        report['gate'][name]={p:gate(v,data,facts,list(data['relations'].astype(str)),args.bootstraps,args.seed) for p,v in labels.items()}
        report['gate'][name]['legacy_saved']={'correct':int(data['correct'].sum()),'share':float(data['correct'].mean())}
        if name=='fewshot_14b':
            report['primary_14b']={p:partials(v,data,z,list(data['relations'].astype(str)),args.bootstraps,args.seed) for p,v in labels.items()}
            for p in POLICIES:report['primary_14b'][p]['gate_passed']=report['gate'][name][p]['verdict']=='PASS'
    for name in ['s1_measures','s5a_measures']:
        data=npz(name);keys=[('s1',int(i)) for i in data['ids']];gens=data['generations']
        if gens.ndim==1:gens=gens[None,:];legacy=data['correct'][None,:]
        else:legacy=data['correct']
        result={}
        for c,row in enumerate(gens):
            labels=labels_and_review(name+f'/condition-{c}',data,keys,list(row.astype(str)),legacy[c])
            result[str(c)]={p:{'n':len(v),'correct':int(v.sum()),'share':float(v.mean()),'changed_from_legacy':int(np.count_nonzero(v!=legacy[c]))} for p,v in labels.items()}
            result[str(c)]['legacy_saved']={'correct':int(legacy[c].sum()),'share':float(legacy[c].mean())}
        report['summary_410m'][name]=result
    report['inputs']={str(p):sha(p) for p in dict.fromkeys(inputs)}
    report['script_sha256']=sha(Path(__file__));report['matcher_sha256']=sha(Path('src/bayeslens/scoring.py'))
    report['review']={'rows':len(review),'blinding':'sheet omits model/source IDs and automated labels; accepted answers and question remain visible; key is separate','not_adjudicated':True}
    random_ids=np.random.default_rng(811).permutation(len(review))
    for j,k in enumerate(random_ids):
        review[j]['review_id']=key[j]['review_id']=f'R{k+1:05d}'
    out.mkdir(parents=True)
    (out/'rescore.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    rng=np.random.default_rng(args.seed); order=rng.permutation(len(review))
    for filename,rows in [('blinded-review.csv',[review[i] for i in order]),('review-id-key.csv',key)]:
        fields=list(rows[0]) if rows else ['review_id']
        with (out/filename).open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    priority=[review[i] for i in order if (key[i]['dataset']=='fewshot_14b' or key[i]['legacy']!=key[i]['lexical'])]
    with (out/'priority-review.csv').open('w',newline='',encoding='utf-8') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(review[0]) if review else ['review_id'])
        writer.writeheader()
        writer.writerows(priority)
    print(json.dumps({'out':str(out),'review_rows':len(review),'gate':{k:{p:v['verdict'] for p,v in vv.items() if p!='legacy_saved'} for k,vv in report['gate'].items()}}))

if __name__=='__main__':main()

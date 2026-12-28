"""Independent read-only factual-assay audit; execute from Bayesian Lens project root.
No project imports, model loads, pickle/object arrays, network, or writes.
"""
import csv
import json
import re
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

ROOT = Path.cwd()
R = ROOT / 'results/phaseA'
report = {'audit': 'independent factual labels, matching, gates, and partial-rank points', 'issues': []}

def read_json(name):
    return json.loads((R / (name + '.json')).read_text())

def load_npz(name):
    with np.load(R / (name + '.npz'), allow_pickle=False) as f:
        out = {}
        for key in f.files:
            try:
                a = f[key]
                if a.dtype.hasobject:
                    raise ValueError('Object array prohibited')
                out[key] = a
            except ValueError as exc:
                report['issues'].append({'file': name, 'key': key, 'error': str(exc)})
        return out

def whole(answer, text):
    return bool(re.search(r'\b' + re.escape(answer) + r'\b', text, flags=re.I))

def lexical(answer, text):
    return bool(re.search(r'(?<!\w)' + re.escape(answer) + r'(?!\w)', text, flags=re.I))

def ranks(x, rel):
    out = np.zeros(len(x), float)
    for r in np.unique(rel):
        m = rel == r
        v = rankdata(np.asarray(x)[m], method='average')
        out[m] = (v - v.mean()) / m.sum()
    return out

def point_partial(a, b, controls):
    columns = [np.ones(len(a))] + [x for x in controls if np.any(x)]
    X = np.column_stack(columns)
    ra = a - X @ np.linalg.lstsq(X, a, rcond=None)[0]
    rb = b - X @ np.linalg.lstsq(X, b, rcond=None)[0]
    den = np.linalg.norm(ra) * np.linalg.norm(rb)
    return float(ra @ rb / den) if den > 1e-15 else None

def gate_corr(x, y, rel):
    x, y = ranks(x, rel), ranks(y, rel)
    rng = np.random.default_rng(0)
    w = np.zeros((1000, len(x)))
    for relation in np.unique(rel):
        j = np.flatnonzero(rel == relation)
        w[:, j] = rng.multinomial(len(j), np.full(len(j), 1 / len(j)), size=1000)
    def weighted_corr(weights):
        n = weights.sum(axis=-1)
        sx, sy = weights @ x, weights @ y
        vx = weights @ (x*x) - sx*sx/n
        vy = weights @ (y*y) - sy*sy/n
        return (weights @ (x*y) - sx*sy/n) / np.sqrt(vx*vy)
    values = weighted_corr(w)
    return [float(weighted_corr(np.ones(len(x)))), *[float(v) for v in np.percentile(values, [2.5,97.5])]]

specs = {'s1': read_json('s1_facts'), 's5b': read_json('s5b_facts')}
facts = {(source, int(f['id'])): f for source, s in specs.items() for f in s['facts']}
all_ids = [int(f['id']) for s in specs.values() for f in s['facts']]
report['facts'] = {'n': len(facts), 'unique_ids': len(set(all_ids)), 'source_counts': {k:len(s['facts']) for k,s in specs.items()}}
# Verify source facts and aliases against the local PopQA TSV without executing dataset strings.
tsv = ROOT / 'data/popqa/test.tsv'
raw = {}
if tsv.exists():
    with tsv.open(newline='', encoding='utf-8') as f:
        raw = {int(row['id']): row for row in csv.DictReader(f, delimiter='\t')}
    mismatch = []
    for (source, fid), f in facts.items():
        row = raw.get(fid)
        fields = ['missing'] if row is None else [k for k in ('subj','prop','obj') if row[k] != f[k]]
        if row is not None and json.loads(row['possible_answers']) != f['answers']:
            fields.append('possible_answers')
        if fields: mismatch.append({'source': source, 'id': fid, 'fields': fields})
    report['popqa_source'] = {'rows': len(raw), 'mismatch_count': len(mismatch), 'examples': mismatch[:20]}
else:
    report['popqa_source'] = {'missing': True}

few_gate = read_json('a4f_gate')
examples = few_gate['examples']
# Reconstruct the deterministic few-shot example selection independently.
ex_mismatch = []
if raw:
    exclude_ids = set(all_ids)
    exclude_subjects = {f['subj'].strip().lower() for f in facts.values()}
    for relation, saved in examples.items():
        eligible = [r for fid,r in raw.items() if r['prop']==relation and fid not in exclude_ids and r['subj'].strip().lower() not in exclude_subjects]
        eligible.sort(key=lambda r: (-int(r['s_pop']),int(r['id'])))
        kept=[];subjects=set();objects=set()
        for row in eligible:
            subj,obj=row['subj'].strip().lower(),row['obj'].strip().lower()
            if subj in subjects or obj in objects: continue
            kept.append(int(row['id']));subjects.add(subj);objects.add(obj)
            if len(kept)==4: break
        if kept != [int(r['id']) for r in saved]: ex_mismatch.append({'relation':relation,'computed':kept,'saved':[int(r['id']) for r in saved]})
report['fewshot_selection'] = {'mismatches': ex_mismatch, 'test_subject_overlap': sorted({e['subj'].strip().lower() for rows in examples.values() for e in rows} & {f['subj'].strip().lower() for f in facts.values()})}

models={}
for name, gate_name, few in [('a4_facts_model','a4_gate',False),('a4f_facts_model','a4f_gate',True),('s1_measures',None,False)]:
    z=load_npz(name); models[name]=z
    source_ids=[('s1',int(i)) for i in z['ids']] if name=='s1_measures' else [(str(s),int(i)) for s,i in zip(z['source'],z['ids'])]
    mismatches=[];alt=[];prompt_bad=[];copy_bad=[];hits_by_fact=[]
    corrected=[];subs=[];copies=[];alternative_correct=[]
    for i,key in enumerate(source_ids):
        f=facts[key]; text=str(z['generations'][i]); answers=[a for a in f['answers'] if len(a)>1]
        hits=[a for a in answers if whole(a,text)]
        alternative_correct.append(any(lexical(a,text) for a in answers))
        c=bool(hits) if name!='s1_measures' else any(a.lower() in text.lower() for a in answers)
        sub=any(a.lower() in text.lower() for a in answers)
        corrected.append(c);subs.append(sub);hits_by_fact.append(hits)
        if c!=bool(z['correct'][i]):mismatches.append({'id':key[1],'saved':bool(z['correct'][i]),'computed':c,'generation':text})
        if any(lexical(a,text) for a in answers)!=bool(hits): alt.append({'id':key[1],'generation':text,'answers':answers})
        if few:
            prefix=''
            for e in examples[f['prop']]:
                prefix+=specs['s1']['templates'][f['prop']].format(s=e['subj'])+' '+e['obj']+('' if e['obj'].endswith('.') else '.')+'\n'
            if str(z['prompt'][i])!=prefix+f['prompt']: prompt_bad.append(key[1])
            ex_objects={e['obj'].lower() for e in examples[f['prop']]}
            cp=any(a.strip().lower() in ex_objects for a in hits);copies.append(cp)
            if cp!=bool(z['copy'][i]):copy_bad.append(key[1])
            if 'generations_raw' in z and text!=str(z['generations_raw'][i]).split('\n',1)[0]:prompt_bad.append(key[1])
        elif 'prompt' in z and str(z['prompt'][i])!=f['prompt']:prompt_bad.append(key[1])
    corrected=np.array(corrected,float)
    item={'n':len(corrected),'saved_correct':int(z['correct'].sum()),'recomputed_correct':int(corrected.sum()),'label_mismatches':mismatches[:30],'label_mismatch_count':len(mismatches),'prompt_mismatches':prompt_bad[:30],'alternative_correct_count':int(sum(alternative_correct)),'alternative_changed_saved_labels':int(np.count_nonzero(np.asarray(alternative_correct)!=z['correct'])),'alternative_word_boundary_disagreements':len(alt),'alternative_boundary_examples':alt[:8]}
    if 'correct_sub' in z:item['substring_label_mismatches']=int(np.count_nonzero(np.array(subs)!=z['correct_sub']))
    if few:item.update(copy_mismatches=copy_bad,recomputed_copies=int(sum(copies)))
    if gate_name:
        rel=z['rel'].astype(int);relations=[str(x) for x in z['relations']]
        informative=[name for k,name in enumerate(relations) if corrected[rel==k].sum()>=10 and (rel==k).sum()-corrected[rel==k].sum()>=10]
        inf_mask=np.isin(rel,[relations.index(r) for r in informative])
        s1=np.array([k[0]=='s1' for k in source_ids])
        counts=np.array([facts[k].get('count_so',0) or 0 for k in source_ids],float)
        corr=gate_corr(corrected[s1],np.log10(1+counts[s1]),rel[s1])
        passed=[corrected.mean()>=.15,len(informative)>=5 and corrected[inf_mask].sum()>=150,corr[0]>0 and corr[1]>0]
        saved=read_json(gate_name)
        alt_correct=np.asarray(alternative_correct,float)
        alt_inf=[name for k,name in enumerate(relations) if alt_correct[rel==k].sum()>=10 and (rel==k).sum()-alt_correct[rel==k].sum()>=10]
        alt_mask=np.isin(rel,[relations.index(r) for r in alt_inf])
        alt_corr=gate_corr(alt_correct[s1],np.log10(1+counts[s1]),rel[s1])
        alt_pass=[alt_correct.mean()>=.15,len(alt_inf)>=5 and alt_correct[alt_mask].sum()>=150,alt_corr[0]>0 and alt_corr[1]>0]
        item['alternative_gate']={'computed':'PASS' if all(alt_pass) else 'FAIL','correct':int(alt_correct.sum()),'conditions':[bool(v) for v in alt_pass],'informative':alt_inf,'count_correlation':alt_corr}
        item['gate']={'computed':'PASS' if all(passed) else 'FAIL','saved':saved['gate'],'conditions':[bool(x) for x in passed],'informative':informative,'informative_correct':int(corrected[inf_mask].sum()),'count_correlation':corr,'saved_count_correlation':saved['conditions']['c']['spearman_f2_correct'],'correlation_max_abs_difference':float(np.max(np.abs(np.array(corr)-saved['conditions']['c']['spearman_f2_correct'])))}
    report[name]=item

# Independently reproduce primary partial-rank point estimates and exclusion masks.
z=load_npz('a4f_measures'); fm=models['a4f_facts_model']; rel=fm['rel'].astype(int)
report['measurement_alignment']={'ids_match':bool(np.array_equal(z['ids'],fm['ids'])),'positions':[str(v) for v in z['positions']],'layers':[int(v) for v in z['layers']]}
relations=[str(v) for v in fm['relations']]
correct=fm['correct'].astype(float)
answers=[facts[(str(s),int(i))]['answers'] for s,i in zip(fm['source'],fm['ids'])]
flags=np.array([any(whole(a,e['obj']) or whole(e['obj'],a) for a in aa if len(a)>1 for e in examples[str(p)]) for aa,p in zip(answers,fm['prop'])])
s8=read_json('a4f_s8_robust');s7=read_json('a4f_s7_copy');primary=read_json('a4f')['results']['primary']
report['answer_overlap_screen']={'flagged':int(flags.sum()),'saved_flagged':s8['s8']['n_flagged'],'flagged_ids_match':sorted(int(i) for i in fm['ids'][flags])==sorted(s8['s8']['flagged_ids'])}
report['primary_partial_points']={}
checks=[('primary',np.ones(len(correct),bool),primary),('s7',~fm['copy'].astype(bool),s7['s7']),('s8',~flags,s8['s8']['result'])]
checks += [('s9_without_'+k,fm['prop']!=k,v) for k,v in s8['s9'].items()]
for tag,keep,saved in checks:
    informative=[k for k in range(len(relations)) if correct[keep & (rel==k)].sum()>=10 and np.sum(keep & (rel==k))-correct[keep & (rel==k)].sum()>=10]
    mask=keep & np.isin(rel,informative); rr=rel[mask]; y=ranks(correct[mask],rr)
    result={'n':int(mask.sum()),'correct':int(correct[mask].sum()),'informative':[relations[k] for k in informative],'points':{},'max_abs_difference':0.0}
    rng=np.random.default_rng(0)
    weights=np.zeros((1000,len(rr)))
    for rrid in np.unique(rr):
        ind=np.where(rr==rrid)[0]
        weights[:,ind]=rng.multinomial(len(ind),np.full(len(ind),1/len(ind)),size=1000)
    result['max_endpoint_error']=0.
    result['signed_counts']={}
    for li,layer in enumerate(z['layers']):
        raw_controls=[z['n_subj_tok'][0],z['subj_logfreq_mean'][0],z['subj_logfreq_min'][0],fm['model_ent'],fm['model_pmax'],z['ale'][0,li],z['leverage'][0,li],z['s_est_norm'][0,li]]
        controls=[]
        for c in raw_controls:
            rank=ranks(c[mask],rr);controls.extend([rank,rank**2,rank**3])
        ms={'U_epi':z['epi'][0,li],'U_epi/U_tot':z['epi'][0,li]/z['tot'][0,li],'D_h':z['d_h'][0,li],'D_z':z['d_z'][0,li],'raw_spread':z['raw_spread'][0,li]}
        design=np.column_stack([np.ones(len(y)),*controls])
        responses=np.column_stack([y,*[ranks(x[mask],rr) for x in ms.values()]])
        # Refit all six regressions jointly using weighted cross-products.
        both=np.column_stack([design,responses])
        grams=(weights@(both[:,:,None]*both[:,None,:]).reshape(len(y),-1)).reshape(len(weights),both.shape[1],-1)
        beta=np.linalg.solve(grams[:,:-6,:-6],grams[:,:-6,-6:])
        err=grams[:,-6:,-6:]-grams[:,-6:,:-6]@beta
        sig=np.sqrt(err.diagonal(axis1=1,axis2=2))
        endpoints=np.percentile(err[:,0,1:]/sig[:,0:1]/sig[:,1:],[2.5,97.5],axis=0)
        for j,(name,x) in enumerate(ms.items()):
            value=point_partial(ranks(x[mask],rr),y,controls);expected=saved['rho'][name][str(int(layer))][0]
            diff=abs(value-expected) if value is not None else None
            result['points'][name+'/'+str(int(layer))]={'computed':value,'saved':expected,'abs_difference':diff}
            lo,hi=endpoints[:,j]
            result['points'][name+'/'+str(int(layer))]['interval']=[float(lo),float(hi)]
            result['max_endpoint_error']=max(result['max_endpoint_error'],float(np.max(np.abs(endpoints[:,j]-saved['rho'][name][str(int(layer))][1:]))))
            hits=result['signed_counts'].setdefault(name,{'positive':0,'negative':0})
            hits['positive']+=int(value>=.10 and lo>0)
            hits['negative']+=int(value<=-.10 and hi<0)
            if diff is not None:result['max_abs_difference']=max(result['max_abs_difference'],diff)
    report['primary_partial_points'][tag]=result

print(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))

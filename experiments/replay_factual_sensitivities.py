"""Retrospective A4f sensitivities using saved responses, including corrected S3.
Keep S8's historical overlap screen fixed to isolate response-scoring effects.
Run from the project root after rescore_cached_facts.py.
"""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np
from a4_analysis import verdict
from a4f_s3_fix import S3
from bayeslens.scoring import POLICIES, score, legacy_whole_words

root = Path('results/phaseA')
out = Path('revision_results/scoring/corrected')
summary = json.loads((out/'rescore.json').read_text())
data = lambda name: dict(np.load(root/(name+'.npz'), allow_pickle=False))
read = lambda name: json.loads((root/(name+'.json')).read_text())
fm, z, cov = data('a4f_facts_model'), data('a4f_measures'), data('a4f_s3_model')
for source in (z, cov):
    np.testing.assert_array_equal(fm['ids'], source['ids'])
answers = {(s, int(f['id'])): f['answers'] for s in ('s1','s5b') for f in read(s+'_facts')['facts']}
aliases = [answers[str(s), int(i)] for s, i in zip(fm['source'], fm['ids'])]
objects = {k: [e['obj'] for e in examples] for k, examples in read('a4f_gate')['examples'].items()}
demos = [objects[str(k)] for k in fm['prop']]
overlap = np.array([any(legacy_whole_words(a, o) or legacy_whole_words(o, a)
                        for a in group if len(a)>1 for o in demo)
                    for group, demo in zip(aliases, demos)])
np.testing.assert_array_equal(fm['ids'][overlap], read('a4f_s8_robust')['s8']['flagged_ids'])
names = list(map(str, fm['relations']))
rel = fm['rel'].astype(int)
n = len(rel)
def subset(arrays, keep):
    return {k: v[...,keep] if v.ndim and v.shape[-1] == n else v for k,v in arrays.items()}

def rerun(keep):
    inf = []
    for i, name in enumerate(names):
        labels = correct[keep & (rel == i)]
        if labels.sum() >= 10 and (~labels).sum() >= 10:
            inf.append(name)
    sample = subset(current, keep)
    test = S3(subset(z, keep), sample, inf)
    points, labels = test.run([sample['model_ent'],sample['model_pmax']], pi=0)
    return dict(excluded=int((~keep).sum()), informative=inf, used=int(test.mask.sum()),
                hits=int(test.correct[test.mask].sum()), rho=points, labels=labels,
                verdict=verdict(labels))

def same(a,b):
    for key, row in a['rho'].items():
        for layer, triple in row.items():
            np.testing.assert_allclose(triple,b['rho'][key][layer],atol=1e-9,rtol=0)
    assert a['labels'] == b['labels']

report = {}
for policy in POLICIES:
    gate = summary['gate']['fewshot_14b'][policy]
    matches = [[a for a in group if score([a],str(t),policy)] for group,t in zip(aliases,fm['generations'])]
    correct = np.array(list(map(bool,matches)))
    demo_hit = np.array([any(a.strip().lower() in {o.lower() for o in demo} for a in group)
                         for group,demo in zip(matches,demos)])
    assert int(correct.sum()) == gate['correct']
    if policy == 'lexical':
        np.testing.assert_array_equal(correct, fm['correct'])
        np.testing.assert_array_equal(demo_hit, fm['copy'])
    current = dict(fm, correct=correct.astype(float), copy=demo_hit.astype(float))
    inf = gate['informative_relations']
    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        np.savez(tmp/'facts.npz', **current)
        (tmp/'gate.json').write_text(json.dumps(dict(informative_relations=inf)))
        subprocess.run([sys.executable,'-B','experiments/a4_analysis.py',
                        '--measures',root/'a4f_measures.npz','--facts-model',tmp/'facts.npz',
                        '--subject-model',root/'a4f_s3_model.npz',
                        '--gate',tmp/'gate.json','--log',tmp/'analysis.log','--json',tmp/'analysis.json'],
                       stdout=subprocess.DEVNULL,check=True)
        analysis = json.loads((tmp/'analysis.json').read_text())['results']
    for name, row in analysis['primary']['rho'].items():
        for layer, triple in row.items():
            ref = summary['primary_14b'][policy]['per_layer'][layer][name]
            np.testing.assert_allclose(triple,[ref['rho'],*ref['ci95']],atol=1e-9,rtol=0)
    sec = analysis['secondary']
    rho, labels = S3(z,current,inf).run([cov['ent_subject'],cov['pmax_subject']])
    same(sec['S3'], dict(rho=rho,labels=labels))
    sec['S7'] = rerun(~demo_hit)
    sec['S8'] = rerun(~overlap)
    sec['S9'] = {name:rerun(rel!=names.index(name)) for name in inf}
    if policy == 'lexical':
        same(sec['S3'],read('a4f_s3_fix')['s3_corrected'])
        same(sec['S7'],read('a4f_s7_copy')['s7'])
        archive = read('a4f_s8_robust')
        same(sec['S8'],archive['s8']['result'])
        for name,v in sec['S9'].items():
            same(v,archive['s9'][name])
    report[policy] = dict(status='retrospective sensitivity only',gate=gate['verdict'],**analysis)
    print(policy,gate['verdict'],[(k,sec[k]['excluded'],sec[k]['used'],sec[k]['hits'],sec[k]['verdict']) for k in ('S7','S8')],
          {name:v['verdict'] for name,v in sec['S9'].items()},flush=True)
payload = json.dumps(report, indent=2, allow_nan=False)
target = out/'sensitivities.json'
if target.exists():
    if json.loads(target.read_text()) != json.loads(payload):
        raise ValueError('Existing sensitivity results differ. Inspect in a fresh worktree.')
    print('All previously saved sensitivity values reproduced.')
else:
    with target.open('x') as stream:
        stream.write(payload+'\n')

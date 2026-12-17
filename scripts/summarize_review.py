"""Summarize controlled affinity and kernel experiments (Python 3.4+)."""
import collections
import csv
import hashlib
import json
import os

root=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(root)
review='results/review_20261128'


def load(path):
    with open(path) as f: return json.load(f)


binding=[]
for m,n,t in [(80,80,16),(400,600,16),(800,1200,32)]:
    cases={}
    for policy in ['legacy','bound_legacy','balanced']:
        r=load('%s/baseline_affinity/%s_%dx%d_t%d.json'%(review,policy,m,n,t))
        cases[policy]={'seconds':r['seconds'],'iterations':r['iterations'],'timings':r['timings']}
    binding.append({'m':m,'n':n,'threads':t,'cases':cases,
                    'binding_gain':cases['legacy']['seconds']/cases['bound_legacy']['seconds'],
                    'balanced_gain':cases['bound_legacy']['seconds']/cases['balanced']['seconds']})

kernels=[]
for m,n,t in [(80,80,4),(80,80,16),(400,600,8),(400,600,16),(800,1200,16),(800,1200,32)]:
    a=load('%s/ablation/forkjoin_%dx%d_t%d.json'%(review,m,n,t))
    b=load('%s/ablation/persistent_%dx%d_t%d.json'%(review,m,n,t))
    kernels.append({'m':m,'n':n,'threads':t,'forkjoin_seconds':a['seconds'],'persistent_seconds':b['seconds'],
                    'ratio_forkjoin_persistent':a['seconds']/b['seconds']})

spins=[]
for m,n,t in [(80,80,16),(400,600,16),(800,1200,32)]:
    values={}
    for spin in [0,1000,300000]:
        r=load('%s/ablation/spin%d_%dx%d_t%d.json'%(review,spin,m,n,t))
        values[str(spin)]=r['seconds']
    spins.append({'m':m,'n':n,'threads':t,'seconds':values})

topology=load(review+'/baseline_affinity/topology.json')
cpu_core={}
for item in topology['physical_cores']:
    for cpu in item['cpus']: cpu_core[cpu]=(item['socket'],item['core'])
placement=[]
for policy in ['legacy','bound_legacy','balanced']:
    for t in [16,32]:
        path='%s/baseline_affinity/%s_t%d_placement.csv'%(review,policy,t)
        with open(path) as f: rows=list(csv.DictReader(f))
        occupancy=collections.Counter((int(r['socket_start']),int(r['core_start'])) for r in rows)
        allowed_union=set(int(cpu) for r in rows for cpu in r['allowed_cpus'].split(';'))
        mask_occupancy=collections.Counter(cpu_core[cpu] for cpu in allowed_union)
        placement.append({'policy':policy,'threads':t,'allowed_per_thread_min':min(int(r['allowed_count']) for r in rows),
                          'allowed_per_thread_max':max(int(r['allowed_count']) for r in rows),
                          'max_threads_per_core_at_start':max(occupancy.values()),
                          'max_allowed_smt_per_core':max(mask_occupancy.values()),
                          'migrations_observed':sum(int(r['migrations']) for r in rows)})

checks=load(review+'/validation/summary.json')
assert checks['passed']
summary={'binding_cases':binding,'kernel_cases':kernels,'spin_cases':spins,'placement':placement,
         'kernel_checks_passed':True,'kernel_check_count':len(checks['checks']),
         'date_moscow':'2026-11-28','source_sha256':hashlib.sha256(open('src/solver.cpp','rb').read()).hexdigest()}
with open(review+'/analysis.json','w') as f: json.dump(summary,f,indent=2)
print(json.dumps({'kernel_checks':len(checks['checks']),'binding_cases':binding,'placement':placement},indent=2))

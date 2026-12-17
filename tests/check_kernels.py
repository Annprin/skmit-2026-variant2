"""Exercise serial/OpenMP/MPI kernels, halos, stretched grids and early exit.

Python 3.4 compatible; run inside a compute-node allocation with Open MPI loaded.
"""
import csv
import json
import math
import os
import subprocess
import sys

root=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(root)
outdir='results/review_20261128/validation'
os.makedirs(outdir,exist_ok=True)
checks=[]


def run(mode,m,n,p=1,t=1,kernel='persistent',extra=None,expected=0):
    label='%s_%dx%d_p%d_t%d_%s' % (mode,m,n,p,t,kernel)
    if extra: label+='_limited'
    base=os.path.join(outdir,label)
    args=['./bin/poisson_'+mode,'--m',str(m),'--n',str(n),'--tol','1e-11',
          '--kernel',kernel,'--repeats','1','--warmups','1','--result',base+'.json',
          '--solution',base+'.csv','--placement',base+'_placement']
    if extra: args+=extra
    command=['python3','scripts/rank_affinity.py',str(t),'balanced']+args
    if mode in ['mpi','hybrid']:
        command=['mpirun','-np',str(p),'--map-by','slot:PE=%d'%t,'--bind-to','core']+command
    proc=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE,universal_newlines=True)
    stdout,stderr=proc.communicate(timeout=120)
    with open(base+'.stderr','w') as f: f.write(stderr)
    if proc.returncode!=expected:
        raise AssertionError((label,proc.returncode,expected,stderr[-1800:]))
    if expected==2:
        checks.append({'case':label,'expected_rejection':True})
        return None,None
    with open(base+'.json') as f: result=json.load(f)
    assert result['threads']==t,(label,result['threads'])
    assert result['converged']==(expected==0),(label,result)
    assert result['iterations']<=(m-1)*(n-1)
    assert result['inside_cells']+result['outside_cells']+result['clipped_cells']==(m-1)*(n-1)
    assert abs(result['area']-.5)<1e-10,(label,result['area'])
    for rank in range(p):
        with open(base+'_placement.rank%d.csv'%rank) as f: placement=list(csv.DictReader(f))
        assert len(placement)==t,(label,rank,len(placement))
        assert all(int(row['allowed_count'])==1 and row['cpu_start']==row['cpu_end'] for row in placement),(label,placement)
        assert len({row['cpu_start'] for row in placement})==t
    with open(base+'.csv') as f: values=[float(r['w']) for r in csv.DictReader(f)]
    assert all(math.isfinite(value) for value in values)
    checks.append({'case':label,'iterations':result['iterations'],'converged':result['converged']})
    return result,values


def compare(a,b,label):
    assert len(a)==len(b),label
    error=max(abs(x-y) for x,y in zip(a,b))
    assert error<2e-8,(label,error)
    checks.append({'comparison':label,'max_error':error})


reference={}
for m,n in [(20,20),(80,80),(81,83),(9,120),(120,9)]:
    _,reference[m,n]=run('seq',m,n)
    _,other=run('seq',m,n,kernel='forkjoin')
    compare(reference[m,n],other,'serial kernels %dx%d'%(m,n))
for kernel in ['forkjoin','persistent']:
    for t in [1,4,16]:
        _,values=run('omp',80,80,t=t,kernel=kernel)
        compare(reference[80,80],values,'OpenMP %s %d'%(kernel,t))
    for m,n in [(9,120),(120,9)]:
        _,values=run('omp',m,n,t=4,kernel=kernel)
        compare(reference[m,n],values,'stretched OpenMP %s %dx%d'%(kernel,m,n))
    for p in [1,2,4]:
        _,values=run('mpi',81,83,p=p,kernel=kernel)
        compare(reference[81,83],values,'uneven MPI %s p%d'%(kernel,p))
    _,values=run('hybrid',81,83,p=2,t=4,kernel=kernel)
    compare(reference[81,83],values,'hybrid '+kernel)
    run('omp',80,80,t=4,kernel=kernel,extra=['--max-iter','1'],expected=3)
run('mpi',9,120,p=1,expected=2)
summary={'passed':True,'checks':checks}
with open(os.path.join(outdir,'summary.json'),'w') as f: json.dump(summary,f,indent=2)
print(json.dumps({'passed':True,'checks':len(checks)},indent=2))

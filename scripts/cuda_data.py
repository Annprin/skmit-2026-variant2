"""Read one synchronized, complete experiment per configuration on Polus."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'results/cuda'
PHASES = ('init','coeff','start','apply','update','direction','restart','reduce',
          'pack','halo','global','h2d','d2h','verify_apply','verify','finish')
GRIDS = [(800,1200,0), (1600,2400,0), (12000,19200,32), (16800,27000,16)]
CPU = [('seq',1,1),('omp',1,20),('mpi',20,1)]
SMT = CPU+[('hybrid',20,8)]
GPU = [('cuda',1,1),('cuda',2,1)]
SMALL = [(81,83,0), (80,80,0)]

def prefix(grid,config):
    m,n,k = grid
    mode,p,t = config
    return DATA / f'{mode}_{m}x{n}_p{p}_t{t}_k{k}'

def load_case(grid,config,folder=DATA):
    m,n,k = grid
    mode,p,t = config
    records = []
    for rank in range(p):
        path = folder / (prefix(grid,config).name+f'.rank{rank}.json')
        row = json.loads(path.read_text())
        assert (row['m'],row['n'],row['limit'],row['mode'],row['ranks'],row['threads'],row['rank'])==(m,n,k,mode,p,t,rank),path
        assert all(math.isfinite(x) for x in row.values() if isinstance(x,float)),path
        assert all(row[name]>=0 for name in PHASES),path
        assert abs(sum(row[name] for name in PHASES)-row['total']) < 1e-7*row['total'],path
        assert row['total']>=row['pcg']>0 and row['restarts']==0,path
        if k:
            assert row['iterations']==k and not row['converged'],path
        else:
            assert row['converged'] and row['update_norm']<row['tol'],path
        if mode=='cuda':
            assert row['bytes']<row['capacity'] and row['d2h']>0 and row['reduce']>0,path
            if p==2:
                assert min(row['h2d'],row['halo'],row['global'])>0,path
        records.append(row)
    if mode=='cuda':
        assert len({r['pci'] for r in records})==p
    for field in ('iterations','checksum','relative_residual','energy','max_abs_u','update_norm'):
        assert len({r[field] for r in records})==1,(field,grid,config)
    # Use one critical process for the additive breakdown and the total.
    row = max(records,key=lambda r:r['total']).copy()
    row['pcg_max'] = max(r['pcg'] for r in records)
    row['mem_pct'] = max(100*r['bytes']/r['capacity'] for r in records) if mode=='cuda' else 0
    return row

def collect(grids=GRIDS,control=False):
    rows = []
    for grid in grids:
        configs=([CPU[0]] if grid in SMALL else CPU)+(GPU[1:] if grid[0]==16800 else GPU)
        if control: configs=SMT
        folder=ROOT/'results/cuda_c2_control' if control else DATA
        group=[load_case(grid,c,folder) for c in configs]
        ref=group[0]
        for r in group:
            assert r['iterations']==ref['iterations'] and r['tol']==ref['tol'],(grid,r['mode'])
            for col in ('checksum','energy','max_abs_u','relative_residual','update_norm'):
                assert math.isclose(r[col],ref[col],rel_tol=1e-6,abs_tol=1e-13),(grid,r['mode'],col,r[col],ref[col])
            r['speedup']=ref['total']/r['total']
            r['pcg_speedup']=ref['pcg_max']/r['pcg_max']
            r['efficiency']=r['speedup']/(r['ranks']*r['threads'])
            r['residual_diff']=abs(r['relative_residual']-ref['relative_residual'])
            r['checksum_diff']=abs(r['checksum']-ref['checksum'])
        rows.extend(group)
    return rows

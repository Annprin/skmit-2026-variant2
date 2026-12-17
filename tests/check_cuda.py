"""Validate all profile records and compare full GPU fields on two small problems."""
import csv
import json
import math
import sys
from pathlib import Path
from reference import reference

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from cuda_data import DATA, GRIDS, SMALL, CPU, GPU, collect, prefix

def field(grid,config):
    with prefix(grid,config).with_suffix('.csv').open() as stream:
        values = {(int(r['i']),int(r['j'])):float(r['w']) for r in csv.DictReader(stream)}
    assert len(values)==(grid[0]+1)*(grid[1]+1)
    return values

def main():
    rows=collect()
    small=collect(SMALL)
    control=collect(GRIDS[:1],control=True)
    checks=[]
    direct=reference(81,83)
    for grid in SMALL:
        ref=field(grid,CPU[0])
        for config in GPU:
            gpu=field(grid,config)
            assert gpu.keys()==ref.keys()
            difference=max(abs(gpu[k]-ref[k]) for k in ref)
            assert difference<1e-10,(grid,config,difference)
            check=dict(m=grid[0],n=grid[1],gpus=config[1],max_difference=difference)
            if grid[0]==81:
                check['direct_error']=max(abs(gpu[i,j]-math.sin(-1.5+2.5*i/81+1.5*j/83)
                                                  -direct[(i-1)*82+j-1])
                                          for i in range(1,81) for j in range(1,83))
                assert check['direct_error']<1e-6
            if grid[0]==80:
                check['manufactured_error']=max(abs(v-math.sin(-1.5+2.5*i/80+1.5*j/80))
                                                   for (i,j),v in gpu.items())
                assert check['manufactured_error']<1e-6
            checks.append(check)
    for m,p in [(12000,1),(16800,2)]:
        row=next(r for r in rows if r['mode']=='cuda' and r['m']==m and r['ranks']==p)
        assert row['mem_pct']>80
    result=dict(passed=True,measured=len(rows),small_cases=len(small),cpu_control=len(control),fields=checks,
                max_checksum_diff=max(r['checksum_diff'] for r in rows),
                max_residual_diff=max(r['residual_diff'] for r in rows))
    (DATA/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    main()

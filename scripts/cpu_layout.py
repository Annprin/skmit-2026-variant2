#!/usr/bin/env python3
"""Physical-core/SMT order restricted to the current Linux affinity mask.

The compute nodes include old Python installations; only Python 3.4 APIs are used.
"""
import json
import os
import sys


def read_int(path):
    with open(path) as stream:
        return int(stream.read())


def layout():
    allowed=sorted(os.sched_getaffinity(0))
    cores={}
    for cpu in allowed:
        base='/sys/devices/system/cpu/cpu%d/topology/' % cpu
        key=(read_int(base+'physical_package_id'),read_int(base+'core_id'))
        cores.setdefault(key,[]).append(cpu)
    groups=[cores[k] for k in sorted(cores)]
    balanced=[group[level] for level in range(max(map(len,groups))) for group in groups if level<len(group)]
    legacy=[group[0] for group in groups]+sorted(cpu for group in groups for cpu in group[1:])
    return {'allowed_cpus':allowed,'physical_cores':[{'socket':k[0],'core':k[1],'cpus':cores[k]} for k in sorted(cores)],'balanced_order':balanced,'legacy_order':legacy}


def select(policy,count):
    data=layout()
    values=data['balanced_order' if policy=='balanced' else 'legacy_order']
    if count>len(values):
        raise RuntimeError('Not enough allowed hardware threads')
    return values[:count]


if __name__=='__main__':
    policy=sys.argv[1] if len(sys.argv)>1 else 'json'
    if policy in ['balanced','legacy']:
        count=int(sys.argv[2]) if len(sys.argv)>2 else len(layout()['allowed_cpus'])
        print(' '.join(str(cpu) for cpu in select(policy,count)))
    else:
        data=layout(); data['python_version']=sys.version
        print(json.dumps(data,indent=2))

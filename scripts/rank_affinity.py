#!/usr/bin/env python3
"""Bind each rank's threads inside the rank mask assigned by Open MPI/LSF."""
import os
import sys
import socket
import json
import hashlib
from cpu_layout import select

threads=int(sys.argv[1])
policy=sys.argv[2]
command=sys.argv[3:]
if not command:
    raise SystemExit('Usage: rank_affinity.py THREADS balanced|legacy COMMAND ...')
cpus=select(policy,threads)
os.sched_setaffinity(0,set(cpus))
os.environ['OMP_NUM_THREADS']=str(threads)
os.environ['OMP_DYNAMIC']='FALSE'
os.environ['OMP_PROC_BIND']='TRUE'
os.environ['GOMP_CPU_AFFINITY']=' '.join(str(cpu) for cpu in cpus)
os.environ.pop('OMP_PLACES',None)
os.environ.pop('OMP_THREAD_LIMIT',None)
if '--placement' in command:
    prefix=command[command.index('--placement')+1]
    rank=os.environ.get('OMPI_COMM_WORLD_RANK','0')
    binary=os.path.realpath(command[0])
    with open(binary,'rb') as stream:
        binary_hash=hashlib.sha256(stream.read()).hexdigest()
    with open(prefix+'.rank'+rank+'.host.json','w') as stream:
        json.dump({'rank':int(rank),'host':socket.gethostname(),'selected_cpus':cpus,
                   'threads':threads,'policy':policy,'binary':binary,
                   'binary_sha256':binary_hash,'omp_proc_bind':'TRUE',
                   'gomp_cpu_affinity':os.environ['GOMP_CPU_AFFINITY']},stream,indent=2)
os.execvp(command[0],command)

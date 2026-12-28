"""Non-preemptive GPU availability checks. Never signals foreign processes."""
from __future__ import annotations
import os
import subprocess


def snapshot(index=0):
    r=subprocess.run(['nvidia-smi','--query-gpu=index,uuid,memory.free,memory.total,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=15)
    devices=[]
    for line in r.stdout.splitlines():
        if not line.strip():continue
        fields=[x.strip() for x in line.split(',')]
        if len(fields)!=5:raise RuntimeError('unexpected GPU inventory format')
        devices.append({'index':int(fields[0]),'uuid':fields[1],'free_mib':int(fields[2]),'total_mib':int(fields[3]),'utilization_percent':int(fields[4])})
    chosen=next((d for d in devices if d['index']==index),None)
    if chosen is None:raise RuntimeError(f'GPU {index} absent')
    p=subprocess.run(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,process_name,used_memory','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=15)
    apps=[]
    for line in p.stdout.splitlines():
        if not line.strip():continue
        f=[x.strip() for x in line.split(',',3)]
        if len(f)!=4:raise RuntimeError('unexpected compute process format')
        if f[1]==chosen['uuid']:apps.append({'pid':int(f[0]),'gpu_uuid':f[1],'process_name':f[2],'used_mib':int(f[3]) if f[3].isdigit() else None})
    return {'gpu':chosen,'compute_processes':apps}


def admission(state,*,min_free_mib=24000,allowed_pids=(),max_utilization=5):
    allowed={int(x) for x in allowed_pids};foreign=[p for p in state['compute_processes'] if p['pid'] not in allowed]
    reasons=[]
    if foreign:reasons.append('foreign_compute_owner')
    if state['gpu']['free_mib']<min_free_mib:reasons.append('insufficient_free_memory')
    if state['gpu']['utilization_percent']>max_utilization:reasons.append('gpu_busy')
    return {'ready':not reasons,'reasons':reasons,'foreign_processes':foreign,'snapshot':state}


def require_free(*,min_free_mib=24000,allowed_pids=(),index=0,max_utilization=5):
    # max_utilization=100 makes graphics utilization informational only (manual
    # test profile); foreign-compute-owner and free-memory checks stay strict.
    result=admission(snapshot(index),min_free_mib=min_free_mib,allowed_pids=set(allowed_pids)|{os.getpid()},max_utilization=max_utilization)
    if not result['ready']:raise RuntimeError('GPU not available; no process was stopped: '+str(result))
    return result

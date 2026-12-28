"""Offline operator approach labels, separate from native/runtime termination."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import time


SESSION_OUTCOME_KEYS={'y':'success','n':'failure','?':'uncertain'}


def record_review(trial_path,*,outcome,near_intent,block_id,notes='',label_source='operator_visual_judgment',session=None):
    """Immutable operator approach label, separate from runtime/native termination.

    ``session`` (v2 continuous session only) adds session/anchor/start-class
    provenance; the file is fsynced so it is durable before any reset."""
    path=Path(trial_path).resolve()
    if path.name!='trial.json':raise ValueError('select the exact probe trial.json')
    raw=path.read_bytes();trial=json.loads(raw)
    if outcome not in ['success','failure','uncertain']:raise ValueError('unknown approach label')
    if not trial.get('trial_id') or not trial.get('model_id'):raise ValueError('missing probe identity')
    if not isinstance(block_id,str) or not block_id:raise ValueError('explicit reset/block identity required; use unpaired if not matched')
    if trial['mode']=='joystick_near' and not near_intent:raise ValueError('record intended near-start intervention; use unspecified if unavailable')
    target=path.parent/'operator_review.json'
    if target.exists():raise FileExistsError('preserve previous review; do not overwrite an outcome')
    run_manifest=path.parents[2]/'run_manifest.json'
    manifest=json.loads(run_manifest.read_text()) if run_manifest.is_file() else {}
    result={'schema':'probe_operator_review.v1' if session is None else 'probe_operator_review.v2_session','trial_id':trial['trial_id'],'component':trial['component'],'mode':trial['mode'],'model_id':trial['model_id'],'trial_file_sha256':hashlib.sha256(raw).hexdigest(),'approach_outcome':outcome,'near_start_intent_class':near_intent if trial['mode']=='joystick_near' else None,'reset_block_id':block_id,'notes':notes,'label_source':label_source,'recorded_at_unix':time.time(),'runtime_stop_source':trial['stop_source'],'native_stop_fired':trial['native_stop_fired'],'runtime_fault':trial.get('fault'),'hard_abort':trial['hard_abort'],'board_id':trial.get('board_id',manifest.get('board_id')),'target_instance_id':trial.get('target_instance_id',manifest.get('target_instance_id')),'clients_mode':manifest.get('clients_mode','unknown'),'not_autonomous_system_success':True,'not_skill_extraction_result':True}
    if session is not None:result['session']=dict(session)
    with target.open('x') as f:
        f.write(json.dumps(result,indent=2)+'\n');f.flush();os.fsync(f.fileno())
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trial',type=Path,required=True)
    p.add_argument('--outcome',choices=['success','failure','uncertain'])
    p.add_argument('--near-intent');p.add_argument('--block-id',required=True);p.add_argument('--notes',default='')
    p.add_argument('--label-source',default='operator_visual_judgment')
    a=p.parse_args(argv)
    outcome=a.outcome or input('Observed approach outcome (success/failure/uncertain): ').strip()
    result=record_review(a.trial,outcome=outcome,near_intent=a.near_intent,block_id=a.block_id,notes=a.notes,label_source=a.label_source)
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()

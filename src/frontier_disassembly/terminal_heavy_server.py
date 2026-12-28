"""Serve the exact terminal-heavy policy with authenticated native normalization.

This process has no robot/camera imports or clients. Model allocation happens
only after norm/config checks and a non-preemptive GPU admission check.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import time

MODEL_ID='terminal_stop_heavy__cont9999_u10000'
CONFIG='pi05_droid_ur5e_lora_10hz'
CHECKPOINT=Path(os.environ.get('VLA_CHECKPOINT','checkpoints/terminal_stop_heavy/9999'))
NATIVE_ASSET='ur5e_terminal_stop_heavy_10hz'
NORM_SHA='e3dff1fbf5ca7dc466683dd3d4e95e1528aca2172592373e0d3d1c8c9b69dab5'

def preflight():
    norm=CHECKPOINT/'assets'/NATIVE_ASSET/'norm_stats.json'
    if not (CHECKPOINT/'params').is_dir() or not norm.is_file():raise FileNotFoundError('native checkpoint/normalization absent')
    actual=hashlib.sha256(norm.read_bytes()).hexdigest()
    if actual!=NORM_SHA:raise ValueError('native normalization changed')
    return {'model_id':MODEL_ID,'checkpoint_path':str(CHECKPOINT),'config':CONFIG,'native_asset':NATIVE_ASSET,'norm_sha256':actual,'action_horizon':10,'decoded_action_dim':7,'action_semantics':'absolute_joint_and_normalized_gripper','nominal_training_hz':10,'components':['cpu_fan','ram','connector','graphic_card','cpu'],'robot_camera_access':False}

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--port',type=int,default=8000);p.add_argument('--host',choices=['127.0.0.1','localhost'],default='127.0.0.1');p.add_argument('--preflight',action='store_true');p.add_argument('--min-free-mib',type=int,default=24000);p.add_argument('--allowed-owned-gpu-pid',type=int,action='append',default=[]);p.add_argument('--max-utilization-percent',type=int,choices=range(0,101),default=5,metavar='0..100',help='GPU utilization admission limit; default 5 (nightly policy). 100 = manual test profile: utilization informational, foreign-owner and free-memory checks unchanged');a=p.parse_args(argv)
    metadata=preflight()
    if a.preflight:print(json.dumps(metadata,indent=2));return
    from . import gpu_guard
    gate=gpu_guard.require_free(min_free_mib=a.min_free_mib,allowed_pids=a.allowed_owned_gpu_pid,max_utilization=a.max_utilization_percent)
    print(json.dumps({'status':'RESOURCE_GATE_PASS','max_utilization_percent':a.max_utilization_percent,'utilization_informational':a.max_utilization_percent>=100,'gate':gate}),flush=True)
    signal.signal(signal.SIGINT,signal.default_int_handler)
    from openpi.policies import policy_config
    from openpi.training import checkpoints,config
    from openpi.shared import normalize
    from openpi.serving import websocket_policy_server
    cfg=config.get_config(CONFIG);data=cfg.data.create(cfg.assets_dirs,cfg.model)
    if cfg.model.action_horizon!=10 or not data.use_quantile_norm or [type(x).__name__ for x in data.data_transforms.outputs]!=['AbsoluteActions','UR5eOutputs']:
        raise RuntimeError('native policy input/output contract differs')
    norms=checkpoints.load_norm_stats(CHECKPOINT/'assets',NATIVE_ASSET)
    expected=normalize.deserialize_json((CHECKPOINT/'assets'/NATIVE_ASSET/'norm_stats.json').read_text())
    if normalize.serialize_json(norms)!=normalize.serialize_json(expected):raise RuntimeError('loaded norm differs from authenticated file')
    gpu_guard.require_free(min_free_mib=a.min_free_mib,allowed_pids=a.allowed_owned_gpu_pid,max_utilization=a.max_utilization_percent)
    start=time.monotonic();policy=policy_config.create_trained_policy(cfg,CHECKPOINT,norm_stats=norms)
    metadata['model_load_seconds']=time.monotonic()-start
    print(json.dumps({'status':'MODEL_LOADED_LISTENER_STARTING','metadata':metadata,'host':a.host,'port':a.port}),flush=True)
    websocket_policy_server.WebsocketPolicyServer(policy,host=a.host,port=a.port,metadata=metadata).serve_forever()
if __name__=='__main__':main()

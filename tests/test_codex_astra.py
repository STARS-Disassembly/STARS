import json
from pathlib import Path
import sys
import pytest
from frontier_disassembly.codex_astra import CodexAppServer,ForbiddenToolRequest,validate_proposal


def proposal(**updates):
    p={'observation_id':'o','component':'ram','decision':'DEFER','frame':None,'translation_m':None,'rotation_rotvec_rad':None,'reference_id':None,'reason':'insufficient evidence'};p.update(updates);return p


def test_no_skill_authorization_in_astra_contract():
    with pytest.raises(ValueError):validate_proposal(proposal(decision='REQUEST_SKILL'),observation_id='o',component='ram')


@pytest.mark.parametrize('bad',[float('nan'),float('inf'),True,'0.01'])
def test_invalid_motion_numbers_rejected(bad):
    p=proposal(decision='MOVE_COARSE',frame='tcp_at_observation',translation_m=[bad,0,0],rotation_rotvec_rad=[0,0,0])
    with pytest.raises(ValueError):validate_proposal(p,observation_id='o',component='ram')


def test_norm_bound_and_observation_binding():
    p=proposal(decision='MOVE_COARSE',frame='tcp_at_observation',translation_m=[.04,.04,0],rotation_rotvec_rad=[0,0,0])
    with pytest.raises(ValueError,match='bound'):validate_proposal(p,observation_id='o',component='ram')
    with pytest.raises(ValueError,match='binding'):validate_proposal(proposal(),observation_id='stale',component='ram')


def fake_server(tmp_path,tool=False):
    p=tmp_path/'fake_server.py'
    p.write_text('''import sys,json\ndef send(x): print(json.dumps(x),flush=True)\nfor line in sys.stdin:\n r=json.loads(line);m=r.get('method');i=r.get('id');p=r.get('params',{})\n if i is None:continue\n if m=='initialize':send({'id':i,'result':{'userAgent':'fixture'}})\n elif m=='account/read':send({'id':i,'result':{'account':{'type':'fixture'},'requiresOpenaiAuth':True}})\n elif m in ['thread/start','thread/resume','thread/read']:send({'id':i,'result':{'thread':{'id':'fixture-thread'}}})\n elif m=='turn/interrupt':send({'id':i,'result':{}})\n elif m=='turn/start':\n  req=json.loads(p['input'][0]['text']);send({'id':i,'result':{'turn':{'id':'fixture-turn'}}})\n  if TOOL:\n   send({'method':'item/started','params':{'threadId':'fixture-thread','turnId':'fixture-turn','item':{'type':'commandExecution','id':'forbidden'}}})\n  else:\n   value={'observation_id':req['observation_id'],'component':req['component'],'decision':'DEFER','frame':None,'translation_m':None,'rotation_rotvec_rad':None,'reference_id':None,'reason':'synthetic transport fixture'}\n   send({'method':'item/completed','params':{'threadId':'fixture-thread','turnId':'fixture-turn','item':{'id':'answer','type':'agentMessage','phase':'final_answer','text':json.dumps(value)}}})\n   send({'method':'turn/completed','params':{'threadId':'fixture-thread','turn':{'id':'fixture-turn','status':'completed'}}})\n'''.replace('TOOL',repr(tool)))
    return [sys.executable,str(p)]


def test_persistent_process_thread_readback_and_repeated_requests(tmp_path):
    img=tmp_path/'fixture.png';img.write_bytes(b'not passed to a real model')
    with CodexAppServer(tmp_path,tmp_path/'registry.json',argv=fake_server(tmp_path),timeout=5) as server:
        pid=server.process.pid
        for obs in ['first','second']:
            result=server.propose(episode_id='ep',observation_id=obs,component='ram',text='fixture',image_paths=[img])
            assert result['proposal']['observation_id']==obs
            assert result['thread_readback_verified']
            assert server.process.pid==pid
        assert len(server.threads)==1
    assert json.loads((tmp_path/'registry.json').read_text())['episodes']['ep']=='fixture-thread'


def test_forbidden_tool_activity_fails_without_robot_dispatch(tmp_path):
    img=tmp_path/'fixture.png';img.write_bytes(b'fixture')
    with CodexAppServer(tmp_path,tmp_path/'registry.json',argv=fake_server(tmp_path,tool=True),timeout=5) as server:
        with pytest.raises(ForbiddenToolRequest):server.propose(episode_id='ep',observation_id='o',component='ram',text='fixture',image_paths=[img])

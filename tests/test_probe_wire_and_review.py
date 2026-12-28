"""Independent codec oracle and immutable operator-verdict boundary tests."""
import json
from pathlib import Path
import numpy as np
import pytest
from frontier_disassembly import probe
from frontier_disassembly.probe_review import record_review


def test_probe_codec_interoperates_with_actual_openpi_client_codec():
    sdk=pytest.importorskip('openpi_client.msgpack_numpy')
    request={'observation/image':np.arange(48,dtype=np.uint8).reshape(4,4,3),'observation/wrist_image':np.zeros((4,4,3),dtype=np.uint8),'observation/state':np.arange(7,dtype=np.float32),'prompt':'Exact native task string.'}
    encoded=probe.wire_packb(request)
    assert encoded==sdk.packb(request)
    decoded=sdk.unpackb(encoded)
    assert np.array_equal(decoded['observation/state'],request['observation/state'])
    actions=np.arange(70,dtype=np.float32).reshape(10,7)
    back=probe.wire_unpackb(sdk.packb({'actions':actions,'timing':np.float64(1.2)}))
    assert np.array_equal(back['actions'],actions) and back['actions'].dtype==np.float32
    with pytest.raises(ValueError):probe.wire_packb(np.array([object()],dtype=object))


def test_operator_review_preserves_manual_stop_and_raw_trial(tmp_path):
    root=tmp_path/'run';trial=root/'trials'/'fake_trial'/'trial.json';trial.parent.mkdir(parents=True)
    trial.write_text(json.dumps({'trial_id':'fake_trial','model_id':'test_model','component':'ram','mode':'joystick_near','stop_source':'manual_stop','native_stop_fired':False,'hard_abort':False,'fault':None}))
    (root/'run_manifest.json').write_text(json.dumps({'clients_mode':'sim','board_id':'synthetic_board','target_instance_id':'ram_1'}))
    before=trial.read_bytes()
    r=record_review(trial,outcome='success',near_intent='fixture_translation',block_id='synthetic_unpaired',label_source='synthetic_test_annotation')
    assert trial.read_bytes()==before
    saved=json.loads((trial.parent/'operator_review.json').read_text())
    assert saved==r and saved['runtime_stop_source']=='manual_stop' and not saved['native_stop_fired']
    assert saved['clients_mode']=='sim' and saved['not_autonomous_system_success']
    assert saved['board_id']=='synthetic_board'
    with pytest.raises(FileExistsError):record_review(trial,outcome='failure',near_intent='fixture_translation',block_id='synthetic_unpaired')

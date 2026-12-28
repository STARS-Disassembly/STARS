"""Manual-test utilization profile: graphics load informational, ownership/memory strict."""
import pytest
from frontier_disassembly import gpu_guard, terminal_heavy_server


def state(free=29900, util=21, pids=()):
    return {'gpu': {'index': 0, 'uuid': 'fixture', 'free_mib': free, 'total_mib': 32607, 'utilization_percent': util},
            'compute_processes': [{'pid': p, 'gpu_uuid': 'fixture', 'process_name': 'fixture', 'used_mib': 1000} for p in pids]}


def test_default_require_free_still_rejects_graphics_load(monkeypatch):
    monkeypatch.setattr(gpu_guard, 'snapshot', lambda index=0: state())
    with pytest.raises(RuntimeError, match='gpu_busy'):
        gpu_guard.require_free()


def test_manual_profile_ignores_utilization_only(monkeypatch):
    monkeypatch.setattr(gpu_guard, 'snapshot', lambda index=0: state(util=100))
    assert gpu_guard.require_free(max_utilization=100)['ready']
    monkeypatch.setattr(gpu_guard, 'snapshot', lambda index=0: state(pids=[424242]))
    with pytest.raises(RuntimeError, match='foreign_compute_owner'):
        gpu_guard.require_free(max_utilization=100)
    monkeypatch.setattr(gpu_guard, 'snapshot', lambda index=0: state(free=23999))
    with pytest.raises(RuntimeError, match='insufficient_free_memory'):
        gpu_guard.require_free(max_utilization=100)


class _Stop(Exception):
    pass


def _captured_gate(monkeypatch, argv):
    seen = {}

    def fake_require_free(**kw):
        seen.update(kw)
        raise _Stop()
    monkeypatch.setattr(terminal_heavy_server, 'preflight', lambda: {})
    monkeypatch.setattr(gpu_guard, 'require_free', fake_require_free)
    with pytest.raises(_Stop):
        terminal_heavy_server.main(argv)
    return seen


def test_server_default_keeps_nightly_utilization_limit(monkeypatch):
    seen = _captured_gate(monkeypatch, ['--port', '18771'])
    assert seen == {'min_free_mib': 24000, 'allowed_pids': [], 'max_utilization': 5}


def test_server_manual_profile_passes_only_utilization(monkeypatch):
    seen = _captured_gate(monkeypatch, ['--port', '18771', '--max-utilization-percent', '100'])
    assert seen == {'min_free_mib': 24000, 'allowed_pids': [], 'max_utilization': 100}
    with pytest.raises(SystemExit):
        terminal_heavy_server.main(['--max-utilization-percent', '101'])

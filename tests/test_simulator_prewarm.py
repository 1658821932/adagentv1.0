"""Real lightweight workers test pre-fork isolation, log forwarding, cancellation, and fallback for simulator_prewarm."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

import pytest
from mcp_servers.worldengine.adapter import simulator_prewarm as warm
from mcp_servers.worldengine.adapter.launch import build_commands


@pytest.fixture
def sim_worker(tmp_path, monkeypatch):
    monkeypatch.setenv('SIMENGINE_PYTHON', sys.executable)
    monkeypatch.setenv('ADAGENT_SIM_PREWARM_ENABLED', 'true')
    monkeypatch.setenv('FAKE_API_KEY', 'fixture-secret-not-in-worker')
    root = tmp_path / 'engine'
    entry = root / 'projects/SimEngine/worldengine/runner/run_simulation.py'
    entry.parent.mkdir(parents=True)
    entry.write_text('PREWARMED_CONSTANT = "sim-loaded"\n')

    adapter = tmp_path / 'native_simulation.py'
    adapter.write_text('''import json, os, sys, time
from pathlib import Path
import importlib.util

def main():
    entry = Path(sys.argv[1]).resolve()
    spec = importlib.util.spec_from_file_location("_entry", str(entry))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    values = dict(value.split("=", 1) for value in sys.argv[2:] if "=" in value)
    output = Path(values["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    payload = dict(
        pid=os.getpid(),
        parent_pid=os.getppid(),
        credential_present=bool(os.getenv("FAKE_API_KEY")),
        loaded=getattr(mod, "PREWARMED_CONSTANT", None),
        cwd=os.getcwd(),
    )
    (output / "job.json").write_text(json.dumps(payload))
    print(f"sim_stdout_for={output.name}")
    if "fail=true" in sys.argv[2:]:
        print("sim_stderr_failure", file=sys.stderr)
        raise RuntimeError("fixture simulator failure")
    if "hang=true" in sys.argv[2:]:
        time.sleep(30)

if __name__ == "__main__":
    main()
''')

    with tempfile.TemporaryDirectory(prefix='adagent-sim-warm-test-') as directory:
        folder = Path(directory)
        monkeypatch.setattr(warm, '_layout', lambda policy: (root, entry.resolve(), Path(sys.executable), folder))
        policy = {'worldengine_root': str(root)}
        result = warm.start(policy, tmp_path / 'sim-prewarm.json')
        assert result['status'] == 'warming'
        end = time.monotonic() + 10
        while time.monotonic() < end:
            state = warm._read(folder / 'state.json')
            if state.get('status') in ('ready', 'failed'):
                break
            time.sleep(0.02)
        assert state['status'] == 'ready', (state, (folder / 'worker.log').read_text())
        yield policy, entry.resolve(), adapter, folder, result
        state = warm._read(folder / 'state.json')
        if warm._alive(state):
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
                    connection.settimeout(0.5)
                    connection.connect(str(folder / 'worker.sock'))
                    warm._send(connection, {'op': 'shutdown'})
                    warm._receive(connection)
            except (OSError, EOFError):
                os.kill(state['pid'], 15)
        end = time.monotonic() + 3
        while warm._alive(warm._read(folder / 'state.json')) and time.monotonic() < end:
            time.sleep(0.02)


def original_sim(adapter, entry, output, *extra):
    return [sys.executable, str(adapter), str(entry), f'output_dir={output}', *extra]


def client_command(folder, command):
    return [sys.executable, str(Path(warm.__file__).resolve()), 'client',
            '--socket', str(folder / 'worker.sock'), '--ready-timeout', '5', '--', *command]


def test_sim_worker_preforks_isolated_children_and_forwards_output(sim_worker, tmp_path, capsys):
    policy, entry, adapter, folder, first = sim_worker
    second = warm.start(policy, tmp_path / 'second-sim-prewarm.json')
    assert second['reused'] is True and first['pid'] == second['pid']

    for name in ('one', 'two'):
        warm.run_client(folder / 'worker.sock', original_sim(adapter, entry, tmp_path / name))
    captured = capsys.readouterr()
    assert 'sim_stdout_for=one' in captured.out
    assert 'sim_stdout_for=two' in captured.out

    one = json.loads((tmp_path / 'one/job.json').read_text())
    two = json.loads((tmp_path / 'two/job.json').read_text())
    assert one['pid'] != two['pid']
    assert one['parent_pid'] == two['parent_pid'] == first['pid']
    assert one['loaded'] == two['loaded'] == 'sim-loaded'
    assert one['credential_present'] is two['credential_present'] is False
    assert warm._read(folder / 'state.json')['completed_jobs'] == 2
    assert (folder / 'worker.sock').stat().st_mode & 0o777 == 0o600


def test_sim_worker_survives_child_failure_without_cold_replay(sim_worker, tmp_path):
    _, entry, adapter, folder, first = sim_worker
    with pytest.raises(RuntimeError, match='Prewarmed native simulator failed'):
        warm.run_client(folder / 'worker.sock', original_sim(adapter, entry, tmp_path / 'failed', 'fail=true'))
    assert (tmp_path / 'failed/job.json').exists()
    state = warm._read(folder / 'state.json')
    assert state['status'] == 'ready' and state['pid'] == first['pid']
    assert warm._alive(state)
    # Resident pre-fork worker remains healthy for subsequent jobs
    warm.run_client(folder / 'worker.sock', original_sim(adapter, entry, tmp_path / 'after'))
    assert (tmp_path / 'after/job.json').exists()


def test_cancelled_client_terminates_forked_child_and_keeps_worker_ready(sim_worker, tmp_path):
    _, entry, adapter, folder, first = sim_worker
    process = subprocess.Popen(client_command(folder, original_sim(adapter, entry, tmp_path / 'hanging', 'hang=true')))
    try:
        end = time.monotonic() + 5
        while not (tmp_path / 'hanging/job.json').exists() and time.monotonic() < end:
            time.sleep(0.02)
        assert (tmp_path / 'hanging/job.json').exists()
        job = json.loads((tmp_path / 'hanging/job.json').read_text())
        child_pid = job['pid']
        process.terminate()
        process.wait(timeout=3)
        end = time.monotonic() + 3
        while Path(f'/proc/{child_pid}').exists() and time.monotonic() < end:
            time.sleep(0.02)
        assert not Path(f'/proc/{child_pid}').exists()
        while warm._read(folder / 'state.json').get('status') != 'ready' and time.monotonic() < end:
            time.sleep(0.02)
        state = warm._read(folder / 'state.json')
        assert warm._alive(state) and state['pid'] == first['pid']
        assert state['status'] == 'ready'
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


def test_unavailable_worker_uses_original_cold_command(tmp_path):
    script = tmp_path / 'cold.py'
    script.write_text('from pathlib import Path\nPath(__file__).with_suffix(".ran").touch()\n')
    result = subprocess.run(client_command(tmp_path, [sys.executable, str(script)]), capture_output=True, timeout=5)
    assert result.returncode == 0, result.stderr
    assert script.with_suffix('.ran').exists()


def test_disable_and_missing_entry_preserve_cold_launch(tmp_path, monkeypatch):
    monkeypatch.setenv('ADAGENT_SIM_PREWARM_ENABLED', 'false')
    assert warm.start({}, tmp_path / 'off.json')['status'] == 'disabled'
    assert warm.locate({}) is None
    monkeypatch.setenv('ADAGENT_SIM_PREWARM_ENABLED', 'true')
    assert warm.start({'worldengine_root': str(tmp_path)}, tmp_path / 'missing.json')['status'] == 'unavailable'
    assert warm.locate({'worldengine_root': str(tmp_path)}) is None


def test_preheated_sim_launch_preserves_exact_native_arguments(tmp_path):
    args = argparse.Namespace(config='/cfg', checkpoint='/weights', model_name='p', data_type='s',
                              react_type='NR', asset_name='s', added_name='s')
    env = dict(WORLDENGINE_ROOT=str(tmp_path), WORLDENGINE_TEST_PATH=str(tmp_path / 'out'))
    cold_sim, *_, normal = build_commands(args, env)
    actual_sim, *_, effective = build_commands(args, dict(env, ADAGENT_SIM_PREWARM_SOCKET='/tmp/sim-private.sock'))
    assert actual_sim[actual_sim.index('--') + 1:] == cold_sim
    assert effective['simulator'] == normal['simulator']
    assert effective['evaluation_horizon'] == normal['evaluation_horizon']
    assert effective['simulator_prewarm']['scope'] == 'framework_imports_only_prefork_per_job'

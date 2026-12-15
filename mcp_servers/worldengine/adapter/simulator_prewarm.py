"""Local, opt-out pre-fork framework preloading for the WorldEngine simulator.

Heavy CPU-side Python imports (Hydra, NuPlan, OpenCV, Matplotlib, MTGS, SimEngine)
are loaded once in a single-threaded resident parent process with CUDA untouched.
Each simulation job runs inside a fresh os.fork() child so Hydra, monkeypatches
(replay_pose, evaluation_horizon, collision_report), and CUDA remain isolated per job.
"""
from __future__ import annotations

import argparse
import codecs
import fcntl
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import runpy
import select
import signal
import socket
import subprocess
import sys
import tempfile
import time
import traceback


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=str(path.parent), prefix='.' + path.name)
    try:
        with os.fdopen(fd, 'w') as handle:
            json.dump(value, handle, allow_nan=False)
        os.replace(name, str(path))
    finally:
        if os.path.exists(name):
            os.unlink(name)


def _read(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def _alive(state):
    try:
        fields = Path('/proc/{}/stat'.format(int(state['pid']))).read_text().rsplit(')', 1)[1].split()
        return fields[0] != 'Z' and fields[19] == state['process_start']
    except (KeyError, OSError, ValueError):
        return False


def _environment(source):
    # A resident native worker must not inherit host Agent API credentials.
    names = {'PATH', 'HOME', 'USER', 'LOGNAME', 'LANG', 'TMPDIR', 'LD_LIBRARY_PATH', 'PYTHONPATH',
             'CUDA_VISIBLE_DEVICES', 'NVIDIA_VISIBLE_DEVICES', 'PYTHONUNBUFFERED', 'PYTHONHASHSEED'}
    prefixes = ('LC_', 'OMP_', 'MKL_', 'OPENBLAS_', 'WORLDENGINE_', 'ADAGENT_')
    return {key: value for key, value in source.items() if key in names or key.startswith(prefixes)}


def _normalize_slot(policy):
    raw = policy.get('prewarm_slot')
    if raw is None:
        raw = os.environ.get('ADAGENT_PREWARM_SLOT')
    if raw is None:
        return None
    text = str(raw).strip()
    return None if text in ('', '0') else text


def _layout(policy):
    from .config import SIMENGINE_PYTHON
    root = Path(policy['worldengine_root']).resolve()
    entry = root / 'projects/SimEngine/worldengine/runner/run_simulation.py'
    interpreter = Path(os.environ.get('SIMENGINE_PYTHON') or SIMENGINE_PYTHON).absolute()
    stat = entry.stat()
    worker_stat = Path(__file__).stat()
    extra_stats = []
    for rel in (
        'projects/SimEngine/worldengine/manager/data_manager.py',
        'projects/SimEngine/worldengine/manager/dense_reward_manager.py',
        'projects/SimEngine/worldengine/render/mtgs/mtgs.py',
        'projects/SimEngine/worldengine/utils/agent_utils.py',
        'projects/SimEngine/worldengine/components/agents/policy/pdm_planner/scoring/pdm_scorer.py',
        'projects/SimEngine/worldengine/components/agents/policy/pdm_planner/observation/pdm_occupancy_map.py',
    ):
        p_rel = root / rel
        if p_rel.is_file():
            st_rel = p_rel.stat()
            extra_stats.append((rel, st_rel.st_size, st_rel.st_mtime_ns))
    slot = _normalize_slot(policy)
    identity_parts = [
        str(root), str(interpreter), str(entry), stat.st_size, stat.st_mtime_ns,
        worker_stat.st_size, worker_stat.st_mtime_ns,
        extra_stats,
        os.environ.get('CUDA_VISIBLE_DEVICES'),
    ]
    if slot is not None:
        identity_parts.append('slot:' + slot)
    identity = json.dumps(identity_parts, sort_keys=True)
    key = hashlib.sha256(identity.encode()).hexdigest()[:20]
    parent = Path(tempfile.gettempdir()) / ('adagent-sim-prewarm-' + str(os.getuid()))
    folder = parent / key
    return root, entry, interpreter, folder


def locate(policy):
    """Return an existing compatible simulator worker; never start work during a lookup."""
    if os.environ.get('ADAGENT_SIM_PREWARM_ENABLED', 'true').lower() in ('false', '0', 'off'):
        return None
    try:
        _, _, _, folder = _layout(policy)
    except (OSError, KeyError):
        return None
    state = _read(folder / 'state.json')
    if state.get('status') in ('warming', 'ready', 'busy') and _alive(state):
        return dict(socket_path=str(folder / 'worker.sock'), state_path=str(folder / 'state.json'), **state)
    return None


def start(policy, report_path):
    """Start asynchronously before selection. Failure preserves native cold launch."""
    if os.environ.get('ADAGENT_SIM_PREWARM_ENABLED', 'true').lower() in ('false', '0', 'off'):
        result = dict(status='disabled')
        _write(report_path, result)
        return result
    try:
        from .config import runtime_env, PROJECT_ROOT
        root, entry, interpreter, folder = _layout(policy)
        folder.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        folder.mkdir(exist_ok=True, mode=0o700)
        os.chmod(str(folder.parent), 0o700)
        os.chmod(str(folder), 0o700)
        with (folder / 'start.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            existing = locate(policy)
            if existing:
                result = dict(existing, reused=True)
            else:
                adapter_dir = Path(__file__).resolve().parent
                env = _environment(runtime_env(os.environ))
                slot = _normalize_slot(policy)
                if slot is not None:
                    env['ADAGENT_PREWARM_SLOT'] = slot
                env.update(
                    WORLDENGINE_ROOT=str(root),
                    PYTHONUNBUFFERED='1',
                    PYTHONPATH=os.pathsep.join([
                        str(root / 'projects/SimEngine'),
                        str(root / 'projects/AlgEngine'),
                        str(PROJECT_ROOT),
                        str(adapter_dir),
                    ]),
                )
                with (folder / 'worker.log').open('ab') as log:
                    process = subprocess.Popen(
                        [str(interpreter), str(Path(__file__).resolve()), 'serve',
                         '--entry', str(entry), '--folder', str(folder)],
                        cwd=str(root / 'projects/SimEngine'),
                        env=env,
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                fields = Path('/proc/{}/stat'.format(process.pid)).read_text().rsplit(')', 1)[1].split()
                state = dict(
                    status='warming',
                    pid=process.pid,
                    process_start=fields[19],
                    started_at=time.time(),
                    entry=str(entry),
                    scope='framework_imports_only_prefork_per_job',
                )
                _write(folder / 'state.json', state)
                result = dict(state, socket_path=str(folder / 'worker.sock'), state_path=str(folder / 'state.json'), reused=False)
        _write(report_path, result)
        return result
    except Exception as error:
        result = dict(status='unavailable', error_type=type(error).__name__, fallback='native_cold_launch')
        _write(report_path, result)
        return result


def _send(connection, value):
    connection.sendall(json.dumps(value, allow_nan=False).encode('utf-8') + b'\n')


def _receive(connection):
    data = bytearray()
    while not data.endswith(b'\n'):
        chunk = connection.recv(1)
        if not chunk:
            raise EOFError('Simulator prewarm connection closed')
        data.extend(chunk)
        if len(data) > 1024 * 1024:
            raise ValueError('Simulator prewarm message exceeds limit')
    return json.loads(data)


_SAFE_SIMENGINE_PRELOAD_MODULES = (
    'hydra',
    'omegaconf',
    'pyquaternion',
    'nuplan.common.utils.file_backed_barrier',
    'worldengine.utils',
    'worldengine.engine.engine_utils',
    'worldengine.runner.utils',
    'worldengine.utils.multithreading.process_utils',
    'worldengine.components.agents.planner.outside_planner',
    'worldengine.manager.scenario_manager',
    'worldengine.manager.map_manager',
    'worldengine.manager.data_manager',
    'worldengine.manager.agent_manager',
    'worldengine.manager.metric_manager',
    'worldengine.manager.dense_reward_manager',
    'worldengine.runner.builders.worker_pool_builder',
    'replay_pose',
    'evaluation_horizon',
    'collision_report',
    'startup_timing',
)


def _preload_frameworks(entry):
    # Preload only fork-CUDA-safe CPU modules; never load mtgs/gsplat/CUDA before fork.
    previous_timing_dir = os.environ.pop('ADAGENT_STARTUP_TIMING_DIR', None)
    try:
        if (entry.parent / 'builders').is_dir():
            for mod_name in _SAFE_SIMENGINE_PRELOAD_MODULES:
                importlib.import_module(mod_name)
        else:
            spec = importlib.util.spec_from_file_location('_adagent_prewarm_native_sim', str(entry))
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        torch = sys.modules.get('torch')
        if torch is not None and torch.cuda.is_initialized():
            raise RuntimeError('CUDA must not be initialized before simulator prewarm fork')
        for unsafe_mod in ('worldengine.render.base_renderer', 'worldengine.render.mtgs.mtgs', 'gsplat'):
            if unsafe_mod in sys.modules:
                raise RuntimeError('Fork-unsafe CUDA module imported during simulator prewarm: ' + unsafe_mod)
    finally:
        if previous_timing_dir is not None:
            os.environ['ADAGENT_STARTUP_TIMING_DIR'] = previous_timing_dir


def _run_in_child(argv, cwd, environment, r_fd, w_fd, server_fd, client_fd):
    try:
        os.close(server_fd)
    except OSError:
        pass
    try:
        os.close(client_fd)
    except OSError:
        pass
    try:
        os.close(r_fd)
    except OSError:
        pass
    os.dup2(w_fd, 1)
    os.dup2(w_fd, 2)
    if w_fd > 2:
        os.close(w_fd)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    merged_env = _environment(os.environ)
    merged_env.update(_environment(environment or {}))
    os.environ.clear()
    os.environ.update(merged_env)
    if cwd:
        os.chdir(cwd)
    adapter_dir = str(Path(argv[0]).resolve().parent)
    if adapter_dir not in sys.path:
        sys.path.insert(0, adapter_dir)
    if os.environ.get('ADAGENT_STARTUP_TIMING_DIR'):
        import startup_timing
        startup_timing._TIMINGS.clear()
        startup_timing.get_timing('simulator').mark('framework_cache_reused')
    sys.argv = list(argv)
    code = 0
    try:
        runpy.run_path(str(argv[0]), run_name='__main__')
    except SystemExit as exit_err:
        if isinstance(exit_err.code, int):
            code = exit_err.code
        elif exit_err.code is not None:
            print(exit_err.code, file=sys.stderr)
            code = 1
    except BaseException:
        traceback.print_exc()
        code = 1
    finally:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except BaseException:
            pass
    os._exit(code)


def _fork_and_supervise(connection, server, entry, command):
    argv = command.get('argv') or []
    if len(argv) < 2 or Path(argv[1]).resolve() != entry:
        raise ValueError('Simulator prewarm job must target the configured native simulation entry')
    sys.stdout.flush()
    sys.stderr.flush()
    r_fd, w_fd = os.pipe()
    child_pid = os.fork()
    if child_pid == 0:
        _run_in_child(
            argv,
            command.get('cwd'),
            command.get('environment', {}),
            r_fd,
            w_fd,
            server.fileno(),
            connection.fileno(),
        )
        os._exit(1)

    os.close(w_fd)
    os.set_blocking(r_fd, False)
    _send(connection, dict(status='accepted', pid=child_pid, parent_pid=os.getpid()))
    decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
    cancelled = False
    kill_deadline = None
    reaped_status = None
    pipe_open = True
    try:
        while True:
            read_fds = [r_fd] if pipe_open else []
            if not cancelled:
                read_fds.append(connection)
            readable, _, _ = select.select(read_fds, [], [], 0.05)
            if pipe_open and r_fd in readable:
                try:
                    raw = os.read(r_fd, 16384)
                except BlockingIOError:
                    raw = None
                except OSError:
                    raw = b''
                if raw == b'':
                    pipe_open = False
                    tail = decoder.decode(b'', final=True)
                    if tail and not cancelled:
                        try:
                            _send(connection, dict(status='output', chunk=tail))
                        except OSError:
                            cancelled = True
                elif raw:
                    text = decoder.decode(raw, final=False)
                    if text and not cancelled:
                        try:
                            _send(connection, dict(status='output', chunk=text))
                        except OSError:
                            cancelled = True
            if not cancelled and connection in readable:
                try:
                    peek = connection.recv(1, socket.MSG_PEEK)
                except OSError:
                    peek = b''
                if not peek:
                    cancelled = True
                    try:
                        os.kill(child_pid, signal.SIGTERM)
                    except OSError:
                        pass
                    kill_deadline = time.monotonic() + 5.0
            if cancelled and kill_deadline is not None and time.monotonic() >= kill_deadline:
                try:
                    os.kill(child_pid, signal.SIGKILL)
                except OSError:
                    pass
                kill_deadline = None
            if reaped_status is None:
                waited_pid, waited_status = os.waitpid(child_pid, os.WNOHANG)
                if waited_pid == child_pid:
                    reaped_status = waited_status
            if reaped_status is not None and (not pipe_open or cancelled):
                break
        rc = (
            os.WEXITSTATUS(reaped_status)
            if os.WIFEXITED(reaped_status)
            else (-os.WTERMSIG(reaped_status) if os.WIFSIGNALED(reaped_status) else 1)
        )
        return child_pid, rc, cancelled
    finally:
        try:
            os.close(r_fd)
        except OSError:
            pass
        if reaped_status is None:
            try:
                os.kill(child_pid, signal.SIGKILL)
            except OSError:
                pass
            try:
                os.waitpid(child_pid, 0)
            except OSError:
                pass


def serve(entry, folder, idle_seconds=None):
    if idle_seconds is None:
        idle_seconds = int(os.environ.get('ADAGENT_SIM_PREWARM_IDLE_SECONDS', '3600'))
    folder = Path(folder)
    entry = Path(entry).resolve()
    socket_path = folder / 'worker.sock'
    for _ in range(100):
        state = _read(folder / 'state.json')
        if state.get('pid') == os.getpid():
            break
        time.sleep(0.01)
    started = time.perf_counter()
    try:
        _preload_frameworks(entry)
        state.update(
            status='ready',
            framework_import_seconds=round(time.perf_counter() - started, 3),
            ready_at=time.time(),
            completed_jobs=0,
        )
        socket_path.unlink(missing_ok=True)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
            server.bind(str(socket_path))
            os.chmod(str(socket_path), 0o600)
            server.listen(4)
            server.settimeout(idle_seconds)
            _write(folder / 'state.json', state)
            while True:
                try:
                    connection, _ = server.accept()
                except socket.timeout:
                    break
                with connection:
                    command = _receive(connection)
                    if command.get('op') == 'status':
                        _send(connection, state)
                        continue
                    if command.get('op') == 'shutdown':
                        _send(connection, dict(status='stopped'))
                        break
                    if command.get('op') != 'run':
                        raise ValueError('Unknown simulator prewarm operation')
                    state.update(status='busy', job_started_at=time.time())
                    _write(folder / 'state.json', state)
                    try:
                        child_pid, rc, cancelled = _fork_and_supervise(connection, server, entry, command)
                    finally:
                        state['status'] = 'ready'
                        state.pop('job_started_at', None)
                    if rc == 0:
                        state['completed_jobs'] = state.get('completed_jobs', 0) + 1
                    _write(folder / 'state.json', state)
                    if not cancelled:
                        try:
                            _send(
                                connection,
                                dict(
                                    status='completed' if rc == 0 else 'failed',
                                    pid=child_pid,
                                    parent_pid=os.getpid(),
                                    returncode=rc,
                                    completed_jobs=state['completed_jobs'],
                                ),
                            )
                        except OSError:
                            pass
        state['status'] = 'stopped'
    except BaseException as error:
        state.update(status='failed', error_type=type(error).__name__)
        raise
    finally:
        _write(folder / 'state.json', state)
        socket_path.unlink(missing_ok=True)


def run_client(socket_path, original, ready_timeout=600):
    socket_path = Path(socket_path)
    state_path = socket_path.parent / 'state.json'
    deadline = time.monotonic() + ready_timeout
    while True:
        state = _read(state_path)
        if not _alive(state) or state.get('status') in ('failed', 'stopped'):
            os.execv(original[0], original)
        if socket_path.exists():
            break
        if time.monotonic() >= deadline:
            raise TimeoutError('Simulator framework prewarm did not become ready')
        time.sleep(0.1)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.connect(str(socket_path))
        _send(connection, dict(op='run', argv=original[1:], cwd=os.getcwd(), environment=_environment(os.environ)))
        reader = connection.makefile('r', encoding='utf-8', errors='replace')
        accepted_line = reader.readline()
        if not accepted_line:
            raise EOFError('Simulator prewarm connection closed before acceptance')
        accepted = json.loads(accepted_line)
        if accepted.get('status') != 'accepted':
            raise RuntimeError('Simulator prewarm job was not accepted')
        while True:
            line = reader.readline()
            if not line:
                raise EOFError('Simulator prewarm connection closed during job execution')
            msg = json.loads(line)
            status = msg.get('status')
            if status == 'output':
                chunk = msg.get('chunk', '')
                if chunk:
                    sys.stdout.write(chunk)
                    sys.stdout.flush()
            elif status == 'completed':
                return
            elif status == 'failed':
                raise RuntimeError('Prewarmed native simulator failed: returncode=' + str(msg.get('returncode')))
            else:
                raise RuntimeError('Unexpected simulator prewarm status: ' + str(status))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='operation', required=True)
    worker = sub.add_parser('serve')
    worker.add_argument('--entry', required=True)
    worker.add_argument('--folder', required=True)
    client = sub.add_parser('client')
    client.add_argument('--socket', required=True)
    client.add_argument('--ready-timeout', type=float, default=600)
    client.add_argument('original', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.operation == 'serve':
        serve(args.entry, args.folder)
    else:
        run_client(args.socket, args.original[1:] if args.original[:1] == ['--'] else args.original, args.ready_timeout)


if __name__ == '__main__':
    main()

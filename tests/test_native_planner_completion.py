from collections import deque
from importlib.util import module_from_spec, spec_from_file_location
import logging
from pathlib import Path

import pytest

MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "mcp_servers/worldengine/core/projects/AlgEngine/closed_loop/monitor.py"
)
spec = spec_from_file_location("native_monitor", MODULE_PATH)
monitor_module = module_from_spec(spec)
spec.loader.exec_module(monitor_module)


def make_monitor(tmp_path):
    monitor = monitor_module.AsyncFileMonitor.__new__(monitor_module.AsyncFileMonitor)
    monitor.stop_file_path = str(tmp_path / "simulation_completed.flag")
    monitor.file_history = deque(["frame0", "frame1"], maxlen=2)
    monitor.max_history = 2
    monitor.logger = logging.getLogger(__name__)
    return monitor


def test_planner_observes_completion_while_waiting_for_dense_rewards(tmp_path, monkeypatch):
    monitor = make_monitor(tmp_path)
    monkeypatch.setattr(monitor, "_reinitialize_queue", lambda **kwargs: False)
    monkeypatch.setattr(monitor, "get_current_queue", lambda: [])
    monkeypatch.setattr(monitor_module.time, "sleep", lambda _: Path(monitor.stop_file_path).touch())

    assert monitor.next_inference_queue() == (None, False)


def test_planner_handles_completion_during_next_scene_initialization(tmp_path, monkeypatch):
    monitor = make_monitor(tmp_path)
    monkeypatch.setattr(monitor, "get_current_queue", lambda: [])
    monkeypatch.setattr(monitor_module.time, "sleep", lambda _: None)

    def reinitialize(*, force_reinitialize=False):
        if force_reinitialize:
            monitor.file_history.clear()
            Path(monitor.stop_file_path).touch()
        return False

    monkeypatch.setattr(monitor, "_reinitialize_queue", reinitialize)
    assert monitor.next_inference_queue() == (None, False)


def test_planner_does_not_treat_an_uninitialized_queue_as_completion(tmp_path, monkeypatch):
    monitor = make_monitor(tmp_path)
    monkeypatch.setattr(monitor, "_reinitialize_queue", lambda **kwargs: False)
    monkeypatch.setattr(monitor, "get_current_queue", lambda: [])
    monkeypatch.setattr(monitor_module.time, "sleep", lambda _: None)

    with pytest.raises(RuntimeError, match="could not initialize"):
        monitor.next_inference_queue()


def test_planner_uses_the_next_frame_or_new_scene(tmp_path, monkeypatch):
    monitor = make_monitor(tmp_path)
    monkeypatch.setattr(monitor, "_reinitialize_queue", lambda **kwargs: False)
    monkeypatch.setattr(monitor, "get_current_queue", lambda: ["frame1", "frame2"])
    assert monitor.next_inference_queue() == (["frame1", "frame2"], False)
    monkeypatch.setattr(monitor, "_reinitialize_queue", lambda **kwargs: True)
    assert monitor.next_inference_queue() == (["frame0", "frame1"], True)

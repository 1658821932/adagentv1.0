from memory.scene_memory import SceneMemory, is_scene_memory_enabled
from memory.strategy_memory import StrategyMemory, is_strategy_memory_enabled, is_dual_signal_enabled, EVENT_SLOTS


def test_memory_defaults_and_isolation(tmp_path, monkeypatch):
    monkeypatch.setenv('ADAGENT_MEMORY_STORE_DIR', str(tmp_path))
    assert SceneMemory().store_dir == StrategyMemory().store_dir == tmp_path
    for key, check in [('SCENE', is_scene_memory_enabled), ('STRATEGY', is_strategy_memory_enabled), ('DUAL_SIGNAL', is_dual_signal_enabled)]:
        monkeypatch.delenv('ADAGENT_MEMORY_' + key, raising=False)
        assert check()
        monkeypatch.setenv('ADAGENT_MEMORY_' + key, '0')
        assert not check()


def test_no_empty_query_and_replay(tmp_path):
    m1, m2 = SceneMemory(tmp_path), StrategyMemory(tmp_path)
    ev = {k: 'straight' for k in EVENT_SLOTS}
    args = dict(src_token='aaa', base_token='bbb', exec_success=True, failure_driver='collision')
    m1.record_exec(**args)
    m2.record_strategy_attempt(**args, strategy='change', event=ev, insight='test')
    assert m2.retrieve_matches('collision', query_event=ev)[0]
    for text in ('', '  '):
        assert m2.retrieve_matches('collision', query_text=text) == ([], [])
    csv = tmp_path / 'eval.csv'
    csv.write_text('token,score\naaa,0.75\n')
    for m in (m1, m2):
        for r in ('r1', 'r1', 'r2'):
            m.backfill_eval(eval_csv=csv, pairs=[('aaa','bbb')]*2, round_id=r)
        assert [e['round_id'] for e in m.load_events() if e['event_type']=='train_backfill'] == ['r1','r2']


def test_format_tool_result_preserves_tool03_scene_memory_and_top_candidates():
    import json
    from agent.context import format_tool_result

    envelope = {
        "status": "success",
        "tool": "video_retriever",
        "result": {
            "mode": "local_hit_reranked",
            "match_score": 0.86,
            "scene_ref": {"scene_id": "log-aaa", "scene_token": "aaa"},
            "scene_memory": {"status": "known_base_scene", "scene_facts": {"ego_v0_mps": 10.5}},
            "top_candidates": [
                {"rank": 1, "scene_token": "aaa", "relevance_score": 0.86, "scene_memory": {"status": "known_base_scene", "scene_facts": {"ego_v0_mps": 10.5}}},
                {"rank": 2, "scene_token": "bbb", "relevance_score": 0.81, "scene_memory": {"status": "known_base_scene", "scene_facts": {"ego_v0_mps": 2.4}}},
            ],
        },
    }
    formatted = json.loads(format_tool_result("video_retriever", envelope, result_ref="/tmp/t03.json"))
    assert formatted["result"]["scene_memory"]["scene_facts"]["ego_v0_mps"] == 10.5
    assert len(formatted["result"]["top_candidates"]) == 2
    assert formatted["result"]["top_candidates"][1]["scene_token"] == "bbb"
    assert formatted["result"]["top_candidates"][1]["scene_memory"]["scene_facts"]["ego_v0_mps"] == 2.4

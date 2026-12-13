"""Main Agent can start both branches and must collect them before finishing."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

from agent.config import AgentConfig
from agent.main import Agent
from tools.tool01_failure_analyzer.mock import run as analyze


def test_main_collects_both_background_jobs_and_rejects_premature_finish(tmp_path,monkeypatch):
    def call(tool,control):
        return dict(action='call_tool',tool_name=tool,arguments={'_execution':control},reason='offline')
    decisions=[call('failure_analyzer',{'background':True}),call('policy_runner',{'background':True}),
        call('failure_analyzer',{'job_id':'policy'}),
        dict(action='finish',reason='too early'),
        call('failure_analyzer',{'job_id':'expert','background':False}),
        call('policy_runner',{'job_id':'policy','background':False}),dict(action='finish',reason='both collected')]
    observations=[]
    def decide_turn(session, *, step, completion_target):
        assert completion_target == "analysis"
        observations.append(set(agent.state.background_jobs))
        return decisions.pop(0), None, f"call_{step}"
    fake=SimpleNamespace(decide_turn=decide_turn,llm_client=SimpleNamespace(model='offline',base_url='offline'))
    monkeypatch.setattr('agent.main.Orchestrator',lambda **kw:fake)
    monkeypatch.setattr('agent.main.prewarm.start',lambda:None)
    agent=Agent(replace(AgentConfig.load(),logs_root=tmp_path,max_steps=7))
    started=set()
    def execute(tool,args):
        key='expert' if tool=='failure_analyzer' else 'policy'
        if args['_execution'].get('background'):
            assert key not in started
            started.add(key)
            return dict(status='running',tool=tool,job={'job_id':key})
        assert started=={'expert','policy'}
        if args['_execution'].get('job_id') != key:
            return dict(status='error', tool=tool, error=dict(type='execution_error', message='Job belongs to another tool'))
        result = analyze({"token": "fixture"}) if tool == "failure_analyzer" else {
            "status": "success", "tool": tool, "result": {"completed": True},
        }
        return dict(result, job={"job_id": key})
    agent.executor.execute=Mock(side_effect=execute)
    agent.executor.query=Mock(side_effect=AssertionError('Background startup must not block'))
    result=agent.run('Generate the paired policy and expert response',max_steps=7,completion_target='analysis')
    assert result['status']=='finished' and result['background_jobs']=={}
    assert observations[2]=={'expert','policy'}
    assert observations[3]=={'expert','policy'}
    assert agent.executor.execute.call_count==5

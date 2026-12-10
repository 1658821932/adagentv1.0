"""Tool 02 purpose, invocation context and workflow handoff; fields come from Schema."""
from tools.llm_runtime import make_description
from .schemas import Input, Output

DESCRIPTION = make_description(
    name="scene_instance_generator",
    description="纯程序校验并落盘主 Agent 看完 Tool 01 图片与参数后凝练出的三块核心内容：失败相关信息、最小失败剧本、以及服务 Tool 03 的三个检索候选（0 子模型调用）。",
    when_to_use="主 Agent 看完 failure_analyzer 的动态源 BEV、八相机拼图与运动学参数后，提交失败流程、最小剧本与三个检索候选。",
    input_model=Input,
    output_model=Output,
    handoff={
        "input": "传入 failure_analysis（Tool 01 result_ref），并填写 failure_process、failure_driver、minimal_script 与 3 个 candidates。",
        "output": "选定候选将其 retrieval_query 原样传给 video_retriever.requirement 并携带同一 candidate_id。",
    },
    rules=[
        "主 Agent 必须依据亲眼看到的 Tool 01 BEV、八相机拼图与参数填写 failure_process、failure_driver 和 minimal_script。",
        "retrieval_query 为 6–48 字精简检索词，只含必要天气/光照、最小道路形态、自车方向与所需空位，禁用编辑/冲突/他车动作词。",
        "单车/非车失败时所有候选的 interaction_intent 和 vehicle_class 必须为 null；他车失败时只需写一句高层 interaction_intent，不提前写死编辑细节。",
    ],
)

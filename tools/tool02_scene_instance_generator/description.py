"""Tool 02 purpose, invocation context and workflow handoff; fields come from Schema."""
from tools.llm_runtime import make_description
from .schemas import Input, Output

DESCRIPTION = make_description(
    name="scene_instance_generator",
    description="纯程序校验并落盘主 Agent 亲看 Tool 01 双图后产出的最小失败剧本与三个差异化检索候选（0 子模型调用），自动补齐实测车辆尺寸并透传上游运动学与源 BEV。",
    when_to_use="主 Agent 看完 failure_analyzer 的 BEV 与八相机拼图后，提交最小失败剧本与三个检索候选。",
    input_model=Input,
    output_model=Output,
    handoff={
        "input": "传入 failure_analysis（Tool 01 result_ref），并由主 Agent 直接填写 failure_driver、map_context、target_scene 与 3 个 candidates。",
        "output": "选定候选将其 retrieval_query 原样传给 video_retriever.requirement 并携带同一 candidate_id；检索后将完整 tool02 与 tool03 结果传给 edit_planner。",
    },
    rules=[
        "主 Agent 必须依据亲眼看到的 Tool 01 BEV 与八相机拼图填写 failure_driver、map_context 和 target_scene。",
        "他车导致失败时 cand_1 必须优先采用新增车辆（asset_requirement 非空）；单车/非车失败时所有候选的 attack_edit_strategy 和 asset_requirement 必须为 null。",
        "retrieval_query 为 6–48 字精简检索词，只含环境、最小道路形态、自车方向与所需空位，禁用编辑/冲突/他车动作词。",
    ],
)

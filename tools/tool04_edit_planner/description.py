"""Tool 04 purpose, invocation context and workflow handoff; fields come from Schema."""
from tools.llm_runtime import make_description
from .schemas import Input, Output

DESCRIPTION = make_description(
    name="edit_planner",
    description="纯程序渲染检索底场景 BEV、计算速度对齐，并对主 Agent 提交的规划执行车道方向与 3DGS 路面高程硬校验、打包 Tool 05 的 attack_input（0 子模型调用）。",
    when_to_use="在 video_retriever 返回底场景后：首次不传 plan_decision 获取双 BEV 供主 Agent 视觉规划；看完双图后传入 plan_decision 完成几何硬校验并打包 attack_input。",
    input_model=Input,
    output_model=Output,
    handoff={
        "input": "scenario_result 传 Tool 02 result_ref，retrieval_result 传 Tool 03 result_ref，带同一 candidate_id；首次省略 plan_decision 取双图，二次传入 plan_decision 做硬校验。",
        "output": "suitability=ready 时将 attack_input 原样传给 attack_vehicle_editor；几何不通过时会返回标注 S1/S2/S3 的叠加图供主 Agent 修正坐标。",
    },
    rules=[
        "Tool 04 为纯程序校验与出图，不调用任何子模型。",
        "主 Agent 必须先看齐 source_failure_bev 与 retrieved_base_bev 双图再提交 plan_decision。",
        "几何校验不通过时，查看返回的叠加图修正 start_xy 坐标或换底场景。",
    ],
)

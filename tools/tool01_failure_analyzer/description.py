"""Tool 01 purpose and invocation guidance; field contracts come from Schema."""
from tools.llm_runtime import make_description
from .schemas import Input, Output

DESCRIPTION = make_description(
    name="failure_analyzer",
    description="纯程序提取单个闭环仿真失败场景的官方指标、物理运动学，并导出原失败高清 BEV 与违规前八相机拼图（0 模型调用），供主 Agent 亲自看图诊断。",
    when_to_use="分析已有 WorldEngine 闭环仿真中的单个失败场景，获取数值与双图证据。",
    input_model=Input,
    output_model=Output,
    handoff={
        "input": "同时提供 simulation 和 token：前者选择仿真批次，后者选择其中场景。",
        "output": "返回 violation_step、bev_image、camera_grid_image、failure（outcome / nearby_tracks）、kinematics 和 environment；主 Agent 看完双图后直接调用 scene_instance_generator (Tool 02)。",
    },
    rules=[
        "token 使用仿真场景 ID（短 ID 或完整 ID），不使用视频检索 scene_ref。",
        "必须指定 simulation（'<experiment>/<batch>'、唯一批次名或归档绝对路径）。",
        "Tool 01 为纯程序取证，不调用任何模型；缺图或数据异常会直接报错。",
    ],
)

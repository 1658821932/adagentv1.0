"""Tool 04 purpose, invocation context and workflow handoff; fields come from Schema."""
from tools.llm_runtime import make_description
from .schemas import Input, Output

DESCRIPTION = make_description(
    name="edit_planner",
    description="纯程序渲染检索底场景的纯静态自车朝上（Ego-Up）BEV（t=0 自车 E0 位姿、亮青色有向车道线、淡绿 3DGS 路面覆盖区与初始周边车辆），并统计可删动态车数量（deletable_nearby_count）与静态不可删车数量（static_non_deletable_count），供主 Agent 做粗判可行性。",
    when_to_use="在 video_retriever (Tool 03) 返回底场景后调用 1 次，获取原失败 BEV 与底场景静态 BEV 双图（均自车朝上），粗判道路拓扑、3DGS 覆盖与速度带是否满足基础条件。",
    input_model=Input,
    output_model=Output,
    handoff={
        "input": "传入 scenario_result（Tool 02 result_ref）、candidate_id 与 retrieval_result（Tool 03 result_ref）。",
        "output": "看完双图做粗判：1) 路形拓扑大类是否符合（直道 vs 弯道/路口转弯；左右转镜像等效）；2) 所需车道是否存在且在淡绿 3DGS 覆盖区内；3) 速度带是否接近（差值 <= 4 m/s）；4) 不要因动态背景车挡路（deletable_nearby_count > 0）而拒掉好底图，Tool 05 可 2 秒零拷贝删车清障。粗判通过后直接调 attack_vehicle_editor (Tool 05)，传入本输出路径作为 attack_input_ref 并填写 autonomous_goal。",
    },
    rules=[
        "Tool 04 固定只调用 1 次，只做纯客观静态检查与可删车辆统计，不替 Tool 05 写死具体编辑细节。",
        "所有 BEV 统一自车朝上（+y 为自车前方，-x 为自车左侧，+x 为自车右侧）。",
        "动态车挡路可交给 Tool 05 删除，只有路形拓扑、3DGS 覆盖、速度带或静态烘培车导致本质不可行时才换底场景。",
    ],
)

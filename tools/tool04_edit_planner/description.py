"""Tool 04 purpose, invocation context and workflow handoff; fields come from Schema."""
from tools.llm_runtime import make_description
from .schemas import Input, Output

DESCRIPTION = make_description(
    name="edit_planner",
    description="纯程序渲染检索底场景的纯静态 BEV（t=0 自车 E0 位姿、亮青色有向车道线、淡绿 3DGS 路面覆盖区与初始周边车辆，不画人类未来轨迹），并打包纯客观上下文供 Tool 05 使用（固定 1 次调用，0 子模型、0 规则补丁）。",
    when_to_use="在 video_retriever (Tool 03) 返回底场景后调用 1 次，获取动态源失败 BEV 与静态底场景 BEV 双图，由主 Agent 视觉核对路形与车道配置是否支持复现原失败。",
    input_model=Input,
    output_model=Output,
    handoff={
        "input": "传入 scenario_result（Tool 02 result_ref）、candidate_id 与 retrieval_result（Tool 03 result_ref）。",
        "output": "看完双图后先做路形与车道还原度把关：1) 路形大类是否符合（需要直道还是弯道/路口转弯；左转与右转镜像等效，不卡死左右方向）；2) 所需车道是否存在且在淡绿 3DGS 覆盖区内（是否需要相邻同向车道、对向车道或横向交叉车道）；3) 交互区域是否留有足够空间、能自然复现原致错对象（无车压路沿 vs 有车交互）。任一关键结构不匹配时宁可调 video_retriever 换底场景或切候选，绝不硬凑；确认匹配后直接调 attack_vehicle_editor (Tool 05)，传入本输出路径作为 attack_input_ref，并对称填写 edit_ego（可选 ego_zone + ego_instruction / 速度或轨迹）与 add_attack_vehicle（attack_zone + attack_maneuver + attack_instruction）。",
    },
    rules=[
        "Tool 04 固定只调用 1 次，只输出纯客观静态图与路径包，不替主 Agent 做编辑决策。",
        "先验路形大类（直道 vs 弯道/转弯）与所需车道（相邻/对向/横穿）及 3DGS 覆盖，不匹配直接换底场景，不硬凑；左转与右转视为等效转弯，不必死抠左右。",
        "ego_zone 与 attack_zone 只需在图 2 的 5m 网格上大致圈出区域 [x_east, y_north] 与半径（如 5-8m），不做硬规则打回。",
        "静态底场景 BEV 不含人类未来轨迹；动态自车轨迹由 Tool 05 使用当前待测策略闭环生成。",
    ],
)

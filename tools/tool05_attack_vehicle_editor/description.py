"""Tool 05 purpose, invocation context and workflow handoff; fields come from Schema."""
from tools.llm_runtime import make_description
from .schemas import Input, Output

DESCRIPTION = make_description(
    name="attack_vehicle_editor",
    description="统一自主场景编辑器：推荐传入 attack_input_ref + autonomous_goal，由内部四工具编排器按需自由组合 delete_vehicles（零拷贝删动态车）、edit_ego（精确 3D 重投影改自车）、add_attack_vehicle（内置自动轻量预仿真刷新自车轨迹）与 verify_attack（独立闭环验证），直至复现目标失败。同时兼容底层原子开关调用。",
    when_to_use="Tool 04 (edit_planner) 粗判通过后直接调用，传入 attack_input_ref（Tool 04 output.json）与 autonomous_goal（清晰描述目标失败机制、自车状态与交互需求）。",
    input_model=Input,
    output_model=Output,
    handoff={
        "input": "推荐只传 attack_input_ref + autonomous_goal（无需主 Agent 手动预跑 base_scene_ref 闭环或写死删车/自车/攻击车顺序）。",
        "output": "Tool 05 返回经内部 verify_attack 确认后的编辑场景结果后，交给 policy_runner (Tool 06, with_dense_reward_manager=true) 导出正式 RLFT 训练包并做最终验收。",
    },
    rules=[
        "优先使用 autonomous_goal 模式，把删车清障、改自车、加攻击车及闭环验证交给 Tool 05 内部自由协同。",
        "delete_vehicles 仅删除 deletable=true 的动态刚体车（零残影），绝不删静态烘培车。",
        "三个编辑工具支持任意顺序无损叠加（例如加完攻击车验证未撞上后，可直接补调 edit_ego 保留攻击车再验证）。",
        "若添加了攻击车，add_attack_vehicle 内部会自动先轻量仿真刷新自车轨迹，且收尾必经 verify_attack 验证。",
    ],
)

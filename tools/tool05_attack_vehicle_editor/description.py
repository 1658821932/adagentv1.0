"""Tool 05 purpose, invocation context and workflow handoff; fields come from Schema."""
from tools.llm_runtime import make_description
from .schemas import Input, Output

DESCRIPTION = make_description(
    name="attack_vehicle_editor",
    description="纯粹的原子场景编辑工具（全链路唯一内置 SubAgent 搜索的工具）：支持 edit_ego（修改自车 0-1.5s 速度或起终点位姿）与 add_attack_vehicle（在当前待测策略真实闭环自车轨迹上搜索并新增攻击车），不内置黑盒仿真，把每步反馈与自纠错权完整交还主 Agent。",
    when_to_use="1) 只改自车或先改自车：看完 Tool 04 静态 BEV 后直接调 edit_ego=true；2) 新增攻击车：先用 Tool 06 跑一次当前策略闭环拿到真实自车闭环 BEV 与 ego_sim_frames_path，主 Agent 看完闭环 BEV 确认无偏差后，再带 ego_reference_frames_path 与 attack_zone 调 add_attack_vehicle=true。",
    input_model=Input,
    output_model=Output,
    handoff={
        "input": "传入 Tool 04 的 output.json 作为 attack_input_ref，按需设置 edit_ego 或 add_attack_vehicle；add_attack_vehicle=true 时必须传入前一步 Tool 06 返回的 ego_reference_frames_path。",
        "output": "completed 时将 simulation_input 交给 policy_runner (Tool 06) 跑闭环并看回放 BEV 做决策/自纠错；unable_to_complete 时按返回原因调整参数或换底场景。",
    },
    rules=[
        "Tool 05 不偷偷跑闭环仿真；所有闭环仿真由主 Agent 显式调 Tool 06 完成并亲眼看回放 BEV 自纠错。",
        "只有新增攻击车（add_attack_vehicle=true）之前才必须先用 Tool 06 跑当前策略闭环拿到 ego_reference_frames_path；单车改自车直接 edit_ego=true 后进 Tool 06 评测。",
        "自车与攻击车采用统一范式：主 Agent 只需给粗略范围圈（ego_zone / attack_zone）+ 高层意图（ego_instruction / attack_instruction），Tool 05 内部 SubAgent 自由搜索位姿与轨迹并通过物理硬校验（不强制锁死车道中心线，支持靠右起步汇入中间、换道、偏置等动作）；只沿原车道调速则仅传 ego_target_speed_mps。",
        "不提供 edit_existing。",
    ],
)

"""Tool 04 purpose and invocation guidance; field contracts come from Schema."""
from tools.llm_runtime import make_description
from .schemas import Input, Output

DESCRIPTION = make_description(
    name="edit_planner",
    description="多模态多分支对抗场景规划器（Tool04 v2）：结合自车朝上分色 BEV（标注可编辑既有车 V1..Vn 与高程/隔离带校验加车锚点 A1..An）及前视视频 CAM_F0 三联关键帧投影，支持失败复刻（imitate）与自主极端场景挖掘（corner_case）双模式，单次输出 1~3 个异构编辑分支（branches）及可直接交给工具⑤的确定性 attack_input。",
    when_to_use="在 video_retriever 绑定真实底场景后、进入 attack_vehicle_editor 之前，评估底场景并生成 1~3 个可直接并行执行的异构编辑分支（或自主挖掘高危 Corner Case 分支）。",
    input_model=Input,
    output_model=Output,
    handoff={
        "input": "imitate 模式直传 failure_analysis（工具① result_ref）与 retrieval_result（工具③ result_ref），可设 operation='auto_multi' 混合输出 edit_existing + add_vehicle 分支；corner_case 模式只需传 mode='corner_case' 与 retrieval_result 即可自主出题。",
        "output": "suitability=ready 时，branches 包含 1~3 个带独立 attack_input 的排序分支（供类 MCTS 多进程专一工具⑤并行消费），同时顶层 attack_input 自动映射至最高优先级分支 B1 保持向后兼容。",
    },
    rules=[
        "3DGS 高斯点云围绕真实底场景采集轨迹重建，图 2 采用自车朝上（Ego-Up）视角与 CAM_F0 前视视频左右 100% 对齐，并融合 3DGS 高程覆盖与物理隔离带校验。",
        "离散锚点 A1..An 在调 VLM 前已 100% 通过 road_height_map 四角高程与 t=0 碰撞预检，零自检重问；同时在 spatial_hint 中附带沿车道 ±8m 软搜索带供工具⑤精细微调。",
        "CAM_F0 2D 投影框（V1..Vn 与 A1..An）用于实拍核查逆光、施工围挡/封路路障与遮挡盲区；ready 时双车默认 prepare_ego_history=false，constraints 施加 no_ego_contact_until_s=3.0。",
    ],
)

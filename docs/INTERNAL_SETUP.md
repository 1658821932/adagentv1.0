# AdAgent 内部集群部署指南

从 GitHub (`1658821932/adagentv1.0`, `main`) 拉取代码后，在挂载了 `/inspire/hdd3` 的集群机器上按以下 5 步即可运行全部 8 工具闭环及 288 评测。

## 1. 拉取代码与配置密钥

```bash
git clone ssh://git@ssh.github.com:443/1658821932/adagentv1.0.git adagent
cd adagent
# 内部集群直接复制现成密钥文件（含全部多模型 Key 与 OSS 凭证）
cp /inspire/hdd3/project/intelligent-driving-agent/public/workspace/ghc/adagent/.env .env
```

如需手动填写（`configs/api.json` 只写环境变量名，无需改动），`.env` 需包含：
- 模型接口 Key：`QWEN_FLASH_API_KEY`、`DEEPSEEK_FLASH_API_KEY`、`MIMO_PRO_API_KEY`、`GLM_FLASH_API_KEY`、`KIMI_K31_PRO_API_KEY`
- 视频检索与重排序：`DASHSCOPE_API_KEY`、`OSS_ACCESS_KEY_ID`、`OSS_ACCESS_KEY_SECRET`、`OSS_SECURITY_TOKEN`

## 2. 挂载 6 套环境

```bash
SRC=/inspire/hdd3/project/intelligent-driving-agent/public/workspace/ghc/adagent/environments
mkdir -p environments
for name in agent video_retriever algengine simengine scene_editing scene_render; do
  ln -s "$SRC/$name" "environments/$name"
done
```

> 若克隆到了新路径，将 `mcp_servers/scene_editing/adapter/settings.json` 中的 `/inspire/hdd3/.../ghc/adagent` 替换为新目录路径即可。

## 3. 挂载 WorldEngine 数据、基座权重与词表

```bash
ln -s /inspire/hdd3/project/intelligent-driving-agent/public/workspace/ghc/WorldEngine/data \
      mcp_servers/worldengine/core/data
```

## 4. 挂载原始数据集与检索索引

```bash
SRC_DATA=/inspire/hdd3/project/intelligent-driving-agent/public/workspace/ghc/adagent/data
mkdir -p data
ln -s "$SRC_DATA/assets"           data/assets
ln -s "$SRC_DATA/navtest_failures" data/navtest_failures
ln -s "$SRC_DATA/navtrain_ep_per1" data/navtrain_ep_per1

mkdir -p mcp_servers/sentry_video_search/data
ln -s /inspire/hdd3/project/intelligent-driving-agent/public/workspace/ghc/adagent/mcp_servers/sentry_video_search/data/navtrain_ep_per1_multicam \
      mcp_servers/sentry_video_search/data/navtrain_ep_per1_multicam
```

## 5. 快速自检

```bash
for py in environments/agent/.venv/bin/python \
          environments/video_retriever/.venv/bin/python \
          environments/algengine/bin/python \
          environments/simengine/bin/python \
          environments/scene_editing/bin/python \
          environments/scene_render/bin/python; do
  "$py" -c "import sys; print(\"OK:\", sys.executable)"
done

ls -L mcp_servers/worldengine/core/data/alg_engine/ckpts/e2e_vadv2_50pct_ep8.pth \
      mcp_servers/worldengine/core/data/alg_engine/test_8192_kmeans.npy \
      data/navtest_failures/maps \
      data/navtrain_ep_per1/all_scenarios.pkl \
      mcp_servers/sentry_video_search/data/navtrain_ep_per1_multicam >/dev/null && echo "DATA_LINKS_OK"

environments/agent/.venv/bin/python scripts/api_profile.py show
```

## 6. 启动前端控制台与测试样例

### 启动与访问方式

在项目根目录启动 Node 前端控制台（默认监听 `127.0.0.1:5173`，可通过 `HOST` / `PORT` 环境变量修改）：

```bash
# 前台启动
node frontend/server.mjs

# 或后台常驻启动
nohup env HOST=127.0.0.1 PORT=5173 node frontend/server.mjs > frontend/frontend.log 2>&1 &
```

在本地电脑通过 SSH 端口转发后打开浏览器访问：

```bash
ssh -N -L 5173:127.0.0.1:5173 -p <SSH端口> -i ~/.ssh/sii_remote root@127.0.0.1
```

然后浏览器打开 **`http://127.0.0.1:5173`** 即可：
- 点击右上角 **「示例」** 可直接浏览内置的 8 步完整闭环演示（`frontend/demo/run.json`），无需消耗模型额度。
- 点击右上角 **「配置」** 可在线切换主 Agent / 各工具的模型配置、思考强度与 `real / mock` 模式。

### 前端自动化测试

```bash
node --test frontend/*.test.mjs
```

### 对话框 / 命令行测试样例

1. **轻量验证（单步失败分析，约 20–30 秒）**：
   ```text
   分析仿真记录 e2e_vadv2_50pct_fullR_bev/navtest_failures_R_complete 中的失败场景 4abb45d9ee1a5c5c，给出失败诱因和关键证据。
   ```

2. **中链路验证（失败分析 → 需求生成 → 检索 → 编辑规划 → 场景编辑）**：
   ```text
   分析 e2e_vadv2_50pct_fullR_bev/navtest_failures_R_complete 中的失败场景 dd162898ecf351d4，生成对应场景需求、检索匹配底场景并完成编辑规划与场景编辑，先不执行后训练。
   ```

3. **完整 8 工具闭环（失败分析 → 造数 → 闭环评测 → 失败筛选 → RLFT 后训练）**：
   ```text
   针对 e2e_vadv2_50pct_fullR_bev/navtest_failures_R_complete 的失败场景 dd162898ecf351d4，走完失败分析、场景需求生成、视频检索、编辑规划、场景编辑、闭环策略评测、失败案例筛选，并用得到的失败数据做一轮 RLFT 后训练。
   ```

4. **命令行等价调用**：
   ```bash
   environments/agent/.venv/bin/python -m agent.main \
     "分析仿真记录 e2e_vadv2_50pct_fullR_bev/navtest_failures_R_complete 中的失败场景 4abb45d9ee1a5c5c，给出失败诱因和关键证据。"
   ```

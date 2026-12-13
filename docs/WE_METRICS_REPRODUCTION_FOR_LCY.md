# `public/workspace/lcy/adagent` 复现 WorldEngine Base（`e2e_vadv2_50pct_ep8.pth`）288 指标指南

## 一、复现目标（`navtest_failures` 288/288，Reactive 闭环）

| 模型 | 场景数 | PDMS | SR (%) | EP | NC | DAC | TTC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Base (e2e_vadv2_50pct_ep8.pth)`** | `288/288` | **`0.61296`** | **73.26** | **0.4697** | **0.9306** | **0.7951** | **0.8958** |

---

## 二、代码唯一必改点（1 个文件）

经与 `ghc/adagent` 逐文件比对，`lcy/adagent` 的 `AlgEngine/projects` 插件代码完全一致；复现 `Base ep8 = 0.61296` **只需改 1 个配置文件**：

- **文件**：`mcp_servers/worldengine/core/projects/AlgEngine/configs/worldengine/e2e_vadv2_50pct.py`
- **原因**：`lcy/adagent` 当前使用的是 `LoadMultiViewImageFromFilesWithDownsample(downsample_factor=2)`，与官方 `e2e_vadv2_50pct_ep8.pth` 预训练/评测使用的 `LoadMultiViewImageFromFilesInCeph + ScaleMultiViewImage3D(scale=0.5)` 存在图像缩放插值差异，会导致 PDMS 偏离官方指标。
- **改动**（`train_pipeline` 第 ~303 行和 `test_pipeline` 第 ~334 行两处都替换）：

```diff
 train_pipeline = [
-    dict(type="LoadMultiViewImageFromFilesWithDownsample", to_float32=True, img_root=img_root_train, downsample_factor=2),
+    dict(type="LoadMultiViewImageFromFilesInCeph", to_float32=True, file_client_args=file_client_args, img_root=img_root_train),
+    dict(type="ScaleMultiViewImage3D", scale=0.5),
     dict(type="PhotoMetricDistortionMultiViewImage"),
     dict(type="NormalizeMultiviewImage", **img_norm_cfg),
```

```diff
 test_pipeline = [
-    dict(type="LoadMultiViewImageFromFilesWithDownsample", to_float32=True, img_root=img_root_test, downsample_factor=2),
+    dict(type="LoadMultiViewImageFromFilesInCeph", to_float32=True, file_client_args=file_client_args, img_root=img_root_test),
+    dict(type="ScaleMultiViewImage3D", scale=0.5),
     dict(type="NormalizeMultiviewImage", **img_norm_cfg),
     dict(type="PadMultiViewImage", size_divisor=32),
```

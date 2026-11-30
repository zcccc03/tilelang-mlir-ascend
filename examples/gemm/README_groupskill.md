# GroupGEMM：BF16 / MXFP8，Ascend950PR_9579

自包含实现：[groupskill.py](groupskill.py)。同一份 TileLang kernel 生成函数按 dtype 实例化：BF16 一个 global，FP8 一个 global。每种 dtype 的编译产物使用运行时 M/N/K/G、group_axis 和 Group 元数据覆盖不同 shape 及 M/K 分组，不按测试编号分派专用 kernel。

## 当前状态

这是**实验代码快照**，不是完成全部性能验收的最佳版本。

- 当前设备计算采用 U2h runtime-owner 方案：G >= 28 时按组分配核，G < 28 时保留全28核 tile 轮转；共同矩阵/流水 body，末尾 PIPE_ALL。
- U2h BF16/FP8 设备代码已完成 Lower、原生编译和生成代码审查；该调度版本尚未完成设备正确性和完整性能验证。
- 当前 main 包含后续 host-only 改动：分块 CPU 输入/参考生成、流式校验、suite 索引检查。发布前通过 Python 语法、`--help`、BF16/FP8 × M/K 四项 CPU 参考测试，共3144个存储输出值逐项独立标量比较（含M padding）。这些检查不等于 NPU 验证。
- 较早的 U0f 候选通过了8个小规格诊断及 s00 两种精度的仿真；这些结果不转移到当前 U2h 版本。
- s02/s25 完整对比未完成；完整规格运行曾遇到 Windows 提交额度不足，FP8 的一次后续采集还存在实时/离线 trace 不一致。未宣称实卡 MFU、性能打满或全规格最优。

## 环境

以下命令复用现有 **WSL Ubuntu-22.04 + Docker 容器 zcc**，不重装或修改共享环境。当前绑定：Python3.12.14、NumPy、torch2.10 CPU、CANN9.3.0、bisheng、patchelf、msopprof simulator；无实卡/可用 TorchNPU。

代码默认使用两份已有 checkout：

- 前端：`/workspace/code/tilelang-mlir-ascend-groupgemm`，revision `09e5472dcc03b932f946e6121f73faebd7b4a300`。
- native TVM Python：`/workspace/code/tilelang-mlir-ascend-testgemm/3rdparty/tvm/python`，checkout revision 前缀 `6753fc1`。
- 模型：`Ascend950PR_9579`、28 AIC；native 目标 `dav-3510`，模拟器库在 `/usr/local/Ascend/cann/tools/simulator/dav_3510/camodel`。

`GROUPSKILL_DEPENDENCY` 可覆盖前端路径；native TVM 与 CANN 路径仍绑定上述环境。单独 pip 安装通用 TileLang 不代表具备本代码所需 Ascend 后端。CPU 只用于测试输入、参考与元数据，设备矩阵乘由 TileLang 完成。

## 运行：已有 zcc 环境

在 PowerShell 中进入 WSL：

```powershell
wsl -d Ubuntu-22.04
```

在 WSL 中，从当前开发 worktree 复制单文件到独立容器目录：

```bash
cd /mnt/d/daydayday/chargpt/groupgemm/.workspace/groupskill/repos/groupskill
RUN_ID=groupskill-$(date +%Y%m%d-%H%M%S)
docker exec zcc mkdir -p /workspace/projects/$RUN_ID
docker cp examples/gemm/groupskill.py zcc:/workspace/projects/$RUN_ID/groupskill.py
docker exec -it -w /workspace/projects/$RUN_ID zcc bash
```

也可从本 fork 的 `groupskill` 分支 checkout 根目录执行上述复制操作。接下来在**容器内**执行：

```bash
source /usr/local/Ascend/cann/set_env.sh
export GROUPSKILL_DEPENDENCY=/workspace/code/tilelang-mlir-ascend-groupgemm
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python groupskill.py --help

# 仅编译：两种 dtype 各一个编译产物，不启动模型。
python groupskill.py --compile-only --dtype both --output "$PWD/build"

# 小规格 M 分组：复用上述产物，自带独立参考与全存储输出/guard检查。
python groupskill.py --suite unified --group-axis m --dtype both \
  --reuse-from "$PWD/build" --output "$PWD/check-m"

# 小规格 K 分组：复用同一份 dtype 编译产物。
python groupskill.py --suite unified --group-axis k --dtype both \
  --reuse-from "$PWD/build" --output "$PWD/check-k"
```

输出目录必须尚不存在；重复执行时换新目录，或显式复用已有 build 并指定新的检查目录。先串行执行小规格，在环境资源和正确性确认后运行完整集合：

```bash
python groupskill.py --suite selected --dtype both \
  --reuse-from "$PWD/build" --output "$PWD/check-selected"
```

`selected` 按 s00、s02、s25 遍历，包含各组确切长度。完整仿真及全核 trace 可能耗时很长且占用较多内存；此命令不代表已有成功的全量结果。默认不设置 Python 侧单作业超时，`--timeout SECONDS` 是可选调用者限制；profiler 仍有 CLI 自身的超时配置。

正常正确性流程结束会输出 `GROUPSKILL_PASS`（仅编译为 `GROUPSKILL_COMPILE_ONLY_PASS`）。结果目录内有 `summary.json`；各 dtype 子目录含 `kernel.asc`、`launch`、`abi.json`，各 `caseN` 含输入、`expected.bin`、`output.bin`、CPU参考审计、`numerical.log` 和 profiler capture。失败时先检查 `lower.log`、`build.log`、`numerical.log`。编译成功不等于正确性通过，profiler CLI 返回0也不单独代表 native child 成功。

main 输出的 `SIMULATED_CYCLES` / MFU 来自模型 trace，是初步诊断；发布前尚未完成所有 case 的严格实时/离线采集一致性验证，不能直接作为最终性能验收。

## 固定输入与正确性契约

```bash
python groupskill.py --dtype bf16 --input-case-dir /path/in/container/frozen-case \
  --reuse-from "$PWD/build" --output "$PWD/check-frozen"
```

单个输入目录必须明确选 `bf16` 或 `fp8`，不能选 `both`。轴从 `case.json` 的 `group_axis` 或 `rows`/`ks` 推断，显式 `--group-axis` 冲突时报错。目录必须包含：

- `case.json`：m/n/k（K轴也可用k_storage）、rows或ks、groups及可选文件散列。
- `a.bin`、`b.bin`、`layout.bin`、`valid.bin`、`expected.bin`；FP8另需 `sfa.bin`、`sfb.bin`。

验证精确文件大小/已有SHA、256对齐存储、int32 Group endpoints，复制白名单输入到新目录，native执行前删除私有旧输出。对当前有限八分数测试数据采用 BF16 位级比较，覆盖所有存储输出、M padding 的+0及外部 guards；标量解码审计补充 CPU 矩阵参考。不是任意 NaN/Inf/量化舍入输入的通用验证。

## 布局、精度与目标规格

M分组：A `[storage_M,K]`，B `[G,N,K]`，D `[storage_M,N]`。K分组：A `[storage_K,M]`，B `[storage_K,N]`，D `[G,M,N]`。Group 为设备 int32 有效 exclusive ends，下一组 start 为上一 end 上对齐256。支持选定的空M组，当前 K 组要求正长度。

两种 dtype 均 FP32 累加、BF16 输出。FP8 为 E4M3FN、K32 UE8M0 scales，每K64两个指数byte打包int16。M轴 SA `[ceil(K/64),storage_M]`、SB `[G,ceil(K/64),N]`；K轴 SA `[ceil(storage_K/64),M]`、SB `[ceil(storage_K/64),N]`。

| case | 分组 / G | M | N | K |
|---|---|---|---|---|
| s00 | M /128 | 有效57、存储14592 |4|4|
| s02 | M /16 | 有效33220、存储35584 |4096|2048|
| s25 | K /8 |7168|2048|有效34265、存储35584|

参考规格来自 [DeepGEMM-Ascend generators.py](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/tests/generators.py#L596)，commit `fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7`。该仓仅作为规格/比较对象，本算子不导入其设备 kernel。

`--variant` 用于离线完整候选实验；默认 BF16 `reuse_stream`（BM/BN/BK128/512/128、stages2），FP8 `large_deep`（256/256/256、stages3）。它不是运行时逐shape调优分派。兼容入口 `tools/groupgemm/groupskill_main.py`、`groupskill_wsl.py` 仅转入同一单文件实现；`--docker` 适配器仍绑定既有 zcc 与项目执行路径，上述显式复制方式更便于选择独立目录。

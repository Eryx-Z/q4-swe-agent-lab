# 量化 31B 自主编程智能体全栈研究报告
**单卡 W4A16-CT LoRA 后训练、半在线强化学习、精确频谱权重合并与推理期 Harness 优化**

> 对应代码仓库：`q4-swe-agent-lab`（目标基座：`google/gemma-4-31B-it-qat-w4a16-ct`）  
> 英文架构与接口规范见：[ARCHITECTURE.md](ARCHITECTURE.md) · [HARNESS_OPTIMIZATION.md](HARNESS_OPTIMIZATION.md)

---

## 摘要

本文系统研究如何在**单张 96 GB GPU 与严格推理墙钟预算**条件下，提升 31B 量化自主软件工程智能体（SWE Agent）的端到端缺陷修复能力。项目构建了完整的五层技术栈：

1. **单卡 W4A16-CT 训练引擎**：手写 `PackedInt4Linear` 自定义反量化 autograd、支持文档块对角隔离的 query-chunked SDPA、以及面向 262k 词表的 FP32 softcap 活跃 token 分块投影，在单卡 96 GB GPU 上跑通 31B 模型 `16K–32K` 序列长度的 LoRA 训练（峰值显存 `41.6–62.8 GiB`）。
2. **两阶段后训练与半在线 RL**：设计分区域锚定微调（Regional ASFT）、共享前缀反事实偏好优化（Safe-Forked-MPO + EMA BCO-local），以及解耦 TIS 与引擎重放漂移诊断的单卡半在线 RL（Dr.GRPO Clip-Higher / GSPO / CISPO）。
3. **零显存精确频谱合并**：通过纯 CPU 的 FP64 块薄 QR + 小核 SVD，在不展开完整权重矩阵的前提下实现 Checkpoint Soup、有符号 ExPO 外推、WiSE-FT 与多秩范数均衡导出。
4. **零泄漏同策略数据工程**：构建多维度泄漏守卫、单文件黄金消融多文件耦合验证、字节级 Jinja 模板对齐、14.3K 上下文压缩单位分解切片与 Mode C 共享前缀反事实分叉管线。
5. **推理期 Harness 优化**：通过 5 工具极简协议、EditGuard 防重试死循环、前缀缓存对齐与思考预算（`thinking_budget`）受控消融，实现免训练端到端提效。

**核心实证结论**：
- 在 50 题分布内 Python SWE 评测中，100% 同策略原生思维链 LoRA（`r=8`）相比混合离策略 LoRA，将 `edit_file` 错误率从 `29.0%` 压低至 `9.1%`（`-68.7%`），提交后冗余调用从 `86` 降至 `7`（`-91.9%`）；结合 Mode C 反事实分叉 MPO 与 WiSE-FT 后达到 **`54.0%`（`27/50`）**（基线 `48.0%`）。
- 在跨 **45 个完全未见仓库的 50 题零重叠 OOD 评测**中，LoRA 显著改善了工具执行精度（`edit_file` 错误率 `29.3% → 15.7%`、平均 token `-7.6%`），但在严格 `420s` 墙钟预算叠加 `1.06×` LoRA 解码开销下，经过深度优化的 5 工具 Base Harness 在解决率上持平甚至略优于离线 SFT/MPO LoRA（`11/50` vs `9/50`，不限时 `16/50` vs `14/50`）。
- 在 `N=38` 高压缩率（`74%–76%` 触发 `14.3K` 压缩）配对评测中，盲目压低思考预算（`tb=3584 → 2048`）反而导致多轮返工与总 token 上升（`7,214` vs `6,602`）；保持 `tb=3584` + 精简 EditGuard 提示词使 `@420s` 解决率相对提升 **`+50%`**（`9/38` vs `6/38`）。

---

## 1. 研究动机与核心工程瓶颈

在真实代码仓库修复任务中，自主智能体需要连续执行 `15–35` 次工具调用（检索、分页读文件、定点编辑、定向单测、提交补丁），单轨迹上下文迅速膨胀至 `16K–32K` token。在这一设定下，标准微调与推理范式暴露出四类本质矛盾：

```mermaid
flowchart TD
    A["31B W4A16-CT SWE Agent"] --> B["瓶颈 1: 单卡显存墙<br/>反量化 BF16 占 ~62 GB, 32K 激活 + 262k logits OOM"]
    A --> C["瓶颈 2: 离策略与思维截断退化<br/>外部轨迹 + 重写短思考 -> edit_file 错率飙升至 29%"]
    A --> D["瓶颈 3: 训练-推理契约漂移<br/>连续 tool 链模板、14.3K 有损压缩、vLLM/PyTorch 漂移"]
    A --> E["瓶颈 4: 限时 OOD 泛化鸿沟<br/>离线 LoRA 缩小探索召回 + Punica 解码税 (1.06x-1.11x)"]
```

本研究将这四个问题作为统一系统问题求解，而非孤立调参。

---

## 2. 单卡 96 GB W4A16-CT LoRA 训练引擎

实现位置：[`src/q4_swe_lab/training/packed_int4_lora.py`](../src/q4_swe_lab/training/packed_int4_lora.py)

### 2.1 按需反量化的 `PackedInt4Linear` Autograd

`google/gemma-4-31B-it-qat-w4a16-ct` 采用 `compressed-tensors` 对称 INT4 分组打包格式（`group_size=32`，每 8 个 4-bit 数值加偏置 8 打包进一个 `int32`）。如果沿用常规 QLoRA 解包缓存或全量 BF16 权重，31B 仅基座参数即占 ~62 GB，无法容纳长轨迹激活。

我们的实现 (`_DQLinearFn`)：
1. **常驻显存压缩**：在 `meta` 设备构建 `Gemma4ForConditionalGeneration`，剪除视觉/音频塔（同时保留 `model.language_model.layers.*` 层级以精确对齐 vLLM PEFT 权重前缀），将全部 410 个量化线性层替换为 `PackedInt4Linear`，基座常驻显存仅 **`17.97 GiB`**。
2. **前向按需解包 + 反向重算**：利用 `uint8` 字节视图提取高低 nibble（避免 `int32` 移位造成的 4× 中间张量膨胀），分组乘缩放因子转 BF16 后执行 `F.linear`，随即释放反量化权重；反向传播仅重算 `W` 以求 `dL/dx`，基座冻结不产生 `dL/dW`。
3. **数值位级一致性**：与 `compressed_tensors.unpack_from_int32` 逐元素比对达到 **`all_exact=True`**；单次矩阵乘额外反量化开销仅为 **`+9.1%`（`q_proj`）至 `+17.6%`（`gate_proj`）**。

### 2.2 混合注意力层精准挂接（800 张量契约）

Gemma 4 31B 共 60 层：50 层滑动窗口注意力（`head_dim=256`）与 10 层全局注意力（层号 `{5,11,17,23,29,35,41,47,53,59}`，`head_dim=512`，且启用 `attention_k_eq_v=True`）。全局层共享 K/V 投影，若对其挂接 `k_proj`/`v_proj` LoRA 会破坏推理引擎融合核。因此正则 `TARGET_REGEX` 严格锁定：
- 全部 60 层：`q_proj, o_proj, gate_proj, up_proj, down_proj`（300 模块）
- 仅 50 个滑窗层：`k_proj, v_proj`（100 模块）
- 合计 **400 模块 / 800 张量**，可训练参数量精确为 $7{,}577{,}600 \times r$（`r=8` 仅 60.6M，`r=16` 为 121.2M）。

### 2.3 Query-Chunked 块对角滑窗 SDPA 与 262k 词表分块投影

- **零跨样本泄漏序列打包**：First-Fit-Decreasing（FFD）将短轨迹打包到同一长序列，并传入 `doc_ids` 与按文档重置的逻辑 `position_ids`。`qchunk_attention` 按 `512–2048` 步长切分 Query，在每个分块内即时构造 `(doc_q == doc_k) & (pos_k <= pos_q) & (pos_q - pos_k < window)` 掩码，避免在 `32K` 长度下分配多 GB 稠密 `[L, L]` 掩码。
- **Active-Token 262k 词表 Softcap 投影**：在计算 `lm_head` 前仅抽取 `labels != -100` 的有效监督位置，再按 `ce_chunk=512` 配合梯度检查点计算 FP32 $z = 30 \cdot \tanh(h W^\top / 30)$，避免 `[32768, 262144]` FP32 logits 瞬间吞噬 `34.4 GB` 显存。

### 2.4 单卡 96 GB 实测显存与吞吐（`RTX PRO 6000 Blackwell`，`r=16`，FP32 AdamW）

| 序列长度 | 峰值分配显存 (`alloc`) | 峰值保留显存 (`reserved`) | `nvidia-smi` 实测 | 稳态步时 | 吞吐量 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `2,048` | `23.85 GiB` | `25.30 GiB` | `26.0 GiB` | `3.62 s` | `566.4 tok/s` |
| `16,384` | **`39.04 GiB`** | `40.94 GiB` | **`41.6 GiB`** | `32.20 s` | **`508.6 tok/s`** |
| `32,768` | **`58.89 GiB`** | `62.10 GiB` | **`62.8 GiB`** | `79.99 s` | **`409.7 tok/s`** |

同时在 vLLM 推理侧（`MarlinLinearKernel` + `PunicaWrapperGPU` + `FLASHINFER`）完成活体挂载验证：0 个模块丢弃、138-token 代码前缀 logprob 平均偏移 `0.4046 nats`（全有限值）、单卡 `r=16` 解码速度开销为 `-5.92%`（`10.880 → 10.236 tok/s`）。

---

## 3. 两阶段后训练与单卡半在线强化学习

### 3.1 Stage 1：分区域锚定监督微调（Regional ASFT）

实现位置：[`src/q4_swe_lab/training/stage1_asft.py`](../src/q4_swe_lab/training/stage1_asft.py)

长思考链智能体微调极易出现“过度拟合思考措辞导致通用推理退化”或“工具格式坍塌”。Stage 1 将每个有效输出 token 划分为三个语义区域：
- `region=1`（`struct`）：协议边界与推理入口（包括 `<tool_response|>` 之后立即出现的 `<|channel>thought\n`、`\n<channel|>`、`<turn|>`），权重 `1.0`。
- `region=2`（`thought_body`）：原生内部推理正文，权重 `0.35`，施加更强前向 KL 橡皮筋约束（$\beta_{\text{thought}} = 0.18$）。
- `region=3`（`action`）：工具调用与最终回答，权重 `1.0`（关键决策步如 `edit_file`、原子 `python3 - <<'PY'`、失败后修复步额外施加 `1.5×` 权重），施加较轻 KL 约束（$\beta_{\text{action}} = 0.08$）。

**零额外显存前向 KL**：通过上下文管理器 `LoRALinear.enabled = False` 在同一基座上执行 `no_grad` 前向获取参考分布，仅保留 `Top-32 + 长尾合并桶` 计算数值防 NaN 的前向 KL（针对 FP16/BF16 下 `tail_p <= 0` 的极端边界做严格截断保护）。

配合课程打包（前 `20%` 步为简单样本热身，后 `80%` 为难/中样本分层均匀混排）、LoRA+ 差分学习率（`lr_B = 4 * lr_A`）、正交等距初始化 `A @ A^T = (1/3) I_r` 与 Gram 正则，验证集前向 KL 稳定落在 `0.007–0.045 nats` 的安全信任域内。

### 3.2 Stage 2：共享前缀反事实偏好优化（Safe-Forked-MPO + EMA BCO-local）

实现位置：[`src/q4_swe_lab/training/stage2_mpo.py`](../src/q4_swe_lab/training/stage2_mpo.py)

整条长轨迹级 DPO 在 20–30 轮工具链上存在严重的信用分配稀释。Stage 2 引入：
1. **硬前缀断言**：所有偏好对强制满足 `chosen_ids[:k] == rejected_ids[:k]`、`labels[:k] == -100` 且首个激活位置 `fa_c == fa_r`。
2. **分叉衰减与梯度阻尼**：分叉后的轮次按 $\gamma^{\Delta t}$（$\gamma = 0.6$）指数衰减；序列对数似然比采用 $\max(\sum w_t, W_{\min})$ 归一化（$W_{\min}=64$），避免短步分叉引发单 token 梯度爆炸。
3. **正样本锚定下界（Positive Anchor Floor）**：叠加平滑下界惩罚项，防止经典 DPO 中 chosen 与 rejected 概率同步下跌的退化现象。
4. **单步二分类辅助项（EMA BCO-local）**：利用非成对的高价值单步正/负结果，配合独立正负类 EMA 中点估计与 `1.33×` 负样本厌恶系数，专门抑制虚假补丁与受保护测试修改。
5. **Step-0 零误差校验**：正式更新前强制验证全部 197 条验证样本在缓存参考 logprob 下的 `max_abs_delta == 0.0`，杜绝缓存陈旧或模板错位。

### 3.3 单卡半在线 RL（Dr.GRPO Clip-Higher / GSPO / CISPO）

实现位置：[`src/q4_swe_lab/rl/train_semi_online_rl.py`](../src/q4_swe_lab/rl/train_semi_online_rl.py)、[`src/q4_swe_lab/rl/reward_and_data.py`](../src/q4_swe_lab/rl/reward_and_data.py)

面向量化 31B 单卡半在线 RL，重点解决了四个工程与算法暗坑：
1. **红线优先的可验证奖励**：即使补丁通过目标测试，只要触碰受保护测试/配置文件或残留未跟踪临时脚本，立即前置否决，彻底杜绝 reward hacking。
2. **严格解耦 TIS 与推理/训练引擎漂移**：
   - 采样阶段记录的 `behavior_logprobs` 用于可选截断重要性采样（TIS，`[0.5, 2.0]`，覆盖率 `< 80%` 自动 fail-closed）。
   - `T=0` 确定性重放的 `engine_replay_logprobs` **绝不混入 TIS 分母**，仅用于精确度量 vLLM Marlin 内核与 PyTorch `PackedInt4` 之间的 logprob 漂移中位数（超过 `0.15 nats` 立即熔断）。
3. **负样本思维触发词屏蔽**：对负优势轨迹强制 mask 掉 `<|channel>thought\n` 触发 token，防止 RL 惩罚错误轨迹时顺手“杀死”模型在工具返回后进入思考通道的能力。
4. **在线压缩保真切片与自动熔断**：轨迹触发 `14,336` 压缩后，自动将保留的压缩前历史轮次完全置为 `-100`，仅对压缩后的真实决策轮次计算策略梯度；若 KL、裁剪率、引擎漂移或思维链长度坍塌越界，返回退出码 `42` 自动回滚。

---

## 4. 纯 CPU 零显存精确频谱 LoRA 合并

实现位置：[`src/q4_swe_lab/merging/spectral_merge.py`](../src/q4_swe_lab/merging/spectral_merge.py)

在 31B 模型上对 $K$ 个 LoRA 检查点做权重融合（Checkpoint Soup）、偏好外推（ExPO：$(1-\alpha)\Delta W_{\text{SFT}} + \alpha \Delta W_{\text{DPO}}$，$\alpha > 1.0$）、或 WiSE-FT 松弛，如果直接还原稠密矩阵 $\Delta W \in \mathbb{R}^{21504 \times 5376}$，单层 FP64 就需要近 `1 GB` 且 SVD 耗时极长。

本模块采用 **FP64 块薄 QR + 小核 SVD**：
- 将带符号系数 $\alpha_k$ 严格吸收进 $\tilde{B} = [\alpha_1 B_1, \dots, \alpha_K B_K]$（支持负系数而无复数开方或交叉项污染）。
- 分别做薄 QR 分解 $\tilde{B} = Q_B R_B$、$\tilde{A}^\top = Q_A R_A$，将大矩阵 SVD 精确等价归约为极小的 $R \times R$ 核矩阵 $C = R_B R_A^\top$（如 $R \le 64$）的 SVD。
- **精度与特性**：与全稠密 `torch.linalg.svd` 的最大误差 `< 1e-12`（FP64）/ `< 1e-5`（导出 BF16）；流式按模块读取 `safetensors` 峰值内存 `< 300 MB`；支持奇异值软阈值去噪、多秩（`r=8/16/32`）一次性范数均衡导出与逐层谱能量保真度 $\eta_r$ 审计报告。

---

## 5. 零泄漏同策略 Agent 数据工程

实现位置：[`src/q4_swe_lab/data/`](../src/q4_swe_lab/data/)

数据质量是本项目中影响幅度最大的变量之一。我们围绕以下六个环节建立闭环：

1. **多层零泄漏守卫**（`leakage_guard.py`、`manifest_guard.py`）：对评测池及 OOD 仓库执行 6 重强拦截——规范仓库/Fork/Owner 别名、`instance_id`、40 位与 12 位 `base_commit`、PR/Issue 编号、题干与补丁双侧 13-gram 重叠率 `0.000000`、以及短题干规范化子串匹配；同时强制 `train / val` 严格仓库互斥（repo-disjoint）。
2. **单文件黄金消融判定真实多文件耦合**（`multifile_ablation.py`）：将多文件黄金补丁按 `.py` 文件拆分为独立可 `git apply` 的单文件补丁。仅当空补丁失败、完整补丁通过、且**每一个单文件子补丁均干净应用且失败**时，才标记为 `true_coupled_multifile=True`，剔除伪多文件样本。
3. **100% 同策略 + 字节级 Jinja 契约**（`trajectory_formatter.py`、`onpolicy_core.py`）：彻底剔除离策略轨迹与人工改写思考链，逐字符保留 31B 原生长思维链（包含超过 2,048 token 的深度推理与自检）；通过 `verify_prefix_equivalence` 确保单次前向打包与 vLLM 多轮推理前缀字节级一致。
4. **7 重质检门禁与防“先知”校验**（`quality_filter.py`、`onpolicy_core.py`）：构建分页 `read_file` 观察缓冲区，验证每一次 `edit_file` 的 `old_string` 在编辑前均真实出现在已读内容中；禁止未观测先猜测路径；要求提交前执行过定向单测且无未跟踪临时文件。
5. **防先知短题干反事实增强**（`terse_augmenter.py`）：将冗长问题描述压缩为 `50–120` 字符 PR 标题风格（半数附带离线不可达 GitHub Issue URL 模拟断网免疫），并硬性拦截任何在工具观测前就引用了被剥离路径或符号的轨迹。
6. **Mode C 共享前缀反事实分叉与 14.3K 压缩切片**（`dataset_builder.py`、`compaction_slicer.py`）：在真实轨迹的 `pre_edit`、`post_first_edit`、`post_test_fail`、`anti_stall` 及 `post_compaction` 节点注入多分支采样构造精准偏好对；对跨越 `14,336` 压缩阈值的长轨迹采用“单位分解”互斥切分为 `[0, T_split)` 与 `[T_split, T)` 两段，杜绝尾部重复加权。

---

## 6. 推理期 Harness 优化专项研究

实现位置：[`src/q4_swe_lab/harness/`](../src/q4_swe_lab/harness/)、[`configs/harness/`](../configs/harness/)

### 6.1 从 9 工具到极简 5 工具

逆向分析智能体运行时工具调用与失败轨迹后，我们进行了系统减法：
- **移除 3 个代码图检索工具**：图输出动辄数 KB，加速触发 `14,336` 上下文压缩，定位精度并不优于精准 `git grep -n`。
- **移除 `write_file`**：消除智能体在 `/workspace` 下写入临时复现脚本造成的“假补丁”（6 工具基线假补丁高达 `26.0%`，5 工具 + 清理规则后降至 `0%–2%`）。
- 保留最小闭环 5 工具：`run_command`、`read_file`、`edit_file`、`get_status`（0 成本）、`submit_patch`（0 成本）。

### 6.2 `14,336` 上下文压缩盲区与 EditGuard

1. **压缩盲区发现**：事件摘要器仅遍历 `part.text` 而完全忽略 `part.function_call` 与 `part.function_response`。一旦触发压缩，保留窗口之外的全部 `read_file` / `run_command` 返回值均会丢失；唯有 `include_thoughts: true` 保留的推理文本能进入摘要上下文。因此必须强制开启 `include_thoughts: true`，并在提示词中要求摘要后编辑前先运行 `git status --short && git diff` 刷新工作区认知，同时把 `{problem_description}` 与 `{hints?}` 钉死在系统提示词末尾以最大化 vLLM APC 前缀缓存命中率。
2. **EditGuard 防死循环协议**：当 `edit_file` 触发一次缺参错误或同一文件失败两次时，禁止继续重试，立即切换为原子内联 `python3 - <<'PY'` 脚本执行定点修改。在 50 题分布内评测中，仅引入 5 工具 + EditGuard + `tb=3584` 就将 Base 31B 解决率从 `44.0%` 提升至 `48.0%`，`edit_file` 错误率压低至 `5.9%`。

### 6.3 思考预算与提示词压缩受控 A/B（`N = 38`，高压缩场景）

在 `74%–76%` 轨迹都会跨越 `14.3K` 压缩线的 38 题配对评测中（统一 `T=1.0, top_p=0.95, top_k=64`）：

| 方案 | 思考预算 / 最大输出 | 原始解决率 (`N=38`) | **`@420s` 限时解决** | 空补丁数 | `edit_file` 错率 (`缺参`) | 平均输出 Token | 120 题预计耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 激进压缩命令提示 (`B2`) | `tb=2048` / `6144` | `18 / 38` (`47.4%`) | `6 / 38` (`15.8%`) | `7` | `6.1%` (`30`) | `7,213.7` | `11.37 h` |
| **极简 5 工具 EditGuard (`G1`)** | `tb=3584` / `8192` | **`19 / 38` (`50.0%`)** | **`9 / 38` (`23.7%`)** | **`2`** | **`5.4%` (`18`)** | **`6,602.4`** | **`10.40 h`** |

**关键反直觉发现**：在复杂 SWE 任务上把 `thinking_budget` 从 `3584` 砍到 `2048` 是典型的**“假省钱”**——推理被截断后，智能体更频繁做出未充分验证的编辑假设，在压缩后陷入反复试错，反而多消耗了 `8.5%` 的总 token 并产生 `3.5×` 的空补丁；给予充足单轮推理预算（`tb=3584`）配合最小化精确提示，在 `@420s` 严格墙钟窗口内多解出 `+50%` 相对题量，且总耗时反而缩短约 `1` 小时。

---

## 7. 端到端受控实验、OOD 负结果剖析与研究启示

### 7.1 50 题分布内 Python SWE 演进全景（`N = 50` 配对评测）

| 实验配置 | 数据与训练范式 | 秩 | 解决数 (`N=50`) | 黄金文件定位 | `edit_file` 错率 | 超时数 | 提交后冗余调用 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Base 5-Tool (`tb=2048`) | 纯基座 | `r=0` | `22 / 50` (`44.0%`) | `76.0%` | `7.2%` | `6` | `21` |
| **Base 5-Tool EditGuard (`tb=3584`)** | 纯基座 + Harness 优化 | `r=0` | `24 / 50` (`48.0%`) | `76.0%` | **`5.9%`** | `9` | **`5`** |
| LoRA v2 (6-Tool ExPO `1.25×`) | 混合离策略 + 6 工具 | `r=16` | `22 / 50` (`44.0%`) | `78.0%` | `22.1%` | `1` | `122` |
| LoRA v2 (5-Tool S2 Soup) | 混合离策略 + 5 工具 | `r=16` | `25 / 50` (`50.0%`) | **`84.0%`** | `29.0%` | `3` | `86` |
| LoRA v3 (5-Tool On-Policy Soup) | **100% 同策略原生思考** | `r=8` | `25 / 50` (`50.0%`) | `82.0%` | `9.1%` (**`-68.7%`**) | **`0`** | `7` (**`-91.9%`**) |
| **LoRA v4 (Mode-C MPO + WiSE `0.65`)** | 双通道 + 反事实分叉 | `r=8` | **`27 / 50` (`54.0%`)** | — | `8.3%` | `4` | — |

**演进因果链**：
1. **v2 定位涨但编辑脆**：5 工具对齐让黄金文件定位跃升 `+8.0 pp`（`76% → 84%`），耗时降低 `~39%`，但混入的离策略数据与短思考重写导致 `edit_file` 错率飙升至 `29.0%`。
2. **v3 根治离策略毒性**：全面切换为 100% 同策略 `r=8` 并保留原生思考链后，`edit_file` 错率骤降 `68.7%`，超时归零（`0/50`），`disjoint10` 同步创下 `6/10`（`60%`）。
3. **v4 进一步推高分布内上限**：引入单文件消融筛选的真实多文件耦合样本、双通道采样与 Mode C 共享前缀反事实分叉 MPO，配对 WiSE-FT `0.65` 将分布内推升至 **`27/50`（`54.0%`）**。

### 7.2 零重叠 45 个未见仓库 OOD-50 审计（诚实的负结果与关键转折）

为避免对单一分布过拟合，我们在 **45 个完全未见 Python 仓库的 50 题校准基准**（`0%` 仓库/commit/13-gram 重叠）上进行了严格配对审计，并同时评估不限时（`780s`）与严格时延上限（`420s` 投影，含 `r=8` `1.06×` Punica 解码税）表现：

| 候选模型 | 秩 (解码税) | 原始解决 (`780s`) | **`420s` 限时投影解决** | `edit_file` 错率 | 原始超时 | 平均输出 Token |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **精调 Base 5-Tool (`EditGuard`)** | `r=0` (`1.00×`) | **`16 / 50` (`32.0%`)** | **`11 / 50` (`22.0%`)** | `29.3%` | `2` | `8,099` |
| LoRA v3 On-Policy S2 Soup | `r=8` (`1.06×`) | `14 / 50` (`28.0%`) | **`11 / 50` (`22.0%`)** | `20.0%` | **`0`** | `7,353` |
| LoRA v4 Forked-MPO WiSE `0.65` | `r=8` (`1.06×`) | `14 / 50` (`28.0%`) | `9 / 50` (`18.0%`) | **`15.7%`** | `1` | `7,481` |

**深度归因分析**：
1. **LoRA 的真实收益是“执行纪律性”**：在陌生代码库上，LoRA 依然将 `edit_file` 错率砍掉近一半（`29.3% → 15.7%`），平均输出减少 `7.6%`，且超时更少。
2. **为何离线 SFT/MPO 在陌生仓库解决率反而略降？**
   - **分布窄化效应（Mode Narrowing）**：尽管训练数据严格零泄漏且保留了原生思考链，离线 SFT + 偏好优化依然会让策略偏向训练分布中常见的高频修复模式；面对完全陌生的框架结构，精调基座保留了更宽的假设探索熵（在无 32K 溢出的 `37` 题洁净配对子集上，Base `15/37` vs LoRA v4 `14/37`）。
   - **上下文窗口硬上限（32,768）**：OOD 长轨迹中 6–9 题触发了 `32K` 上下文溢出（`23–33` 轮工具链），离线训练未能覆盖真实在线压缩后的长程恢复策略。
   - **时延预算放大解码税**：在 `420s` 硬上限下，`r=8` 的 `1.06×` 解码开销将多道擦边通过的题目推过超时红线。

### 7.3 研究启示与后续方向

上述 OOD 负结果直接指导了仓库后半程的架构演进：
1. **纯推理期 Harness 优化是零解码税的高杠杆基线**：在严格时延预算与强未见仓库泛化场景下，最小化工具集 + 压缩感知提示 + 充足 `thinking_budget` 的性价比极高。
2. **从离线 SFT/MPO 转向 Base 初始化半在线 RL**：放弃在已窄化的 SFT/MPO 检查点上继续微调，改为直接从 Base 初始化执行带在线 `14.3K` 上下文压缩的 CISPO / Dr.GRPO 半在线 RL（`init_mode="base", ref_mode="base"`），并借助精确频谱 WiSE-FT 在推理前连续调控泛化—专精权衡。
3. **先建严谨 OOD 门禁，再谈上线**：任何在分布内提升 `+4~6 pp` 的后训练模型，都必须经过零重叠未见仓库 + 真实硬件时延投影的双重配对检验，才能区分真正的泛化能力提升与隐性分布过拟合。

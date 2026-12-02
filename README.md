# Q4-SWE-Agent-Lab

**Single-GPU W4A16-CT LoRA Post-Training, Semi-Online RL, Exact Spectral Adapter Merging, Zero-Leakage Data Curation, and Inference-Time Harness Optimization for 31B Autonomous Coding Agents.**

> 📖 **Documentation**: [System Architecture & Math](docs/ARCHITECTURE.md) · [Inference-Time Harness Optimization](docs/HARNESS_OPTIMIZATION.md) · [中文深度技术报告 (Chinese Technical Report)](docs/TECHNICAL_REPORT.zh.md)

---

## Overview

Training and deploying 31B-parameter autonomous software engineering (SWE) agents under strict VRAM and wall-clock budgets exposes a set of coupled systems, algorithmic, and evaluation bottlenecks:

1. **VRAM Wall for 31B Quantized Models**: Standard LoRA stacks dequantize full BF16 weights (~62 GB) before training, leaving no room for 24K–32K multi-turn agent trajectories on a single 96 GB GPU.
2. **Off-Policy & Thought-Truncation Regressions**: Mixing off-policy trajectories or rewriting long native chain-of-thought blocks degrades tool-call precision (`edit_file` error rates spike >20%) and harms deep multi-file reasoning.
3. **Training–Inference Mismatch**: Multi-turn tool chains, 14K-token lossy context compaction, logit softcapping (`tanh(z/30)*30`), and vLLM vs. PyTorch log-probability drift silently corrupt naive SFT/RL pipelines.
4. **Latency-Constrained OOD Generalization**: Under tight per-task wall-clock limits and Punica LoRA decode overhead (`1.06×` at `r=8`, `1.11×` at `r=16`), gains on in-distribution benchmarks do not automatically transfer to unseen repositories without careful harness design and online policy optimization.

**Q4-SWE-Agent-Lab** is a self-contained research codebase addressing all five layers of this stack on `google/gemma-4-31B-it-qat-w4a16-ct`.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Data["1. Zero-Leakage Data Engine"]
        LG["Leakage Guard<br/>(Repo/Commit/PR/13-gram)"]
        MF["Single-File Gold<br/>Coupling Ablation"]
        FM["Byte-Exact Jinja Formatter<br/>& 7-Gate Quality Filter"]
        CS["14K Context-Compaction<br/>Disjoint Slicer"]
        LG --> MF --> FM --> CS
    end

    subgraph Train["2. Single-GPU W4A16-CT Engine"]
        PI4["PackedInt4Linear Autograd<br/>+ Query-Chunked SDPA"]
        S1["Stage 1: Regional ASFT<br/>(Top-32+Tail KL, LoRA+)"]
        S2["Stage 2: Safe-Forked-MPO<br/>+ EMA BCO-local"]
        RL["Semi-Online RL<br/>(CISPO / Dr.GRPO / GSPO + TIS)"]
        PI4 --> S1 --> S2 --> RL
    end

    subgraph Merge["3. CPU Spectral Merging"]
        QR["FP64 Block Thin-QR<br/>+ Small-Core SVD"]
        AL["Checkpoint Soup · Signed ExPO<br/>WiSE-FT · Multi-Rank Export"]
        QR --> AL
    end

    subgraph Harness["4. Inference-Time Harness"]
        T5["Minimal 5-Tool Protocol<br/>+ EditGuard & APC Layout"]
        EV["Paired McNemar Arbiter<br/>& Latency-Tax Projection"]
        T5 --> EV
    end

    CS --> S1
    S1 --> QR
    S2 --> QR
    RL --> QR
    AL --> T5
```

---

## Core Technical Contributions

| Pillar | Module(s) | Key Capabilities |
| :--- | :--- | :--- |
| **Packed-INT4 LoRA Engine** | [`src/q4_swe_lab/training/`](src/q4_swe_lab/training/) | Custom symmetric INT4 (`group=32`) on-the-fly autograd dequantization (`PackedInt4Linear`, recomputed in backward, zero stored BF16 base weights); query-chunked SDPA (`qchunk_attention`) with `doc_ids` block-diagonal isolation & logical `position_ids` sliding-window masking across Gemma 4 hybrid layers; active-token-only 262k-vocab checkpointed projection with FP32 `softcap=30.0`; LoRA+ differential LR + Gram regularization; tear-proof SHA-256 `COMMITTED.json` checkpoints. |
| **Two-Stage Post-Training** | [`stage1_asft.py`](src/q4_swe_lab/training/stage1_asft.py), [`stage2_mpo.py`](src/q4_swe_lab/training/stage2_mpo.py) | **Stage 1 Regional ASFT**: separates `struct`, `thought_body`, and `action` regions with independent forward-KL damping (`Top-32 + tail` bucketed KL) and curriculum FFD packing. **Stage 2 Safe-Forked-MPO + EMA BCO-local**: shared-prefix counterfactual preference pairs with turn decay `gamma=0.6`, hard `chosen[:k] == rejected[:k]` invariant, and Step-0 zero-delta identity checks. |
| **Single-GPU Semi-Online RL** | [`src/q4_swe_lab/rl/`](src/q4_swe_lab/rl/) | Dr.GRPO Clip-Higher, GSPO, and CISPO for 31B W4A16-CT LoRA on a single 96 GB GPU. Strictly separates Truncated Importance Sampling (`behavior_logprobs`) from inference-vs-training engine replay drift diagnostics (`engine_replay_logprobs`), masks negative thought-opening triggers, tracks per-class BCO EMA, and enforces automated KL / clip / drift circuit breakers. |
| **Zero-VRAM Spectral Merging** | [`src/q4_swe_lab/merging/spectral_merge.py`](src/q4_swe_lab/merging/spectral_merge.py) | Pure-CPU **FP64 block thin-QR + small-core SVD** fusion across $K$ LoRA checkpoints without materializing full $d_{\text{out}} \times d_{\text{in}}$ matrices. Supports Checkpoint Soup, signed ExPO preference extrapolation ($\alpha > 1.0$ without cross-term artifacts or NaN roots), WiSE-FT relaxation, singular-value soft-threshold denoising, and norm-balanced multi-rank (`r=8/16/32`) BF16 export with spectral energy retention reporting. |
| **Zero-Leakage Data Engine** | [`src/q4_swe_lab/data/`](src/q4_swe_lab/data/) | Multi-layer leakage guard (repo/fork/owner/commit/PR-ID/13-gram & short-prompt substring); single-file gold ablation (`multifile_ablation.py`) to isolate true coupled multi-file bugs; byte-exact vLLM v0.19.1 Gemma 4 Jinja renderer; 7-gate quality filter with non-clairvoyant read-before-edit verification; anti-clairvoyance terse-prompt augmentation; partition-of-unity 14K context-compaction continuation slicer; dual-channel blind+scout & Mode-C shared-prefix fork dataset builder. |
| **Harness Optimization & Eval** | [`src/q4_swe_lab/harness/`](src/q4_swe_lab/harness/), [`configs/harness/`](configs/harness/) | Minimal 5-tool action space (`run_command`, `read_file`, `edit_file`, `get_status`, `submit_patch`), EditGuard atomic fallback, prefix-cache-aligned prompt layout, orthogonal sampling/thinking-budget ablations, static candidate auditor (`prompt_audit.py`), exact paired McNemar binomial arbiter (`eval_funnel.py`), and latency-budget + compaction projection tools (`compaction_analysis.py`). |

---

## Key Empirical Findings

All experiments target `google/gemma-4-31B-it-qat-w4a16-ct` (60 layers: 50 sliding + 10 global with shared `k=v`; 800-tensor LoRA excluding global `k_proj`/`v_proj`).

### 1. Single-GPU 96 GB Memory & Throughput (`PackedInt4Linear` + `r=16` LoRA, FP32 AdamW)

Measured on a single `NVIDIA RTX PRO 6000 Blackwell (96 GB)` with per-layer gradient checkpointing, query-chunked SDPA, and full `262,144`-vocab softcapped chunked CE:

| Sequence Length | Peak Allocated VRAM | `nvidia-smi` Footprint | Steady Step Time | Throughput | Per-Matmul Dequant Overhead vs. BF16 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `2,048` | `23.85 GiB` | `26.0 GiB` | `3.62 s` | `566.4 tok/s` | — |
| `16,384` | `39.04 GiB` | `41.6 GiB` | `32.20 s` | `508.6 tok/s` | `+9.1%` (`q_proj`) to `+17.6%` (`gate_proj`) |
| `32,768` | `58.89 GiB` | `62.8 GiB` | `79.99 s` | `409.7 tok/s` | Bit-exact match vs. `compressed-tensors` (`all_exact=True`) |

Live vLLM serving verification (`MarlinLinearKernel` + `PunicaWrapperGPU` + `FLASHINFER`) confirmed zero dropped modules, finite logprob shift (`mean |Δ| = 0.4046 nats`), and `-5.92%` single-GPU decode overhead at `r=16`.

### 2. Controlled Evolution on 50-Task In-Distribution Python SWE Suite (`N = 50`)

Paired evaluation across 50 calibrated pure-Python issues (`fastapi`, `rich`, `requests`) with identical sandbox grading:

| Variant | Regime & Toolset | Rank | Solved (`N=50`) | Gold Localization | `edit_file` Error Rate | Timeouts | Wasted Post-Submit Calls |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Base 5-Tool (`tb=2048`) | Base, 5 tools | `r=0` | `22 / 50` (`44.0%`) | `76.0%` | `7.2%` | `6` | `21` |
| **Base 5-Tool + EditGuard (`tb=3584`)** | Base, 5 tools | `r=0` | `24 / 50` (`48.0%`) | `76.0%` | **`5.9%`** | `9` | **`5`** |
| 6-Tool LoRA (ExPO `1.25×`) | Off-policy mix, 6 tools | `r=16` | `22 / 50` (`44.0%`) | `78.0%` | `22.1%` | `1` | `122` |
| 5-Tool LoRA v2 (S2 Soup) | Off-policy mix, 5 tools | `r=16` | `25 / 50` (`50.0%`) | **`84.0%`** | `29.0%` | `3` | `86` |
| 5-Tool LoRA v3 (100% On-Policy) | 100% on-policy native thought | `r=8` | `25 / 50` (`50.0%`) | `82.0%` | `9.1%` (`-68.7%`) | **`0`** | `7` (`-91.9%`) |
| **5-Tool LoRA v4 (Mode-C Forked MPO + WiSE `0.65`)** | Dual-channel + Mode-C fork | `r=8` | **`27 / 50` (`54.0%`)** | — | `8.3%` | `4` | — |

**Key Lesson**: Off-policy trajectories and synthetic thought compression inflated `edit_file` error rates to `29.0%` and caused post-submit call loops (`86` wasted calls). Switching to 100% on-policy trajectories with verbatim native thought chains (`r=8`) slashed `edit_file` errors by `68.7%`, eliminated timeouts (`0/50`), and — combined with Mode-C shared-prefix counterfactual forking + `WiSE-FT 0.65` — reached `54.0%` (`+6.0 pp` over base).

### 3. Zero-Overlap Unseen-Repo OOD Audit (43–45 Unseen Repositories): Why Compaction Alignment Matters

We evaluated the best post-trained `r=8` adapters against the tuned 5-tool base harness across strictly zero-overlap unseen Python repositories (`0%` repo/commit/13-gram overlap), under two runtime regimes:

1. **Without Live 14.3K Compaction (`N = 50`, `45` unseen repos)**: Hard `32,768`-token context overflows crashed `6–9` long trajectories per arm (`HTTP 400`), masking adapter gains (`14/50` vs. `16/50` raw; `9/50` vs. `11/50` `@420s`) even as LoRA halved `edit_file` error rates (`29.3% → 15.7%`).
2. **With Live 14,336-Token Compaction Enabled (Strictly Paired `N = 46`, `43` unseen repos, `T = 0.2`)**: Live compaction eliminated `100%` of `32K` overflows (`9 → 0` for LoRA, `7 → 0` for Base) and flipped `LoRA v4 (WiSE-FT 0.65, r=8)` to **zero-loss dominance over Base** across all latency scaling assumptions (`1.00× / 1.20× / 1.35×`):

| Arm (Live 14.3K Compaction, `N = 46` Strictly Paired) | Rank (`T`) | Raw Solved (`780s`) | Latency-Capped (`@420s`, `1.20×`) | True-Coupled Multi-File (`N=24`, Raw / `@420s`) | `32K` Overflows | Mean Tokens | Mean Duration |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Tuned Base 5-Tool | `r=0` (`0.2`) | `14 / 46` (`30.4%`) | `6 / 46` (`13.0%`) | `2 / 24` / `0 / 24` | `0` | `7,661` | `438.3 s` |
| **LoRA v4 (MPO + WiSE-FT `0.65`)** | **`r=8` (`0.2`)** | **`16 / 46` (`34.8%`, `2–0`)** | **`10 / 46` (`21.7%`, `4–0`)** | **`4 / 24` / `2 / 24` (`2×`)** | **`0`** | **`7,087`** | **`399.3 s`** |
| LoRA v4 (MPO Soup, `T=0.6`) | `r=8` (`0.6`) | `13 / 46` (`28.3%`) | `8 / 46` (`17.4%`, `2–0`) | `2 / 24` / `1 / 24` | `0` | `6,700` | `391.4 s` |

- **Paired McNemar (`LoRA v4 WiSE 0.65` vs. `Base`, `N = 46`)**: Zero Base-only wins on both raw (`+2`, `2–0`) and `@420s` (`+4`, `4–0`, one-sided exact `p = 0.0625`), beating Base across `1.00× / 1.20× / 1.35×` latency scales (`10 vs. 7`, `10 vs. 6`, `8 vs. 6`) while cutting tokens (`-7.5%`) and duration (`-8.9%`).
- **Compaction Failure-Mode Discovery**: Stratified temperature sweeps (`T ∈ {0.2, 0.6, 1.0}` on 20 hard OOD tasks) showed raising temperature monotonically hurt `@420s` solve rate (`3 → 1 → 0`), while trace inspection exposed post-compaction exact-string drift (`0.0%` `edit_file` error on 0-compaction runs vs. `31.9%–39.6%` after `≥1` compaction), directly motivating compaction-aware prompting and live-compaction semi-online RL.

### 4. Inference-Time Harness Optimization (`N = 38` Paired Compaction-Heavy A/B)

On a 38-task paired evaluation where `74%–76%` of runs cross the `14,336`-token lossy context-compaction threshold (`T=1.0, top_p=0.95, top_k=64`):

| Harness Arm | Thinking Budget / Max Out | Raw Solved (`N=38`) | Wall-Clock Capped `@420s` | Empty Patches | `edit_file` Error | Mean Completion Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Fast Compound-Cmd Prompt (`B2`) | `tb=2048` / `6144` | `18 / 38` (`47.4%`) | `6 / 38` | `7` | `6.1%` | `7,214` |
| **Minimal 5-Tool EditGuard (`G1`)** | `tb=3584` / `8192` | **`19 / 38` (`50.0%`)** | **`9 / 38` (`+50%` rel.)** | **`2`** | **`5.4%`** | **`6,602`** |

Counter-intuitively, capping `thinking_budget` down to `2048` increased *total* completion tokens (`7,214` vs. `6,602`) and empty patches (`7` vs. `2`) because premature reasoning truncation caused multi-turn thrashing after context compaction. Preserving `tb=3584` with minimal EditGuard instructions solved `50%` more tasks within the `420s` wall-clock cap while consuming fewer tokens overall.

### 5. Two-Round Single-GPU Semi-Online RL (CISPO)

We executed two complete single-GPU time-shared CISPO iterations (`vLLM` sandboxed rollout collection with live `14.3K` compaction → `PackedInt4Linear` LoRA update → automated KL / clip / drift circuit breakers → post-update Gate 4b verification):

| Iteration | Warm-Start & Reference | Admitted Trajectories / Active Tokens | Opt Steps (`ppo_epochs`) | Median Engine Replay Drift | Post-Update KL / OOB Clip | Rel. Weight Delta | Circuit Breakers |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CISPO Iter 1** | `LoRA v4 (WiSE 0.65)` / `init_lora` | `89` (+ `6` BCO) / `150,659` | `24` (`2`) | `1e-6 nats` | `0.00036` / `0.10%` | `7.63%` | **`PASS`** (`0` breaches) |
| **CISPO Iter 2** (`eff_bonus=0.12`) | `CISPO Iter 1` / `init_lora` | `54` (`9/16` mixed groups, `0` infra err) / `99,319` | `28` (`2`) | `2e-6 nats` | `0.00390` / `1.58%` | `22.65%` | **`PASS`** (`0` breaches) |

Across **`250k` cumulative active tokens**, engine-vs-trainer logprob drift remained at `1e-6–2e-6 nats` with zero NaN/Inf events and full post-update Gate 4b passes. Controlled local single-GPU evaluation (`disjoint10` strictly paired head-to-head + zero-overlap `OOD-20` with live `14.3K` compaction):

| Evaluation Split | `CISPO Iter 1` | **`CISPO Iter 2`** | Delta (`Iter 2` vs. `Iter 1`) |
| :--- | :---: | :---: | :--- |
| **`disjoint10` Paired (`N = 10`)** — Resolved | `6 / 10` (`60.0%`) | **`6 / 10` (`60.0%`)** | Parity (`0` regressions; matches Base peak) |
| **`disjoint10` Paired** — Mean Completion Tokens | `6,277.7` | **`5,368.6`** | **`-14.48%`** (efficiency bonus effective) |
| **`disjoint10` Paired** — Mean / Median Duration | `798.7 s` / `834.7 s` | **`716.2 s` / `676.8 s`** | **`-10.3%` mean / `-18.9%` median** |
| **`disjoint10` Paired** — Gold Edit-to-Pass / Violations | `66.7%` / `1` | **`75.0%` / `0`** | **`+8.3 pp`** conversion; zero protected-file violations |
| **Unseen-Repo `OOD-20`** (17 shared tasks / full 20) | `3 / 17` (`17.6%`) | **`4 / 17` (`6 / 20 = 30.0%`)** | **`+1` net win, `0` regressions** (recovered `openai-agents-python-1601`) |

**Honest Boundary**: `Iter 2` strictly improved efficiency, compliance, and OOD recovery over `Iter 1` with zero regressions, yet two small-batch in-distribution RL rounds (`16–32` tasks/iter) still trailed the offline `LoRA v4 (WiSE-FT 0.65)` checkpoint (`8/20`) by 2 tasks on unseen repos — highlighting that scaling diverse multi-repo rollout batches or combining RL adapters with WiSE-FT relaxation is key for further unseen-repo gains.

---

## Quickstart (CPU Verification — Zero GPU Required)

All core mathematical kernels, autograd checks, FP64 QR-SVD exactness tests, RL TIS/KL/drift invariants, zero-leakage/Mode-C data builders, and harness static auditors run on CPU in `< 500 MB` RAM:

```bash
# 1. Create environment & install editable package
uv venv && source .venv/bin/activate
uv pip install -e ".[transformers,dev]"

# 2. Run the full CPU unit test suite
pytest -v
# Or with standard library unittest:
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

### Example: Exact FP64 QR-SVD LoRA Merging (CPU)

```python
from q4_swe_lab.merging.spectral_merge import (
    exact_qr_svd_fuse,
    load_lora_checkpoint,
)

# Fuse K LoRA checkpoints (or signed ExPO extrapolation: w_sft = 1 - alpha, w_dpo = alpha)
# without materializing full (d_out x d_in) dense matrices.
```

### Example: Auditing a 5-Tool Harness Configuration

```python
from q4_swe_lab.harness.prompt_audit import audit_harness_bundle

report = audit_harness_bundle(
    "configs/harness/agent_5tool_editguard.yaml",
    "configs/harness/eval_budget.yaml",
)
assert report.passed, report.errors
```

---

## Repository Layout

```text
q4-swe-agent-lab/
├── configs/
│   ├── harness/           # 5-tool agent YAML, budget, sampling ablations, EditGuard prompts, Gemma 4 Jinja template
│   ├── rl/                # Semi-online CISPO/Dr.GRPO canonical config & circuit breakers
│   └── training/          # Stage 1 Regional ASFT & Stage 2 Safe-Forked-MPO canonical configs
├── docs/
│   ├── ARCHITECTURE.md           # English systems & mathematical specification
│   ├── HARNESS_OPTIMIZATION.md   # English study on toolset minimalism, compaction & sampling
│   └── TECHNICAL_REPORT.zh.md    # 中文全栈深度技术报告（含全部实验数据与负结果复盘）
├── src/q4_swe_lab/
│   ├── training/          # packed_int4_lora, stage1_asft, stage2_mpo, validate_adapter
│   ├── rl/                # reward_and_data, train_semi_online_rl
│   ├── merging/           # spectral_merge (FP64 block thin-QR + small-core SVD)
│   ├── data/              # leakage_guard, multifile_ablation, trajectory_formatter, quality_filter,
│   │                      # terse_augmenter, compaction_slicer, five_tool_spec, manifest_guard,
│   │                      # onpolicy_core, dataset_builder
│   └── harness/           # eval_funnel, prompt_audit, compaction_analysis
└── tests/                 # Self-contained CPU unit tests covering all 5 pillars
```

---

## License

MIT License. See [LICENSE](LICENSE).

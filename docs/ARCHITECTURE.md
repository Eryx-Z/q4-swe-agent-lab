# System Architecture & Mathematical Specification

This document details the systems design and mathematical formulations implemented across `src/q4_swe_lab/`.

---

## 1. Single-GPU `PackedInt4Linear` & Query-Chunked SDPA (`training/packed_int4_lora.py`)

### 1.1 On-the-Fly Symmetric INT4 Autograd (`_DQLinearFn`)

`google/gemma-4-31B-it-qat-w4a16-ct` stores linear weights in `compressed-tensors` symmetric `pack-quantized` INT4 format (`group_size=32`, eight 4-bit unsigned nibbles `val + 8` packed per `int32` along `in_features`).

To avoid retaining ~62 GB of BF16 weights on a single 96 GB GPU:
- **Storage**: Only `weight_packed` (`int32`) and `weight_scale` (`bf16`/`fp16`) stay resident on GPU (`~17.97 GiB` after dropping vision/audio towers while preserving the `model.language_model.layers.*` module hierarchy required by vLLM PEFT key mapping).
- **Forward**: Unpacks via `uint8` byte-view (`b & 0xF`, `b >> 4`, shifted by `-8`), applies group-wise scale multiplication in scale dtype, casts to BF16, and computes `F.linear(x, W)`. The dequantized matrix `W` is immediately freed.
- **Backward**: Recomputes `W` on the fly inside `torch.autograd.Function.backward` to compute `dL/dx = dy @ W`. Base weights are frozen, so no `dL/dW` is allocated.
- **Correctness**: Verified bit-exact against `compressed_tensors.unpack_from_int32` across sliding and global layers (`all_exact=True`), adding only `+9.1%` to `+17.6%` per-matmul overhead vs. dense BF16.

### 1.2 Hybrid Sliding/Global Layer LoRA Targeting (800 Tensors)

Gemma 4 31B alternates 50 sliding-window layers with 10 global attention layers (`{5, 11, 17, 23, 29, 35, 41, 47, 53, 59}`) that use `attention_k_eq_v=True` (shared K/V projections). Attaching LoRA adapters to `k_proj`/`v_proj` on global layers breaks vLLM's fused attention layout. `TARGET_REGEX` strictly targets:
- All 60 layers: `q_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` ($60 \times 5 = 300$ modules)
- 50 sliding layers only: `k_proj`, `v_proj` ($50 \times 2 = 100$ modules)
- Total: **$400$ modules ($800$ `lora_A`/`lora_B` tensors)**, giving $7{,}577{,}600 \times r$ trainable parameters (`60.6M` at `r=8`, `121.2M` at `r=16`).

### 1.3 Query-Chunked Block-Diagonal SDPA (`qchunk_attention`)

For `24K–32K` multi-turn trajectories with First-Fit-Decreasing (FFD) sequence packing:
- Full causal masks (`[B, 1, L, L]`) at `L=32,768` require multi-GB scratch tensors.
- `qchunk_attention` slices queries into chunks (`512–2048` tokens) and builds per-chunk boolean masks combining:
  1. **Document isolation**: `doc_ids[q] == doc_ids[k]` (zero cross-sample attention bleed across packed trajectories).
  2. **Logical causal & sliding-window constraint**: `pos_k <= pos_q` and (for sliding layers) `pos_q - pos_k < sliding_window`, computed from reset per-document `position_ids`.
- Handles Gemma 4's heterogeneous `head_dim` (`256` on sliding layers, `512` on global layers) and GQA head broadcasting.

### 1.4 Checkpointed 262k-Vocab Softcapped Projection & Regional ASFT

Gemma 4 uses a `262,144`-token vocabulary with final logit softcapping:
$$z_t = s \cdot \tanh\left(\frac{h_t W_{\text{lm}}^\top}{s}\right), \quad s = 30.0 \text{ (computed in FP32)}$$

Materializing `[L, 262144]` in FP32 for `L=32,768` would consume `34.4 GB` alone. Instead:
1. Only **active positions** (`labels != -100`) are gathered before the LM head.
2. Active hidden states are projected in checkpointed chunks (`ce_chunk=512`).
3. **Regional ASFT** assigns each active token a semantic region $r_t \in \{1\text{: struct}, 2\text{: thought\_body}, 3\text{: action}\}$:
   $$\mathcal{L}_{\text{ASFT}} = \frac{1}{\max(W_{\text{step}}, 0.5 G \bar{W})} \sum_{t \in \mathcal{A}} w_t \Big[\text{CE}_t(\pi_\theta) + \beta_{r_t} \, \widetilde{D}_{\text{KL}}\big(\pi_{\text{ref}}(\cdot \mid x_{<t}) \,\|\, \pi_\theta(\cdot \mid x_{<t})\big)\Big]$$
   where $\widetilde{D}_{\text{KL}}$ uses a numerically safe **Top-$K$ (`K=32`) + lumped tail-bucket forward KL** (guarding `tail_p <= 0` under FP16/BF16 rounding). The base reference $\pi_{\text{ref}}$ runs with **zero extra VRAM** by toggling `LoRALinear.enabled = False` inside `torch.no_grad()`.
4. **LoRA+ & Isometric Regularization**: `lora_A` uses orthogonal initialization scaled by $1/\sqrt{3}$, differential learning rates (`lr_B = 4 * lr_A`), `weight_decay = 0.0`, and scale-invariant Gram regularization $\lambda_{\text{gram}} \| A A^\top - \frac{1}{3} I_r \|_F^2$.

---

## 2. Stage 2 Safe-Forked-MPO + EMA BCO-Local (`training/stage2_mpo.py`)

Multi-turn SWE trajectories suffer from **credit assignment dilution** under naive full-trajectory DPO. Stage 2 combines:

1. **Shared-Prefix Counterfactual Pairs (`record_type == "pair"`)**:
   - Hard entry assertion: `chosen_ids[:k] == rejected_ids[:k]`, `labels[:k] == -100`, and identical first-active index `fa_c == fa_r`.
   - Post-fork turns receive geometric decay $\gamma^{\Delta \text{turn}}$ ($\gamma = 0.6$), concentrating gradient signal at the exact decision fork (`pre_edit`, `post_first_edit`, `post_test_fail`, `anti_stall`, `post_compaction`).
   - Damped weighted log-ratio:
     $$\Delta(\tau) = \frac{\sum_{t} w_t (\log \pi_\theta(y_t) - \log \pi_{\text{ref}}(y_t))}{\max(\sum_t w_t, W_{\min})}$$
     bounding per-token gradient magnitude even on short single-step forks (`W_min_pair = 64`).
   - Anchored positive floor loss prevents chosen-likelihood collapse:
     $$\mathcal{L}_{\text{pair}} = -\log \sigma\big(\beta (\Delta_c - \Delta_r)\big) + \lambda_{\text{floor}} \cdot \frac{1}{\beta_{\text{anc}}} \log\Big(1 + \exp\big(\beta_{\text{anc}} (\epsilon - \Delta_c)\big)\Big)$$
2. **Local Step Binary Classification (`record_type == "bco_local"`)**:
   - Incorporates unpaired high-signal positive/negative step outcomes with independent per-class EMA midpoint tracking $\mu$ and negative-aversion weighting (`1.33×`).
3. **Step-0 Zero-Delta Audit**: Before optimizer step 1, verifies `Δ_c == 0` and `Δ_r == 0` across all cached reference logprobs, binding cache keys via SHA-256 of `(parent_lora_sha256, ids, labels, weights, softcap)`.

---

## 3. Single-GPU Semi-Online RL (`rl/train_semi_online_rl.py`, `rl/reward_and_data.py`)

Supports **Dr.GRPO Clip-Higher**, **GSPO** (sequence-level geometric-mean importance ratio), and **CISPO** on the same `PackedInt4Linear` 31B LoRA engine:

- **Verifiable Reward & Redlines-First Guard**: A passing patch that touches protected test/config paths or leaves untracked workspace scratch files is rejected *before* reward credit is assigned. An optional bounded clean-pass efficiency bonus (`clean_pass_efficiency_bonus_max`, e.g., `0.12`) rewards concise tool-call counts and thought lengths strictly on `clean_pass` trajectories, preventing reward hacking on failed or scratch-polluted rollouts.
- **Unbiased Group Advantage**: Computed over mixed-pass groups (`require_mixed_pass_groups=True`), capping negative active token weight to the positive group mean to prevent negative-gradient explosion on long failed trajectories.
- **Negative Thought-Trigger Masking**: Masks the `<|channel>thought\n` opening trigger on negative-advantage trajectories so RL never suppresses autonomous reasoning entry after `<tool_response|>`.
- **Strict TIS vs. Replay-Drift Separation**:
  - `behavior_logprobs` (recorded during live rollout sampling) serve as the optional **Truncated Importance Sampling (TIS)** denominator (`[0.5, 2.0]`, fail-closed when token coverage `< 80%`).
  - `engine_replay_logprobs` (deterministic `T=0` replay echo) are strictly diagnostic — measuring inference-engine (`vLLM`) vs. PyTorch `PackedInt4` logprob drift without ever contaminating importance weights.
- **Automated Circuit Breakers**: Aborts and triggers rollback (`exit code 42`) if Step-0 ratio error `> 1e-3`, median engine drift `> 0.15 nats`, clip fraction `> 0.30`, mean KL `> 0.10`, or thought-length collapse exceeds `35%`.

---

## 4. Exact FP64 Thin-QR + Small-Core SVD Merging (`merging/spectral_merge.py`)

For $K$ LoRA checkpoints with scaled low-rank updates $\Delta W = \sum_{k=1}^K \alpha_k B_k A_k$ where $B_k \in \mathbb{R}^{d_{\text{out}} \times r_k}$ and $A_k \in \mathbb{R}^{r_k \times d_{\text{in}}}$:

1. **Signed Factor Absorption** (enabling ExPO extrapolation $\alpha > 1.0$, where $1 - \alpha < 0$):
   $$\tilde{B} = [\alpha_1 B_1, \dots, \alpha_K B_K] \in \mathbb{R}^{d_{\text{out}} \times R}, \quad \tilde{A} = \begin{bmatrix} A_1 \\ \vdots \\ A_K \end{bmatrix} \in \mathbb{R}^{R \times d_{\text{in}}}, \quad R = \sum_k r_k$$
   Signed scalars are absorbed strictly into $\tilde{B}$, avoiding cross-term errors or imaginary square roots.
2. **Exact Thin-QR Reduction in FP64** (zero dense $d_{\text{out}} \times d_{\text{in}}$ allocation):
   $$\tilde{B} = Q_B R_B, \quad \tilde{A}^\top = Q_A R_A \implies \Delta W = Q_B (R_B R_A^\top) Q_A^\top$$
3. **Small-Core SVD** on the tiny $R \times R$ matrix $C = R_B R_A^\top = U_c \Sigma V_c^\top$:
   - Exact singular values of $\Delta W$ are $\Sigma$ (machine precision $< 10^{-12}$ vs. full dense SVD; `< 1e-5` after BF16 export).
   - Optional singular-value soft-threshold denoising: $\sigma_i' = \max(\sigma_i - \tau, 0)$.
   - Exact spectral energy retention audit per layer: $\eta_r = \frac{\sum_{i=1}^r \sigma_i^2}{\sum_{i=1}^R \sigma_i^2}$.
4. **Norm-Balanced Multi-Rank Export** (`r in {8, 16, 32}`, `use_rslora=False`, `lora_alpha=2r`):
   $$B_{\text{out}} = Q_B U_{c,:r} \sqrt{\Sigma_{:r} / s_{\text{out}}}, \quad A_{\text{out}} = \sqrt{\Sigma_{:r} / s_{\text{out}}} \, V_{c,:r}^\top Q_A^\top$$
   balancing Frobenius norms across $A_{\text{out}}$ and $B_{\text{out}}$ to maximize BF16 mantissa utilization.

---

## 5. Zero-Leakage Data Engine (`data/`)

- **Multi-Layer Contamination Guard (`leakage_guard.py`, `manifest_guard.py`)**: Enforces 0% overlap on canonical repo/fork/owner slugs, `instance_id`, exact & 12-char `base_commit`, PR/issue numeric references, 13-gram word n-grams on both problem statements and gold patches, and normalized substring matching for terse prompts, plus strictly repo-disjoint train/val splitting.
- **Single-File Gold Ablation (`multifile_ablation.py`)**: Splits multi-file gold diffs per `.py` file and marks `true_coupled_multifile = True` only if the empty patch fails, the full gold patch passes, and *every* individual single-file subset cleanly applies and fails `FAIL_TO_PASS`.
- **Byte-Exact Template & Compaction Slicing (`trajectory_formatter.py`, `compaction_slicer.py`)**: Guarantees `verify_prefix_equivalence == True` against `vllm_v0_19_1_gemma4.jinja` (continuous `<|turn>model` across tool chains, unmasked `<|channel>thought\n` after `<tool_response|>`, partition-of-unity disjoint slicing around the `14,336`-token compaction boundary).
- **Non-Clairvoyant Hygiene & Counterfactual Terse Augmentation (`onpolicy_core.py`, `terse_augmenter.py`, `dataset_builder.py`)**: Verifies every `edit_file(old_string)` appeared verbatim in prior paginated `read_file` buffers, applies `1.5×` critical-turn action weighting (`edit_file`, atomic `python3 - <<'PY'`, post-test-failure repair), and rejects terse-prompt augmentation whenever a trajectory references stripped paths or symbols before observing them via tools.

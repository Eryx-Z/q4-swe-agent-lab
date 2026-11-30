# Inference-Time Harness Optimization for Quantized 31B SWE Agents

While post-training modifies model weights, our controlled evaluations demonstrated that **inference-time harness design** accounts for as much — and on unseen repositories under tight wall-clock limits, *more* — end-to-end solve rate than offline LoRA fine-tuning.

This document summarizes the key harness mechanics, failure-mode forensics, and controlled ablation results implemented in `src/q4_swe_lab/harness/` and `configs/harness/`.

---

## 1. Action-Space Minimalism: The 5-Tool Contract

Starting from a 9-tool baseline (`run_command`, `read_file`, `edit_file`, `write_file`, `get_status`, `submit_patch`, plus 3 code-graph retrieval tools):

1. **Removing the 3 code-graph tools** eliminated noisy multi-KB graph dumps that accelerated context exhaustion without outperforming targeted `git grep -n`.
2. **Removing `write_file`** eliminated the single largest source of "fake patches" and `/tmp` path-traversal / workspace-scratch pollution (`26.0%` fake scratch-only patches on a 6-tool base variant dropped to `2.0%–8.0%` with 5 tools, and `0.0%` when paired with clean git-hygiene checks).
3. **Zero-cost inspection tools (`get_status`, `submit_patch`)**: Treating status inspection and patch submission as zero-budget tools while capping billable exploration calls (`35` calls, `7.5` min) encourages early editing (by tool call 12) and clean submission before wall-clock exhaustion.

The resulting minimal contract is enforced statically by [`prompt_audit.py`](../src/q4_swe_lab/harness/prompt_audit.py):

```yaml
tools:
  - run_command
  - read_file
  - edit_file
  - get_status
  - submit_patch
```

---

## 2. Lossy Token-Threshold Context Compaction Mechanics

In long multi-turn SWE runs, agent runtimes apply sliding/summarization compaction once prompt tokens cross a fixed threshold (e.g., `14,336` tokens, retaining the last `5` events).

**Critical Runtime Finding**: Standard text-only event summarizers iterate over `part.text` while **ignoring `part.function_call` and `part.function_response` parts**. Consequently:
- Every prior `read_file`, `edit_file`, and `run_command` output outside the retained window is silently dropped from the compacted summary.
- However, internal reasoning blocks (`Part(thought=True)`) *do* populate `part.text` when `include_thoughts: true` is set — making thought continuity vital for surviving compaction.
- In our `N=38` paired evaluation (`configs/harness/`), **`74%–76%` of trajectories triggered compaction at least once**.

**Harness Mitigations**:
1. **Always set `include_thoughts: true`** so reasoning state survives summarization and remains consistent with the Gemma 4 Jinja template.
2. **Post-Compaction State Refresh**: Prompt explicitly instructs `git status --short && git diff` before editing whenever earlier conversation history has been summarized.
3. **Static Prefix Pinning for vLLM APC**: Dynamic placeholders (`{problem_description}`, `{hints?}`) are strictly pinned at the very end of the system prompt (`audit_prompt_text`), maximizing vLLM Automatic Prefix Caching (APC) hits across turns before compaction.
4. **No Visible Prose on Tool-Calling Turns**: Keeping assistant tool-calling turns free of visible prose (`content=None`) preserves clean turn framing and avoids multi-turn prefix drift.

---

## 3. EditGuard: Breaking `edit_file` Retry Spirals

Trajectory forensics revealed a recurring failure mode on 31B quantized models: malformed or missing-parameter `edit_file` tool calls (`old_string` mismatch or missing mandatory parameter) caused agents to burn 4–8 consecutive turns retrying identical broken calls.

**EditGuard Rule** (embedded in [`system_5tool_editguard.md`](../configs/harness/prompts/system_5tool_editguard.md)):
- Prefer `edit_file` with a short, unambiguous `3–12` line `old_string`.
- If `edit_file` fails **once** with a missing-parameter error or **twice** on the same file, **never retry `edit_file` on that file** — immediately switch to an atomic inline `python3 - <<'PY'` script via `run_command`.
- Verify changes against at least one targeted existing repository test (`pytest -p no:anyio -q --tb=short tests/test_target.py -k ...`), while explicitly banning bare full-repo `pytest` sweeps.

Impact on 50-task ID benchmark (Base 31B, 5 tools):
- Solve rate: **`44.0% → 48.0%`** (`22/50 → 24/50`)
- `edit_file` error rate: **`7.2% → 5.9%`**

---

## 4. Controlled Sampling & Thinking-Budget Ablations

We constructed an orthogonal candidate suite under [`configs/harness/`](../configs/harness/) (`verify_orthogonal_sampling_ablation` enforces exact byte parity across non-ablated fields):

- **Temperature sweep at `tb=2048, top_k=64`**: `T ∈ {0.2, 0.6, 1.0}` (`sampling_t02_*`, `sampling_t06_*`, `sampling_t10_*`).
- **Thinking-budget & prompt-compression A/B (`N = 38` paired, `T=1.0, top_p=0.95, top_k=64`)**:
  - `B2` (`system_5tool_fast_compound.md`, `tb=2048`, `max_out=6144`): Aggressive batched compound commands and shorter per-turn thinking cap.
  - `G1` (`system_5tool_editguard.md`, `tb=3584`, `max_out=8192`): Full EditGuard 5-tool prompt with generous per-turn thinking budget.
  - `G2` (`system_5tool_compact.md`, `<= 4.2 KB`, `tb=3584`, `max_out=8192`): Concise high-density prompt variant for reduced prefix cost.

### Paired `N = 38` A/B Results (`24` Hard Disjoint + `14` Compaction-Heavy Tasks)

| Metric | `B2` (`tb=2048`, Compound Prompt) | `G1` (`tb=3584`, EditGuard Prompt) | Delta (`G1 - B2`) |
| :--- | :---: | :---: | :---: |
| Raw Solved (`N=38`) | `18 / 38` (`47.4%`) | **`19 / 38` (`50.0%`)** | `+1` (`+2.6 pp`) |
| **Wall-Clock Capped `@420s`** | `6 / 38` (`15.8%`) | **`9 / 38` (`23.7%`)** | **`+3` (`+50%` rel.)** |
| **Token-Budget Capped `@420s`** | `11 / 38` | **`14 / 38`** | **`+3`** |
| Compaction Triggered (`>=14.3K`) | `28 / 38` (`74%`) | `29 / 38` (`76%`) | `+1` |
| Empty Patches | `7 / 38` | **`2 / 38`** | **`-5`** |
| `edit_file` Error Rate (`missing_param`) | `6.1%` (`mp=30`) | **`5.4%` (`mp=18`)** | **`-0.7 pp` (`-40% mp`)** |
| Mean Completion Tokens | `7,213.7` | **`6,602.4`** | **`-611.3` (`-8.5%`)** |
| Projected 120-Task Batch Runtime | `11.37 h` | **`10.40 h`** | **`-0.97 h`** |

**Core Insight**: Reducing `thinking_budget` from `3584` to `2048` is a **false economy** on hard SWE tasks. Truncated thinking produces under-verified hypotheses, driving extra edit-test-retry turns (`missing_param` errors rose `18 → 30`, empty patches `2 → 7`) and **higher** total token consumption (`7,214` vs. `6,602`). Giving the model sufficient reasoning headroom (`tb=3584`) enables one-shot root-cause localization, cutting end-to-end wall-clock runtime by `~8.5%` while boosting `@420s` solve rate by `+50%` relative.

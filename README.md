# LIMBO: LLM-Guided Interpretable Mechanism-Calibrated Bayesian Optimization

Official implementation of **LIMBO: LLM-Guided Interpretable Mechanism-Calibrated Bayesian Optimization** (AAAI). [arXiv:2612.06880](https://arxiv.org/abs/2612.06880)

LIMBO couples Bayesian optimization and interpretability through a closed feedback loop:
1. **LLM-Guided Mechanism Features**: An LLM translates task context, variable semantics, and observations into executable raw-space mechanistic basis functions $\phi(x)$, which are locally validated and standardized on an input-only reference set $X_{\mathrm{ref}}$.
2. **Joint Mechanism-Residual GP**: A semi-parametric GP surrogate $f(x) = \mu_0 + \tilde{\phi}(x)^\top \theta + h(x)$ jointly infers posterior mechanism coefficients $\theta$ and a Matérn-5/2 ARD residual GP $h(x)$, automatically downweighting unsupported hypotheses.
3. **Divergence-Aware Acquisition**: A KL-guided UCB acquisition function compares the full posterior $Q_x$ against the mechanism-only posterior $P_x^{\mathrm{mech}}$ to sample regions where the proposed mechanism disagrees with data, feeding posterior diagnostics back to the LLM to revise the mechanism features.

---

## Repository Layout

```text
LIMBO/
├── limbo/
│   ├── main_loop.py        # Unified CLI entry point
│   ├── s_model.py          # Three-stage mechanism-residual GP surrogate
│   ├── acf.py              # KL-guided UCB acquisition function
│   ├── code_gen.py         # LLM feature extraction, validation, and repair
│   ├── llm_client.py       # OpenAI-compatible chat client
│   ├── schemas.py          # Run configuration and artifact schemas
│   ├── result_io.py        # Artifact persistence and logging
│   ├── utils.py            # Shared tensor and Sobol utilities
│   └── task/               # All 20 benchmark tasks from the paper
├── scripts/
│   └── download_yahpo_data.sh
├── .env.example            # Template for LLM API credentials and model settings
├── requirements.txt        # Core + Synthetic benchmarks
├── requirements-hpo.txt    # Optional: YAHPO Gym HPO benchmarks
├── requirements-chem.txt   # Optional: Olympus chemistry benchmarks
└── LICENSE
```

---

## Installation

Python 3.10 is recommended (tested with Python 3.10.18, PyTorch 2.8.0, BoTorch 0.15.1, GPyTorch 1.14).

### 1. Core & Synthetic Benchmarks

```bash
conda create -n limbo python=3.10 -y
conda activate limbo
pip install -r requirements.txt
```

### 2. Optional: HPO Benchmarks (YAHPO Gym)

```bash
pip install -r requirements-hpo.txt
bash scripts/download_yahpo_data.sh data/yahpo_data
```

Alternatively, point LIMBO to an existing `yahpo_data` checkout via `LIMBO_YAHPO_DATA_DIR` or `--yahpo-data-dir`.

### 3. Optional: Chemistry Benchmarks (Olympus)

```bash
pip install -r requirements-chem.txt
```

---

## LLM Configuration

LIMBO works with **any OpenAI-compatible Chat Completions endpoint** (e.g., OpenAI, DeepSeek, Alibaba Cloud DashScope / Qwen, local vLLM / Ollama, OpenRouter, or Gemini's OpenAI-compatible API). No API keys or private endpoints are bundled in this repository.

You must provide three settings before running LIMBO:
- `LIMBO_LLM_BASE_URL`: OpenAI-compatible API base URL
- `LIMBO_LLM_API_KEY`: your API key (for local vLLM/Ollama without auth, use `EMPTY`)
- `LIMBO_LLM_MODEL`: target model name

### Option 1: `.env` File (Recommended)

Copy the template file and edit it with your own endpoint, key, and model:

```bash
cp .env.example .env
```

`limbo/main_loop.py` automatically loads `.env` from the current directory or repository root (`.env` is gitignored so your credentials are never committed).

### Option 2: Shell Environment Variables

Linux / macOS:

```bash
export LIMBO_LLM_BASE_URL="https://api.openai.com/v1"
export LIMBO_LLM_API_KEY="your-api-key"
export LIMBO_LLM_MODEL="gpt-4o"
```

Windows PowerShell:

```powershell
$env:LIMBO_LLM_BASE_URL = "https://api.openai.com/v1"
$env:LIMBO_LLM_API_KEY  = "your-api-key"
$env:LIMBO_LLM_MODEL    = "gpt-4o"
```

### Option 3: CLI Overrides

You can override the base URL or model per run without changing `.env` (priority: **CLI flags > shell environment variables > `.env`**; keep `LIMBO_LLM_API_KEY` in your environment or `.env`):

```bash
python -m limbo.main_loop --task rosenbrock_dim2 \
  --llm-base-url https://api.deepseek.com/v1 \
  --llm-model deepseek-chat
```

### Provider Examples

| Provider | `LIMBO_LLM_BASE_URL` | Example `LIMBO_LLM_MODEL` |
|---|---|---|
| OpenAI | `https://api.openai.com/v1` | `gpt-4o` |
| DeepSeek | `https://api.deepseek.com/v1` | `deepseek-chat` |
| DashScope (Qwen) | `https://dashscope.aliyuncs.com/compatible-mode/v1` | `qwen3-32b` |
| Local vLLM / Ollama | `http://localhost:8000/v1` | `Qwen3-32B` (`LIMBO_LLM_API_KEY=EMPTY`) |
| Google Gemini (OpenAI-compat) | `https://generativelanguage.googleapis.com/v1beta/openai/` | `gemini-2.5-flash` |

> **Compatibility notes:** Standard OpenAI-compatible endpoints receive standard Chat Completions parameters only. Vendor-specific fields (such as `enable_thinking`, `top_k`, `min_p`, `repetition_penalty` for Qwen / DashScope / local vLLM, or `thinking` for DeepSeek) are attached only when matching that provider (or when `--llm-enable-thinking` is passed), with automatic fallback to standard OpenAI parameters if an endpoint returns HTTP 400. Saved logs and `run_config_snapshot.json` automatically redact `LIMBO_LLM_API_KEY`.

---

## Configuration options

Combine these flags as needed. Use `python -m limbo.main_loop --help` for the full list.

| Option | Behavior |
|---|---|
| `--initial-design` | Choose `sobol` or Latin hypercube sampling (`lhs`). |
| `--dimension-budget` | Use the budgets below. Explicit `--initial-points` and `--rounds` take precedence. |
| `--provider-defaults` | Leave decoding parameters to the LLM provider. |
| `--sqrt-beta` | Use a fixed UCB multiplier of $\sqrt{\beta}$ instead of a decaying multiplier. |
| `--raw-kl` | Use KL directly instead of `log1p(KL)`. |
| `--lambda-decay` | Choose `none`, `linear`, `cosine`, or `harmonic` ($\lambda_0/t$). |
| `--adam-only` | Run multi-start Adam without extra restarts or evolutionary refinement. |

LIMBO executes generated Python locally. Use a trusted endpoint and an isolated environment without unrelated credentials.

## Quick Start

List all 20 supported benchmarks from the paper:

```bash
python -m limbo.main_loop --list-tasks
```

Run a fast 2-round verification on a synthetic task:

```bash
python -m limbo.main_loop \
  --task rosenbrock_dim2 \
  --seeds 0 \
  --initial-points 6 \
  --rounds 2 \
  --fit-steps 100 \
  --feature-ref-points 512 \
  --acq-restarts 4 \
  --acq-init-candidates 32 \
  --acq-steps 100 \
  --result-root results \
  --result-group quickstart
```

Run an HPO task (requires `requirements-hpo.txt` and `yahpo_data`):

```bash
python -m limbo.main_loop \
  --task iaml_glmnet_auc_dim2 \
  --yahpo-data-dir data/yahpo_data \
  --seeds 0 \
  --initial-points 6 \
  --rounds 10
```

Run a chemistry task (requires `requirements-chem.txt`):

```bash
python -m limbo.main_loop \
  --task alkox \
  --seeds 0 \
  --initial-points 10 \
  --rounds 20
```

---

## Benchmarks Included (20 Paper Tasks)

| Group | Task Name | Dim | Objective | Dimension Budget (Init + Rounds) |
|---|---|---:|---|---:|
| Synthetic | `ackley_dim6` | 6 | Maximize negated Ackley | 15 + 25 |
| Synthetic | `hartmann_dim3` | 3 | Maximize Hartmann-3D | 8 + 12 |
| Synthetic | `schwefel_dim6` | 6 | Maximize negated Schwefel | 15 + 25 |
| Synthetic | `rosenbrock_dim2` | 2 | Maximize negated Rosenbrock | 6 + 10 |
| Synthetic | `levy_dim2` | 2 | Maximize negated Levy | 6 + 10 |
| Synthetic | `griewank_dim2` | 2 | Maximize negated Griewank | 6 + 10 |
| HPO | `iaml_glmnet_auc_dim2` | 2 | Maximize AUC | 6 + 10 |
| HPO | `iaml_glmnet_f1_dim2` | 2 | Maximize F1 | 6 + 10 |
| HPO | `iaml_rpart_auc_dim4` | 4 | Maximize AUC | 10 + 20 |
| HPO | `iaml_rpart_f1_dim4` | 4 | Maximize F1 | 10 + 20 |
| HPO | `rbv2_ranger_acc_dim4` | 4 | Maximize Acc | 10 + 20 |
| HPO | `rbv2_ranger_bac_dim4` | 4 | Maximize BAcc | 10 + 20 |
| HPO | `svm_acc_dim3` | 3 | Maximize Acc | 8 + 12 |
| HPO | `svm_bac_dim3` | 3 | Maximize BAcc | 8 + 12 |
| HPO | `rbv2_super_acc_dim30` | 30 | Maximize Acc | 50 + 70 |
| HPO | `rbv2_super_bac_dim30` | 30 | Maximize BAcc | 50 + 70 |
| Chemistry | `alkox` | 4 | Maximize reaction rate | 10 + 20 |
| Chemistry | `snar` | 4 | Minimize impurity | 10 + 20 |
| Chemistry | `photo_wf3` | 4 | Minimize degradation | 10 + 20 |
| Chemistry | `photo_pce10` | 4 | Minimize degradation | 10 + 20 |

The Super tasks expose 30 variables and use the largest budget (50 + 70). Olympus 0.0.1b0 may warn about Alkox bounds. LIMBO uses the ranges in the bundled Alkox data, which differ from the package metadata.

Defaults in `limbo/main_loop.py` are `fit-steps=1000`, `fit-lr=0.05`, `feature-ref-points=5000`, `beta-ucb=2.0`, `lambda-kl=0.05`, `acq-restarts=12`, `acq-steps=1000`, and `acq-lr=0.05`.

---

## Output Layout

Each run saves artifacts under `results/<task>/<group>/seed_<seed>/`:

- `config/run_config_snapshot.json`: run configuration with redacted credentials.
- `data/initial_dataset.json`, `history_dataset.json`, `final_dataset.json`, `seed_manifest.json`.
- `llm/round_*/feature_code.py`, `llm/final_stage/final_feature_code.py`: validated mechanistic basis functions.
- `model/round_*_fit_summary.json`, `model/final_fit_summary.json`: posterior summaries for mechanism coefficients and residual GP.
- `optimization/round_*_suggested_experiment.json`, `optimization/final_recommendation.json`.

---

## Citation

If you find LIMBO useful in your research, please cite:

```bibtex
@misc{hou2026limbo,
  title         = {{LIMBO}: {LLM}-Guided Interpretable Mechanism-Calibrated Bayesian Optimization},
  author        = {Hou, Mingyuan and Zhai, Qiaozhu and Zhang, Wenkai and Zhu, Yuhang and Pei, Hongbin and Li, Haozhe and Guan, Xiaohong},
  year          = {2026},
  eprint        = {2612.06880},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.06880}
}
```

---

## License

This project is released under the [MIT License](LICENSE).

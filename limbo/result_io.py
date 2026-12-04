from __future__ import annotations

"""Directory layout, artifact writing, and lightweight logging utilities."""

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import torch

from limbo.schemas import RunConfig, RunSnapshot

def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path

def save_json(path: Path, payload: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
        file.write("\n")

def save_text(path: Path, content: str) -> None:
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as file:
        file.write(content)
        if content and not content.endswith("\n"):
            file.write("\n")

def save_torch(path: Path, payload: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    torch.save(payload, path)

def mask_api_key(api_key: str) -> str:
    if not api_key:
        return ""
    return "<redacted>"

class DualLogger:

    def __init__(self, path: Path, prefix: str = "[LIMBO]") -> None:
        self.path = path
        self.prefix = prefix

    def log(self, message: str) -> None:
        line = f"{self.prefix} {message}"
        print(line, flush=True)
        try:
            if hasattr(sys.stdout, "flush"):
                sys.stdout.flush()
            if hasattr(sys.stdout, "fileno"):
                os.fsync(sys.stdout.fileno())
        except OSError:
            pass

    def section(self, title: str) -> None:
        self.log(f"===== {title} =====")

def prepare_run_directories(result_root: str | Path, task_name: str, result_group: str, seed: int) -> RunSnapshot:
    seed_root = ensure_dir(Path(result_root) / task_name / result_group / f"seed_{seed}")

    for path in seed_root.iterdir():
        if path.is_dir() and (
            path.name in {"config", "data", "simple_data", "llm", "model", "optimization", "logs"}
            or path.name.startswith("run_")
        ):
            shutil.rmtree(path, ignore_errors=True)

    return RunSnapshot(
        seed_root=seed_root,
        config_dir=ensure_dir(seed_root / "config"),
        data_dir=ensure_dir(seed_root / "data"),
        simple_data_dir=ensure_dir(seed_root / "simple_data"),
        llm_dir=ensure_dir(seed_root / "llm"),
        model_dir=ensure_dir(seed_root / "model"),
        optimization_dir=ensure_dir(seed_root / "optimization"),
        logs_dir=ensure_dir(seed_root / "logs"),
    )

def build_round_paths(snapshot: RunSnapshot, round_index: int) -> dict[str, Path]:
    round_name = f"round_{round_index:02d}"
    llm_dir = ensure_dir(snapshot.llm_dir / round_name)
    return {
        "llm_context": llm_dir / "llm_context.json",
        "artifact": llm_dir / "artifact.json",
        "code": llm_dir / "feature_code.py",
        "llm_response": llm_dir / "llm_response.txt",
        "llm_reasoning": llm_dir / "llm_reasoning.txt",
        "fit_summary": snapshot.model_dir / f"{round_name}_fit_summary.json",
        "model_package": snapshot.model_dir / f"{round_name}_model_package.pt",
        "acquisition_trace": snapshot.optimization_dir / f"{round_name}_acquisition_trace.json",
        "suggested_experiment": snapshot.optimization_dir / f"{round_name}_suggested_experiment.json",
        "dataset_after": snapshot.data_dir / f"{round_name}_dataset_after.json",
        "fit_log": snapshot.logs_dir / f"{round_name}_model_fit.log",
    }

def build_final_stage_paths(snapshot: RunSnapshot) -> dict[str, Path]:
    final_dir = ensure_dir(snapshot.llm_dir / "final_stage")
    return {
        "llm_context": final_dir / "final_llm_context.json",
        "artifact": final_dir / "final_artifact.json",
        "code": final_dir / "final_feature_code.py",
        "llm_response": final_dir / "final_llm_response.txt",
        "llm_reasoning": final_dir / "final_llm_reasoning.txt",
        "fit_summary": snapshot.model_dir / "final_fit_summary.json",
        "model_package": snapshot.model_dir / "final_model_package.pt",
        "model_summary": snapshot.model_dir / "final_model_summary.json",
        "final_recommendation": snapshot.optimization_dir / "final_recommendation.json",
        "fit_log": snapshot.logs_dir / "final_stage_model_fit.log",
    }

def save_run_config_snapshot(snapshot: RunSnapshot, config: RunConfig, seed: int) -> Path:
    path = snapshot.config_dir / "run_config_snapshot.json"
    save_json(
        path,
        {
            "artifact_type": "limbo_run_config_snapshot",
            "format_version": 1,
            "seed": seed,
            "result_group": config.result_group,
            "config": config.to_dict(mask_secrets=True),
            "output_dir": str(snapshot.seed_root),
        },
    )
    return path

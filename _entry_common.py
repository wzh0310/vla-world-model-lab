#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""配置驱动入口的共用工具（各算法仓同构）。

职责
----
1. 加载 ``configs/default.yaml``，支持 ``--config`` 指向任意配置；
2. 展开 ``${ENV_VAR}`` 路径占位符（环境变量优先，未设置时按仓库相对位置推导）；
3. 用 ``--set 点分路径=值`` 覆盖配置，便于临时调参而不改文件；
4. 把 paths 段写回环境变量，供底层脚本读取；
5. 按配置拼出底层命令并执行（``--dry-run`` 只打印）。

设计原则：入口只做分发与参数注入，不复制任何训练/评估逻辑。
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent
# 四个仓库并列放在同一个工作目录下，故父目录即工作目录。
WORKSPACE_ROOT = REPO_ROOT.parent

PLACEHOLDERS = {
    "REPO_ROOT": str(REPO_ROOT),
    "WORKSPACE_ROOT": str(WORKSPACE_ROOT),
    "STUDIO_LAB_ROOT": str(WORKSPACE_ROOT / "mujoco-studio-lab"),
    "POLICY_ZOO_ROOT": str(WORKSPACE_ROOT / "embodied-policy-zoo"),
    "WMLAB_ROOT": str(WORKSPACE_ROOT / "vla-world-model-lab"),
    "PORTFOLIO_ROOT": str(WORKSPACE_ROOT / "embodied-portfolio"),
    "OUTPUTS_DIR": str(WORKSPACE_ROOT / "outputs"),
    "OPENVLA_MODEL_DIR": str(WORKSPACE_ROOT / "models" / "openvla-7b"),
    "VLA_DATASET_DIR": str(WORKSPACE_ROOT / "datasets" / "vla_pushcube_25" / "v1.0"),
}

_ENV_RE = re.compile(r"\$\{([A-Z][A-Z0-9_]*)\}")


def _expand_str(text: str) -> str:
    def repl(match):
        key = match.group(1)
        return os.environ.get(key) or PLACEHOLDERS.get(key, match.group(0))
    return _ENV_RE.sub(repl, text)


def expand(obj):
    """递归展开字符串中的 ${ENV_VAR} 占位符。"""
    if isinstance(obj, str):
        return _expand_str(obj)
    if isinstance(obj, dict):
        return {key: expand(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [expand(item) for item in obj]
    return obj


def load_config(path=None):
    """返回 (配置字典, 配置文件绝对路径)。默认 configs/default.yaml。"""
    target = Path(path) if path else REPO_ROOT / "configs" / "default.yaml"
    if not target.is_absolute():
        target = REPO_ROOT / target
    if not target.is_file():
        raise SystemExit(f"[config] 配置文件不存在: {target}")
    with target.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise SystemExit(f"[config] 配置文件顶层必须是字典: {target}")
    return data, target


def coerce(raw: str):
    """把命令行的字符串值转成 bool / int / float / str。"""
    low = raw.lower()
    if low in ("true", "yes"):
        return True
    if low in ("false", "no"):
        return False
    if low in ("none", "null"):
        return None
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw


def apply_override(cfg: dict, key_path: str, value) -> None:
    """按点分路径覆盖嵌套字段，路径必须已存在，防止拼错参数被静默忽略。"""
    parts = key_path.split(".")
    node = cfg
    for part in parts[:-1]:
        if part not in node or not isinstance(node[part], dict):
            raise SystemExit(f"[config] 覆盖路径不存在: {key_path}")
        node = node[part]
    node[parts[-1]] = value


def export_paths(cfg: dict) -> dict:
    """把 paths 段展开后写入环境变量，底层脚本无需知道 YAML 位置。"""
    paths = expand(cfg.get("paths") or {})
    for key, value in paths.items():
        if isinstance(value, (str, int, float)):
            os.environ[str(key).upper()] = str(value)
    return paths


def build_command(spec: dict) -> list:
    """把 {script, args} 配置转成 argv。"""
    script = spec.get("script")
    if not script:
        raise SystemExit("[config] 任务段缺少 script 字段")
    target = Path(script)
    if not target.is_absolute():
        target = REPO_ROOT / target
    cmd = [sys.executable, str(target)] if spec.get("python", True) else [str(target)]
    for name, value in (spec.get("args") or {}).items():
        if value is None:
            continue
        if isinstance(value, bool):
            if value:
                cmd.append(f"--{name}")
            continue
        if isinstance(value, list):
            for item in value:
                cmd.extend([f"--{name}", str(item)])
            continue
        cmd.append(f"--{name}={value}")
    return cmd


def run_spec(spec: dict, dry_run: bool = False) -> int:
    cmd = build_command(spec)
    env = os.environ.copy()
    for key, value in (spec.get("env") or {}).items():
        env[str(key).upper()] = str(value)
    print("[run]", " ".join(cmd), flush=True)
    if dry_run:
        return 0
    return subprocess.call(cmd, cwd=str(REPO_ROOT), env=env)


def parse_common_args(description: str, default_task: str,
                      default_config: str = "configs/default.yaml") -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--config", default=default_config,
                    help="YAML 配置路径（相对仓库根或绝对路径）")
    ap.add_argument("--task", default=default_task,
                    help="要执行的配置段名（默认 %(default)s）")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="覆盖配置字段，可多次，支持点分路径，如 train.args.steps=100")
    ap.add_argument("--dry-run", action="store_true",
                    help="只打印底层命令，不执行")
    return ap.parse_args()


def dispatch(description: str, default_task: str,
             default_config: str = "configs/default.yaml") -> int:
    args = parse_common_args(description, default_task, default_config)
    cfg, cfg_path = load_config(args.config)
    for item in args.set:
        if "=" not in item:
            raise SystemExit(f"[config] --set 需要 KEY=VALUE 形式: {item}")
        key, raw = item.split("=", 1)
        apply_override(cfg, key.strip(), coerce(raw.strip()))
    export_paths(cfg)
    spec = expand(cfg.get(args.task))
    if not isinstance(spec, dict):
        raise SystemExit(
            f"[config] 任务段 {args.task!r} 不存在或不是字典（配置: {cfg_path}）"
        )
    return run_spec(spec, dry_run=args.dry_run)

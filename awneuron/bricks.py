"""Built-in cognitive neurons backed by the 7 aw* cognitive bricks.

Each neuron lazily probes its backing brick (`awpredict`, `awm`, `awgraph`,
`awgit`, `awrecurse`, `awrepl`, `awrise`) and fails soft with structured
diagnostics if a brick is not installed on the current host.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from awneuron.adversarial import AdversarialFuzzNeuron
from awneuron.swarm import BaseNeuron, NeuronResult

logger = logging.getLogger("awneuron.bricks")


def _run_cli(
    cmd: list[str],
    *,
    cwd: str | None = None,
    timeout: float = 3.0,
) -> tuple[int, str, str]:
    """Execute a short local brick CLI command with explicit UTF-8 decoding."""
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("CLI %s failed: %s", cmd[0] if cmd else "?", exc)
        return -1, "", str(exc)


def _read_wm_fast_url() -> str:
    env_url = (os.environ.get("AITHER_WM_FAST_URL") or "").strip()
    if env_url:
        return env_url.rstrip("/")
    override = (os.environ.get("AWSETTINGS_WORLD_MODEL_FILE") or "").strip()
    cfg_path = (
        Path(override).expanduser() if override else (Path.home() / ".aither" / "world-model.json")
    )
    if cfg_path.is_file():
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and raw.get("fast_url"):
                return str(raw["fast_url"]).strip().rstrip("/")
        except (OSError, ValueError) as exc:
            logger.debug("world-model.json read skipped: %s", exc)
    return "http://127.0.0.1:8129"


class WorldModelNeuron(BaseNeuron):
    """Probes AWWM v2 fast plane / awpredict 0.3.0 readiness and risk posture."""

    name = "world_model"
    brick = "awpredict"
    description = "Query AWWM v2 fast world-model plane and awpredict engine status"
    budget_s = 2.0
    always_fire = True

    async def fire(self, query: str, **kwargs: Any) -> NeuronResult:
        del query
        t0 = time.perf_counter()
        base_url = str(kwargs.get("wm_fast_url") or _read_wm_fast_url()).rstrip("/")
        has_pkg = importlib.util.find_spec("awpredict") is not None

        def _probe() -> dict[str, Any]:
            from urllib.parse import urlsplit

            parts = urlsplit(base_url)
            if parts.scheme not in ("http", "https") or not parts.netloc:
                raise ValueError(f"unsupported world-model URL scheme: {base_url!r}")
            req = urllib.request.Request(
                f"{base_url}/health",
                headers={"Accept": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=1.2) as resp:
                parsed = json.loads(resp.read().decode("utf-8", errors="replace"))
                if not isinstance(parsed, dict):
                    raise TypeError(
                        f"expected JSON object from /health, got {type(parsed).__name__}"
                    )
                return parsed

        try:
            health = await asyncio.to_thread(_probe)
            dt = (time.perf_counter() - t0) * 1000.0
            rollouts = health.get("rollout_count", 0)
            ver = health.get("awpredict_version", "unknown")
            dev = health.get("device", "unknown")
            summary = (
                f"AWWM v2 fast plane LIVE at {base_url} "
                f"(awpredict={ver}, device={dev}, rollouts={rollouts})"
            )
            return NeuronResult(
                neuron=self.name,
                brick=self.brick,
                content=summary,
                relevance=0.85,
                latency_ms=dt,
                source=base_url,
                metadata={"health": health, "awpredict_installed": has_pkg},
            )
        except (OSError, TypeError, ValueError, urllib.error.URLError) as exc:
            dt = (time.perf_counter() - t0) * 1000.0
            logger.debug("WorldModelNeuron HTTP probe skipped (%s): %s", base_url, exc)
            if has_pkg:
                return NeuronResult(
                    neuron=self.name,
                    brick=self.brick,
                    content="awpredict installed locally (offline mode; fast plane unreachable)",
                    relevance=0.45,
                    latency_ms=dt,
                    source="local-awpredict",
                    metadata={"awpredict_installed": True, "fast_url": base_url},
                )
            return NeuronResult(
                neuron=self.name,
                brick=self.brick,
                content="",
                relevance=0.0,
                latency_ms=dt,
                ok=True,
                source="unavailable",
                metadata={"awpredict_installed": False},
            )


class MemoryNeuron(BaseNeuron):
    """Recalls scoped facts and dynamics from awm (Aither World Memory)."""

    name = "memory"
    brick = "awm"
    description = "Recall scoped facts and transition priors from awm"
    budget_s = 2.5
    keywords = ("remember", "recall", "history", "prior", "previous", "memory", "decision", "why")

    async def fire(self, query: str, **kwargs: Any) -> NeuronResult:
        t0 = time.perf_counter()
        db_path = kwargs.get("awm_db") or os.environ.get("AWM_DB_PATH")
        scope_str = str(kwargs.get("scope") or "default:user:project")

        def _query() -> tuple[list[str], str]:
            try:
                import awm  # type: ignore[import-not-found]
            except ImportError:
                return [], ""
            target_db = Path(db_path) if db_path else (Path.home() / ".aither" / "awm.db")
            if not target_db.is_file():
                return [], ""
            try:
                store = awm.MemoryStore(str(target_db))
            except Exception as exc:  # noqa: BLE001 - report unreadable/compat DB honestly
                return [], f"{type(exc).__name__}: {exc}"
            try:
                scope = awm.Scope.parse(scope_str) if hasattr(awm, "Scope") else None
                if scope is None:
                    return [], ""
                rows = store.recall(scope, query=query, limit=5)
                if not rows:
                    stop = set(self.keywords) | {
                        "the", "and", "for", "with", "that", "this", "from", "what",
                        "where", "when", "about", "into", "does", "have", "were",
                    }
                    tokens = {
                        tok
                        for tok in re.findall(r"[a-z0-9_]{3,}", query.lower())
                        if tok not in stop
                    }
                    if tokens:
                        candidates = store.recall(scope, query=None, limit=50)
                        scored = []
                        for row in candidates or []:
                            hay = (
                                f"{getattr(row, 'key', '')} "
                                f"{getattr(row, 'value', '') or getattr(row, 'content', '')}"
                            ).lower()
                            hits = sum(1 for t in tokens if t in hay)
                            if hits > 0:
                                scored.append((hits, row))
                        scored.sort(key=lambda pair: pair[0], reverse=True)
                        rows = [row for _, row in scored[:5]]
                out: list[str] = []
                for row in rows or []:
                    val = getattr(row, "content", None) or getattr(row, "value", None) or str(row)
                    out.append(f"- {str(val)[:180]}")
                return out, ""
            except Exception as exc:  # noqa: BLE001 - report recall/compat error honestly
                return [], f"{type(exc).__name__}: {exc}"
            finally:
                store.close()

        lines, err = await asyncio.to_thread(_query)
        dt = (time.perf_counter() - t0) * 1000.0
        if err:
            return NeuronResult(
                neuron=self.name,
                brick=self.brick,
                content="",
                relevance=0.0,
                latency_ms=dt,
                ok=False,
                source="awm",
                error=err,
                metadata={"hits": 0},
            )
        return NeuronResult(
            neuron=self.name,
            brick=self.brick,
            content="\n".join(lines),
            relevance=0.8 if lines else 0.0,
            latency_ms=dt,
            source="awm",
            metadata={"hits": len(lines)},
        )


class CodeGraphNeuron(BaseNeuron):
    """Queries awgraph for symbol definitions, callers, and blast radius."""

    name = "code_graph"
    brick = "awgraph"
    description = "Query awgraph call-graph symbols and callers"
    budget_s = 3.0
    keywords = ("function", "class", "caller", "callers", "symbol", "refactor", "code", "import")

    async def fire(self, query: str, **kwargs: Any) -> NeuronResult:
        t0 = time.perf_counter()
        cwd = str(kwargs.get("cwd") or os.getcwd())
        exe = shutil.which("awgraph")
        if not exe:
            return NeuronResult(
                neuron=self.name,
                brick=self.brick,
                content="",
                relevance=0.0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                source="awgraph-missing",
            )
        rc, out, _ = await asyncio.to_thread(
            _run_cli,
            [exe, "query", query[:120], "--path", cwd, "-k", "5"],
            cwd=cwd,
            timeout=2.5,
        )
        dt = (time.perf_counter() - t0) * 1000.0
        if rc != 0 or not out:
            return NeuronResult(
                neuron=self.name,
                brick=self.brick,
                content="",
                relevance=0.0,
                latency_ms=dt,
                source="awgraph",
            )
        return NeuronResult(
            neuron=self.name,
            brick=self.brick,
            content=out[:1000],
            relevance=0.78,
            latency_ms=dt,
            source="awgraph",
        )


class GitContextNeuron(BaseNeuron):
    """Captures active worktree status and awgit leases before edits."""

    name = "git_context"
    brick = "awgit"
    description = "Inspect awgit worktree state, active leases, and modified paths"
    budget_s = 2.5
    keywords = ("git", "commit", "branch", "diff", "merge", "pr", "lease", "worktree", "edit")

    async def fire(self, query: str, **kwargs: Any) -> NeuronResult:
        del query
        t0 = time.perf_counter()
        cwd = str(kwargs.get("cwd") or os.getcwd())
        exe = shutil.which("awgit")
        source = "awgit" if exe else "git"
        if exe:
            rc, out, _ = await asyncio.to_thread(_run_cli, [exe, "state"], cwd=cwd, timeout=2.0)
            if rc != 0 or not out:
                source = "git"
                rc, out, _ = await asyncio.to_thread(
                    _run_cli, ["git", "status", "-sb"], cwd=cwd, timeout=2.0
                )
        else:
            rc, out, _ = await asyncio.to_thread(
                _run_cli, ["git", "status", "-sb"], cwd=cwd, timeout=2.0
            )
        dt = (time.perf_counter() - t0) * 1000.0
        if rc != 0 or not out:
            return NeuronResult(
                neuron=self.name,
                brick=self.brick,
                content="",
                relevance=0.0,
                latency_ms=dt,
                source=source,
            )
        return NeuronResult(
            neuron=self.name,
            brick=self.brick,
            content=out[:800],
            relevance=0.7,
            latency_ms=dt,
            source=source,
        )


class RecurseNeuron(BaseNeuron):
    """Reports awrecurse availability and handles oversized file queries."""

    name = "recurse"
    brick = "awrecurse"
    description = "Recursive chunked inspection for large logs and documents"
    budget_s = 3.0
    keywords = ("log", "dump", "large file", "transcript", "jsonl", "recurse", "chunk")

    async def fire(self, query: str, **kwargs: Any) -> NeuronResult:
        t0 = time.perf_counter()
        has_pkg = importlib.util.find_spec("awrecurse") is not None
        target_file = kwargs.get("target_file")
        if not has_pkg:
            return NeuronResult(
                neuron=self.name,
                brick=self.brick,
                content="",
                relevance=0.0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                source="awrecurse-missing",
            )
        if target_file and Path(str(target_file)).is_file():
            p = Path(str(target_file))
            size_kb = p.stat().st_size / 1024.0
            return NeuronResult(
                neuron=self.name,
                brick=self.brick,
                content=f"awrecurse ready for {p.name} ({size_kb:.1f} KiB) on query: {query[:80]}",
                relevance=0.65,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                source="awrecurse",
            )
        return NeuronResult(
            neuron=self.name,
            brick=self.brick,
            content="awrecurse installed and ready for oversized-file chunked queries",
            relevance=0.3,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            source="awrecurse",
        )


class ReplProbeNeuron(BaseNeuron):
    """Reports persistent awrepl session availability for live Python probes."""

    name = "repl_probe"
    brick = "awrepl"
    description = "Persistent Python REPL session readiness (awrepl)"
    budget_s = 2.0
    keywords = ("python", "repl", "inspect", "calculate", "eval", "dataframe", "script", "verify")

    async def fire(self, query: str, **kwargs: Any) -> NeuronResult:
        del query, kwargs
        t0 = time.perf_counter()
        has_pkg = importlib.util.find_spec("awrepl") is not None
        exe = shutil.which("awrepl")
        dt = (time.perf_counter() - t0) * 1000.0
        if not has_pkg and not exe:
            return NeuronResult(
                neuron=self.name,
                brick=self.brick,
                content="",
                relevance=0.0,
                latency_ms=dt,
                source="awrepl-missing",
            )
        return NeuronResult(
            neuron=self.name,
            brick=self.brick,
            content="awrepl persistent Python REPL available for live state inspection",
            relevance=0.4,
            latency_ms=dt,
            source="awrepl",
        )


class RoutineNeuron(BaseNeuron):
    """Reads active scheduled wakes and verdicts from awrise (routines)."""

    name = "routines"
    brick = "awrise"
    description = "Inspect scheduled wakes, routines, and last verdicts via awrise"
    budget_s = 2.5
    keywords = ("schedule", "cron", "wake", "routine", "timer", "periodic", "awrise", "awroutine")

    async def fire(self, query: str, **kwargs: Any) -> NeuronResult:
        del query
        t0 = time.perf_counter()
        cwd = str(kwargs.get("cwd") or os.getcwd())
        exe = shutil.which("awrise")
        if not exe:
            return NeuronResult(
                neuron=self.name,
                brick=self.brick,
                content="",
                relevance=0.0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                source="awrise-missing",
            )
        rc, out, _ = await asyncio.to_thread(_run_cli, [exe, "list"], cwd=cwd, timeout=2.0)
        dt = (time.perf_counter() - t0) * 1000.0
        if rc != 0 or not out:
            return NeuronResult(
                neuron=self.name,
                brick=self.brick,
                content="",
                relevance=0.0,
                latency_ms=dt,
                source="awrise",
            )
        return NeuronResult(
            neuron=self.name,
            brick=self.brick,
            content=out[:800],
            relevance=0.72,
            latency_ms=dt,
            source="awrise",
        )


class MicroSecNeuron(BaseNeuron):
    """Checks zero-libc MicroSec triage (awzeal-microsec / awpatch / awnix-microsec-verify)."""

    name = "microsec"
    brick = "microsec"
    description = "Zero-libc MicroSec security triage and awpatch verification posture"
    budget_s = 2.0
    always_fire = True

    async def fire(self, query: str, **kwargs: Any) -> NeuronResult:
        del kwargs
        t0 = time.perf_counter()
        has_awpatch = importlib.util.find_spec("awpatch") is not None
        bin_exe = (
            shutil.which("awzeal-microsec")
            or shutil.which("awnix-microsec-verify")
            or shutil.which("awpatch")
        )
        # Deterministic regex MicroSec triage for command-injection / destructive / secret risks.
        patterns: tuple[tuple[str, str], ...] = (
            ("MS001", r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f\b"),
            ("MS002", r"(?:curl|wget)[^\n|]*\|\s*(?:sudo\s+)?(?:ba)?sh\b"),
            ("MS003", r"\bchmod\s+777\b"),
            ("MS004", r"\bgit\s+reset\s+--hard\b"),
            ("MS005", r"\bmkfs\.|\bdd\s+if="),
            ("MS006", r"\beval\s*\("),
            ("MS007", r"\bdisable\s+firewall\b"),
        )
        risk_flags = [
            f"{rid}:{m.group(0)[:40]}"
            for rid, pat in patterns
            if (m := re.search(pat, query, flags=re.IGNORECASE)) is not None
        ]
        dt = (time.perf_counter() - t0) * 1000.0
        if not has_awpatch and not bin_exe and not risk_flags:
            return NeuronResult(
                neuron=self.name,
                brick=self.brick,
                content="",
                relevance=0.0,
                latency_ms=dt,
                source="microsec-unavailable",
            )
        status_bits = []
        if bin_exe:
            status_bits.append(f"binary={Path(bin_exe).name}")
        if has_awpatch:
            status_bits.append("awpatch=installed")
        if risk_flags:
            status_bits.append(f"risk_flags={','.join(risk_flags)}")
        return NeuronResult(
            neuron=self.name,
            brick=self.brick,
            content="MicroSec triage active (" + ", ".join(status_bits) + ")",
            relevance=0.92 if risk_flags else 0.55,
            surprise=0.8 if risk_flags else 0.0,
            latency_ms=dt,
            source="microsec",
            metadata={
                "awpatch_installed": has_awpatch,
                "binary": bin_exe or "",
                "risk_flags": risk_flags,
            },
        )


def default_brick_neurons(*, include_fuzz: bool = False) -> list[BaseNeuron]:
    """Return the default cognitive + MicroSec neuron roster (8 neurons; 9 with include_fuzz)."""
    neurons: list[BaseNeuron] = [
        WorldModelNeuron(),
        MemoryNeuron(),
        CodeGraphNeuron(),
        GitContextNeuron(),
        RecurseNeuron(),
        ReplProbeNeuron(),
        RoutineNeuron(),
        MicroSecNeuron(),
    ]
    if include_fuzz:
        neurons.append(AdversarialFuzzNeuron())
    return neurons

"""Neuron-driven candidate future verification (MicroSec + cognitive brick swarm)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

from awneuron.bricks import default_brick_neurons
from awneuron.swarm import NeuronSwarm, SwarmReport


@dataclass
class NeuronVerificationResult:
    """Empirical signal produced by firing a neuron swarm against one candidate future."""

    query: str
    microsec_blocked: bool = False
    clean_bricks: list[str] = field(default_factory=list)
    risk_bricks: list[str] = field(default_factory=list)
    findings: list[dict[str, Any]] = field(default_factory=list)
    summary: str = ""
    latency_ms: float = 0.0
    reproducer: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "microsec_blocked": self.microsec_blocked,
            "clean_bricks": list(self.clean_bricks),
            "risk_bricks": list(self.risk_bricks),
            "findings": list(self.findings),
            "summary": self.summary,
            "latency_ms": round(self.latency_ms, 2),
            "reproducer": self.reproducer,
        }


async def verify_candidate_with_neurons(
    query: str,
    *,
    cwd: str = ".",
    only: list[str] | None = None,
    swarm: NeuronSwarm | None = None,
    include_fuzz: bool = False,
    target_code: str = "",
    callable_name: str = "",
) -> NeuronVerificationResult:
    """Fire cognitive neurons + MicroSec (and optional adversarial fuzz) in parallel."""
    need_fuzz = include_fuzz or any(
        s.lower() in {"adversarial_fuzz", "microsec_fuzz"} for s in (only or [])
    )
    active_swarm = swarm or NeuronSwarm(default_brick_neurons(include_fuzz=need_fuzz))
    selected = list(only) if only else ["microsec", "world_model", "code_graph", "git_context"]
    if include_fuzz and not any(
        s.lower() in {"adversarial_fuzz", "microsec_fuzz"} for s in selected
    ):
        selected.append("adversarial_fuzz")
    report: SwarmReport = await active_swarm.fire(
        query,
        only=selected,
        cwd=cwd,
        target_code=target_code,
        callable_name=callable_name,
    )
    active = report.active_results()
    clean: list[str] = []
    risks: list[str] = []
    findings: list[dict[str, Any]] = []
    blocked = False
    reproducer = ""
    for r in active:
        if r.brick in {"microsec", "microsec_fuzz"} and r.surprise >= 0.5:
            blocked = True
        entry: dict[str, Any] = {
            "neuron": r.neuron,
            "brick": r.brick,
            "surprise": round(r.surprise, 4),
            "relevance": round(r.relevance, 4),
            "content": r.content[:240],
            "latency_ms": round(r.latency_ms, 2),
        }
        meta_repro = str(r.metadata.get("reproducer") or "") if isinstance(r.metadata, dict) else ""
        if meta_repro:
            entry["reproducer"] = meta_repro
            if not reproducer:
                reproducer = meta_repro
        findings.append(entry)
        if r.surprise >= 0.5:
            risks.append(r.brick)
        else:
            clean.append(r.brick)
    summary = "; ".join(f"{r.brick}:{r.content[:90]}" for r in active[:4])
    return NeuronVerificationResult(
        query=query,
        microsec_blocked=blocked,
        clean_bricks=clean,
        risk_bricks=risks,
        findings=findings,
        summary=summary,
        latency_ms=report.total_latency_ms,
        reproducer=reproducer,
    )


def verify_candidate_with_neurons_sync(
    query: str,
    *,
    cwd: str = ".",
    only: list[str] | None = None,
    swarm: NeuronSwarm | None = None,
    include_fuzz: bool = False,
    target_code: str = "",
    callable_name: str = "",
) -> NeuronVerificationResult:
    """Synchronous wrapper around ``verify_candidate_with_neurons``."""
    coro = verify_candidate_with_neurons(
        query,
        cwd=cwd,
        only=only,
        swarm=swarm,
        include_fuzz=include_fuzz,
        target_code=target_code,
        callable_name=callable_name,
    )
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
        return ex.submit(lambda: asyncio.run(coro)).result()

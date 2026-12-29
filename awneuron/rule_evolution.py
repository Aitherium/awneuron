"""Self-evolving immune system rule distillation with a 0-false-positive gate.

Distills novel adversarial fuzz payloads and static hazard patterns from
high-surprise failure receipts, verifies every candidate against historical
``VERIFIED_PASS`` receipts and built-in hardened reference callables, and
persists only zero-false-positive rules to ``~/.aither/learned_fuzz_cases.jsonl``
(overridable via ``AITHER_LEARNED_FUZZ_PATH``).
"""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

logger = logging.getLogger("awneuron.rule_evolution")

_FAILURE_VERDICTS: frozenset[str] = frozenset(
    {
        "TESTED_FAILED",
        "TESTED_MIXED",
        "REJECTED_MICROSEC",
    }
)

_BUILTIN_HARDENED_CALLABLE_CODE = """
import json


def parse_val(raw: str) -> int:
    if not isinstance(raw, str):
        raise TypeError("expected string")
    if len(raw) > 128 or "\\x00" in raw or ".." in raw or ";" in raw:
        raise ValueError("unsafe or oversized input")
    text = raw.strip()
    if not text:
        raise ValueError("empty input")
    if text.startswith("["):
        parsed = json.loads(text)
        return len(parsed)
    return int(text)
"""

_BUILTIN_CLEAN_SAMPLES: tuple[str, ...] = (
    _BUILTIN_HARDENED_CALLABLE_CODE.strip(),
    """
import os
import subprocess


def run_safe(model, name: str) -> str:
    model.eval()
    if ".." in name or os.path.isabs(name):
        raise ValueError("invalid path")
    subprocess.run(["echo", "ok"], shell=False, check=False)
    return os.path.join("/srv/data", name)
""".strip(),
    """
def normalize_token(value: str) -> str:
    cleaned = value.strip().lower()
    if not cleaned:
        raise ValueError("empty token")
    return cleaned
""".strip(),
)

_CLEAN_STRING_FIELDS: tuple[str, ...] = (
    "code",
    "target_code",
    "source",
    "snippet",
    "sample",
    "candidate_code",
    "patch",
    "diff",
    "goal",
    "title",
    "hypothesis",
)

_REPRO_COMMENT_RE = re.compile(r"#\s*\[(?P<name>[A-Za-z0-9_.:-]+)\]")
_PY_C_FLAG_RE = re.compile(r"""-c\s+(?P<quote>["'])(?P<snippet>.+?)(?P=quote)(?:\s+#|$)""")
_KV_LITERAL_RE = re.compile(
    r"""(?:payload|input|raw|arg|value)\s*=\s*(?P<lit>'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*")"""
)
_CALL_LITERAL_RE = re.compile(
    r"""[A-Za-z_][A-Za-z0-9_.]*\(\s*(?P<lit>'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*")\s*\)"""
)
_STATIC_REPRO_PREFIX_RE = re.compile(r"^line\s+\d+\s+\[[^\]]+\]:")


def get_learned_fuzz_store_path(store_path: str | Path | None = None) -> Path:
    """Resolve the learned fuzz rules JSONL path."""
    if store_path is not None and str(store_path).strip():
        return Path(store_path).expanduser()
    env = (os.environ.get("AITHER_LEARNED_FUZZ_PATH") or "").strip()
    if env:
        return Path(env).expanduser()
    return Path.home() / ".aither" / "learned_fuzz_cases.jsonl"


def get_receipt_ledger_path(ledger_path: str | Path | None = None) -> Path:
    """Resolve the empirical receipt ledger JSONL path."""
    if ledger_path is not None and str(ledger_path).strip():
        return Path(ledger_path).expanduser()
    env = (os.environ.get("AITHER_RECEIPT_LEDGER") or "").strip()
    if env:
        return Path(env).expanduser()
    return Path.home() / ".aither" / "receipts" / "ledger.jsonl"


@dataclass
class LearnedFuzzRule:
    """Distilled adversarial fuzz vector or static hazard pattern."""

    rule_id: str
    name: str
    category: str
    payload: str = ""
    pattern: str = ""
    source_receipt_id: str = ""
    source_surprise: float = 0.0
    promoted_at: str = ""
    fp_checks_passed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": str(self.rule_id),
            "name": str(self.name),
            "category": str(self.category),
            "payload": str(self.payload),
            "pattern": str(self.pattern),
            "source_receipt_id": str(self.source_receipt_id),
            "source_surprise": round(float(self.source_surprise), 4),
            "promoted_at": str(self.promoted_at),
            "fp_checks_passed": int(self.fp_checks_passed),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LearnedFuzzRule:
        if not isinstance(data, Mapping):
            raise ValueError("LearnedFuzzRule data must be a mapping")
        rule_id = str(data.get("rule_id") or "").strip()
        name = str(data.get("name") or "").strip()
        if not rule_id or not name:
            raise ValueError("LearnedFuzzRule requires non-empty rule_id and name")
        return cls(
            rule_id=rule_id,
            name=name,
            category=str(data.get("category") or "learned").strip() or "learned",
            payload=str(data.get("payload") or ""),
            pattern=str(data.get("pattern") or ""),
            source_receipt_id=str(data.get("source_receipt_id") or ""),
            source_surprise=float(data.get("source_surprise", 0.0)),
            promoted_at=str(data.get("promoted_at") or ""),
            fp_checks_passed=int(data.get("fp_checks_passed", 0)),
        )


@dataclass
class EvolutionReport:
    """Structured summary of one rule distillation + 0-FP verification cycle."""

    inspected_receipts: int = 0
    candidates_distilled: int = 0
    promoted_rules: list[LearnedFuzzRule] = field(default_factory=list)
    rejected_false_positive: int = 0
    total_active_rules: int = 0
    store_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "inspected_receipts": int(self.inspected_receipts),
            "candidates_distilled": int(self.candidates_distilled),
            "promoted_rules": [r.to_dict() for r in self.promoted_rules],
            "promoted_count": len(self.promoted_rules),
            "rejected_false_positive": int(self.rejected_false_positive),
            "total_active_rules": int(self.total_active_rules),
            "store_path": str(self.store_path),
        }


def load_learned_fuzz_rules(store_path: str | Path | None = None) -> list[LearnedFuzzRule]:
    """Load persisted learned fuzz rules (fail-soft empty list if missing or corrupt)."""
    path = get_learned_fuzz_store_path(store_path)
    if not path.is_file():
        return []
    try:
        raw_text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        logger.debug("Could not read learned fuzz store %s: %s", path, exc)
        return []

    rules: list[LearnedFuzzRule] = []
    seen_ids: set[str] = set()
    for line in raw_text.splitlines():
        text = line.strip()
        if not text:
            continue
        try:
            obj = json.loads(text)
            rule = LearnedFuzzRule.from_dict(obj)
        except (ValueError, TypeError) as exc:
            logger.debug("Skipping malformed learned fuzz rule in %s: %s", path, exc)
            continue
        if rule.rule_id in seen_ids:
            continue
        seen_ids.add(rule.rule_id)
        rules.append(rule)
    return rules


def _make_rule_id(payload: str, pattern: str) -> str:
    digest = hashlib.sha256(f"{payload}\x00{pattern}".encode("utf-8")).hexdigest()[:12]
    return f"lfr_{digest}"


def _sanitize_rule_name(raw: str, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw.strip()).strip("_")
    return cleaned[:48] if cleaned else fallback


def _infer_category(payload: str, pattern: str) -> str:
    if pattern and not payload:
        return "static_hazard"
    low = payload.lower()
    if any(ch in payload for ch in ("\ufeff", "\x00", "\u202e", "\u200b")) or any(
        ord(ch) > 127 for ch in payload
    ):
        return "encoding"
    if low in {"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "-infinity", "0", "-0"}:
        return "numeric"
    if any(tok in payload for tok in ("../", "..\\", "/etc/", "; ", "||", "&&", "' OR ")):
        return "security"
    if len(payload) >= 1024:
        return "resource"
    if payload.startswith(("[", "{")) and len(payload) >= 20:
        return "nesting"
    return "learned"


def _extract_string_arg_from_ast(expr: str) -> str | None:
    try:
        tree = ast.parse(expr)
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    return arg.value
            for kw in node.keywords:
                if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                    return kw.value.value
    return None


def _extract_payload_from_reproducer(reproducer: str) -> tuple[str | None, str]:
    """Extract a fuzz payload and optional case name from a reproducer string."""
    text = reproducer.strip()
    if not text or _STATIC_REPRO_PREFIX_RE.match(text):
        return None, ""

    hint_name = ""
    m_name = _REPRO_COMMENT_RE.search(text)
    if m_name is not None:
        hint_name = m_name.group("name")

    # 1. python -I -c "import mod; mod.fn('payload')"
    m_py = _PY_C_FLAG_RE.search(text)
    if m_py is not None:
        snippet = m_py.group("snippet")
        extracted = _extract_string_arg_from_ast(snippet)
        if extracted is not None:
            return extracted, hint_name

    # 2. Direct Python call expression before inline '# ...' comment.
    expr_part = text.split("#", 1)[0].strip()
    extracted = _extract_string_arg_from_ast(expr_part)
    if extracted is not None:
        return extracted, hint_name

    # 3. Regex literal fallback inside key=value or call(...).
    for regex in (_KV_LITERAL_RE, _CALL_LITERAL_RE):
        m_lit = regex.search(text)
        if m_lit is not None:
            try:
                val = ast.literal_eval(m_lit.group("lit"))
            except (SyntaxError, ValueError):
                continue
            if isinstance(val, str):
                return val, hint_name

    # 4. Raw payload string (not an error trace or shell command header).
    if "python " not in text and "\n" not in text and len(text) <= 256:
        return text, hint_name
    return None, hint_name


def _extract_payload_from_error_text(error_text: str) -> tuple[str | None, str]:
    """Infer a fuzz payload and category hint from a ``what_failed`` error line."""
    text = error_text.strip()
    if not text:
        return None, ""

    for regex in (_KV_LITERAL_RE, _CALL_LITERAL_RE):
        m_lit = regex.search(text)
        if m_lit is not None:
            try:
                val = ast.literal_eval(m_lit.group("lit"))
            except (SyntaxError, ValueError):
                continue
            if isinstance(val, str):
                return val, _infer_category(val, "")

    low = text.lower()
    if "\\ufeff" in low or "\ufeff" in text or "bom" in low or "byte order mark" in low:
        return "\ufeff999", "encoding"
    if re.search(r"\bnan\b", low) or "not a number" in low:
        return "NaN", "numeric"
    if "infinity" in low or "overflowerror" in low or re.search(r"\binf\b", low):
        return "Infinity", "numeric"
    if "recursionerror" in low or "maximum recursion depth" in low:
        return "{" * 50 + "}" * 50, "nesting"
    if "zerodivisionerror" in low:
        return "0", "numeric"
    if "unicode" in low and ("error" in low or "surrogate" in low):
        return "\ufeff\u200b", "encoding"
    return None, ""


def _first_callable_name(code: str) -> str:
    """Return the first top-level function name defined in ``code``."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ""
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            return node.name
    return ""


def _unwrap_record(record: Mapping[str, Any]) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    tf = record.get("tested_future")
    if isinstance(tf, Mapping):
        return record, tf
    return record, {}


def _extract_clean_samples_from_records(records: list[dict[str, Any]]) -> list[str]:
    """Collect clean code/text snippets from historical ``VERIFIED_PASS`` receipts."""
    samples: list[str] = []
    for rec in records:
        if not isinstance(rec, Mapping):
            continue
        top, tf = _unwrap_record(rec)
        verdict = str(top.get("verdict") or tf.get("verdict") or "").strip().upper()
        if verdict != "VERIFIED_PASS":
            continue
        for source_map in (top, tf):
            for key in _CLEAN_STRING_FIELDS:
                val = source_map.get(key)
                if isinstance(val, str) and val.strip():
                    samples.append(val)
            for list_key in ("what_worked", "clean_samples"):
                items = source_map.get(list_key)
                if isinstance(items, list):
                    for item in items:
                        if isinstance(item, str) and item.strip():
                            samples.append(item)
    return samples


class RuleEvolutionEngine:
    """Self-evolving immune engine that distills and 0-FP verifies learned fuzz rules."""

    def __init__(
        self,
        store_path: str | Path | None = None,
        ledger_path: str | Path | None = None,
    ) -> None:
        self.store_path: Path = get_learned_fuzz_store_path(store_path)
        self.ledger_path: Path = get_receipt_ledger_path(ledger_path)

    def distill_candidate_rules(
        self,
        records: list[dict[str, Any]],
        *,
        min_surprise: float = 0.5,
    ) -> list[LearnedFuzzRule]:
        """Extract candidate fuzz payloads or static hazard patterns from high-surprise failures."""
        candidates: list[LearnedFuzzRule] = []
        seen_sigs: set[tuple[str, str]] = set()

        def _add_candidate(
            payload: str,
            pattern: str,
            category: str,
            name_hint: str,
            receipt_id: str,
            surprise: float,
        ) -> None:
            if not payload and not pattern:
                return
            if pattern:
                try:
                    re.compile(pattern)
                except re.error as exc:
                    logger.debug("Skipping invalid candidate regex %r: %s", pattern, exc)
                    return
            sig = (payload, pattern)
            if sig in seen_sigs:
                return
            seen_sigs.add(sig)
            rule_id = _make_rule_id(payload, pattern)
            resolved_cat = (
                category.strip() if category.strip() else _infer_category(payload, pattern)
            )
            default_name = f"learned_{resolved_cat}_{rule_id[-6:]}"
            resolved_name = _sanitize_rule_name(name_hint, default_name)
            candidates.append(
                LearnedFuzzRule(
                    rule_id=rule_id,
                    name=resolved_name,
                    category=resolved_cat,
                    payload=payload,
                    pattern=pattern,
                    source_receipt_id=receipt_id,
                    source_surprise=round(float(surprise), 4),
                    promoted_at="",
                    fp_checks_passed=0,
                )
            )

        for idx, rec in enumerate(records):
            if not isinstance(rec, Mapping):
                continue
            top, tf = _unwrap_record(rec)
            verdict = str(top.get("verdict") or tf.get("verdict") or "").strip().upper()
            if verdict == "VERIFIED_PASS":
                continue

            raw_surprise = top.get("surprise")
            if raw_surprise is None:
                raw_surprise = tf.get("surprise", 0.0)
            try:
                surprise = float(raw_surprise)
            except (TypeError, ValueError):
                surprise = 0.0
            if surprise < min_surprise:
                continue

            receipt_id = str(
                top.get("receipt_id")
                or top.get("key")
                or top.get("id")
                or tf.get("receipt_key")
                or tf.get("id")
                or f"receipt_{idx}"
            )
            explicit_cat = str(top.get("category") or tf.get("category") or "").strip()
            explicit_name = str(
                top.get("name") or top.get("rule_name") or tf.get("name") or ""
            ).strip()

            explicit_payload: str | None = None
            for pkey in ("failure_payload", "fuzz_payload", "payload"):
                val = top.get(pkey) if pkey in top else tf.get(pkey)
                if isinstance(val, str) and val != "":
                    explicit_payload = val
                    break

            explicit_pattern = ""
            for pat_key in ("pattern", "failure_pattern", "hazard_pattern"):
                val = top.get(pat_key) if pat_key in top else tf.get(pat_key)
                if isinstance(val, str) and val.strip():
                    explicit_pattern = val
                    break

            reproducer = str(top.get("reproducer") or tf.get("reproducer") or "").strip()
            what_failed_raw = top.get("what_failed")
            if what_failed_raw is None:
                what_failed_raw = tf.get("what_failed")
            what_failed: list[str] = (
                [str(item) for item in what_failed_raw if str(item).strip()]
                if isinstance(what_failed_raw, list)
                else []
            )

            is_failure = (
                verdict in _FAILURE_VERDICTS
                or explicit_payload is not None
                or bool(explicit_pattern)
                or bool(reproducer)
                or bool(what_failed)
            )
            if not is_failure:
                continue

            extracted_any = False

            # 1. Explicit payload / pattern directly attached to the receipt.
            if explicit_payload is not None or explicit_pattern:
                _add_candidate(
                    payload=explicit_payload or "",
                    pattern=explicit_pattern,
                    category=explicit_cat,
                    name_hint=explicit_name,
                    receipt_id=receipt_id,
                    surprise=surprise,
                )
                extracted_any = True

            # 2. Reproducer string on the receipt or nested failed_cases / evidence.
            reproducers_to_scan: list[tuple[str, str, str]] = []
            if reproducer:
                reproducers_to_scan.append((reproducer, explicit_cat, explicit_name))

            for list_key in ("failed_cases", "evidence"):
                entries = top.get(list_key) if list_key in top else tf.get(list_key)
                if not isinstance(entries, list):
                    continue
                for entry in entries:
                    if not isinstance(entry, Mapping):
                        continue
                    ent_payload = entry.get("failure_payload") or entry.get("payload")
                    ent_pat = str(entry.get("pattern") or "").strip()
                    ent_cat = str(entry.get("category") or explicit_cat).strip()
                    ent_name = str(entry.get("name") or explicit_name).strip()
                    if isinstance(ent_payload, str) and ent_payload:
                        _add_candidate(
                            payload=ent_payload,
                            pattern=ent_pat,
                            category=ent_cat,
                            name_hint=ent_name,
                            receipt_id=receipt_id,
                            surprise=surprise,
                        )
                        extracted_any = True
                    elif ent_pat:
                        _add_candidate(
                            payload="",
                            pattern=ent_pat,
                            category=ent_cat,
                            name_hint=ent_name,
                            receipt_id=receipt_id,
                            surprise=surprise,
                        )
                        extracted_any = True
                    ent_repro = str(entry.get("reproducer") or "").strip()
                    if ent_repro:
                        reproducers_to_scan.append((ent_repro, ent_cat, ent_name))

            for repro_text, r_cat, r_name in reproducers_to_scan:
                rep_payload, hint_name = _extract_payload_from_reproducer(repro_text)
                if rep_payload is not None and rep_payload != "":
                    _add_candidate(
                        payload=rep_payload,
                        pattern="",
                        category=r_cat,
                        name_hint=r_name or hint_name,
                        receipt_id=receipt_id,
                        surprise=surprise,
                    )
                    extracted_any = True

            # 3. MicroSec findings with explicit pattern.
            ms_findings = top.get("microsec_findings")
            if ms_findings is None:
                ms_findings = tf.get("microsec_findings")
            if isinstance(ms_findings, list):
                for finding in ms_findings:
                    if not isinstance(finding, Mapping):
                        continue
                    f_pat = str(finding.get("pattern") or "").strip()
                    if f_pat:
                        _add_candidate(
                            payload="",
                            pattern=f_pat,
                            category="microsec",
                            name_hint=str(finding.get("rule_id") or finding.get("name") or ""),
                            receipt_id=receipt_id,
                            surprise=surprise,
                        )
                        extracted_any = True

            # 4. Fallback distillation from what_failed error strings.
            if not extracted_any and what_failed:
                for err_line in what_failed:
                    wf_payload, wf_cat = _extract_payload_from_error_text(err_line)
                    if wf_payload:
                        _add_candidate(
                            payload=wf_payload,
                            pattern="",
                            category=explicit_cat or wf_cat,
                            name_hint=explicit_name,
                            receipt_id=receipt_id,
                            surprise=surprise,
                        )

        return candidates

    def verify_zero_false_positives(
        self,
        rule: LearnedFuzzRule,
        clean_samples: list[str],
        *,
        clean_callable_code: str = "",
    ) -> tuple[bool, int]:
        """Run a candidate rule through the zero-false-positive gate.

        Returns ``(True, 0)`` when the rule triggers zero false positives across all
        ``clean_samples`` and the hardened reference callable. Returns ``(False, fp_count)``
        (hard-rejecting the rule) if ``rule.pattern`` matches any clean sample or if
        ``rule.payload`` breaks the hardened reference callable.
        """
        if not rule.payload and not rule.pattern:
            return False, 1

        fp_count = 0

        # 1. Static regex check against every known-good clean sample.
        if rule.pattern:
            try:
                compiled = re.compile(rule.pattern)
            except re.error as exc:
                logger.debug("Rejecting rule %s with invalid regex: %s", rule.rule_id, exc)
                return False, 1

            samples_to_check = list(clean_samples)
            if clean_callable_code.strip() and clean_callable_code not in samples_to_check:
                samples_to_check.append(clean_callable_code)

            for sample in samples_to_check:
                if compiled.search(sample) is not None:
                    fp_count += 1

        # 2. Dynamic fuzz check against hardened reference callable.
        if rule.payload:
            ref_code = (
                clean_callable_code
                if clean_callable_code.strip()
                else _BUILTIN_HARDENED_CALLABLE_CODE
            )
            fn_name = _first_callable_name(ref_code)
            if fn_name:
                from awneuron.adversarial import FuzzCase, run_adversarial_fuzz

                case_name = rule.name or rule.rule_id
                probe = run_adversarial_fuzz(
                    ref_code,
                    callable_name=fn_name,
                    cases=[
                        FuzzCase(
                            name=case_name,
                            category=rule.category or "learned",
                            payload=rule.payload,
                            description=f"0-FP verification gate for {rule.rule_id}",
                        )
                    ],
                    include_learned=False,
                    timeout_s=4.0,
                )
                dyn_failures = [
                    item
                    for item in probe.failed_cases
                    if item.get("name") == case_name or item.get("category") == "runtime"
                ]
                if dyn_failures:
                    fp_count += len(dyn_failures)

        return fp_count == 0, fp_count

    def evolve_from_records(
        self,
        records: list[dict[str, Any]],
        *,
        clean_samples: list[str] | None = None,
        min_surprise: float = 0.5,
    ) -> EvolutionReport:
        """Distill, deduplicate, 0-FP verify, and persist learned rules from receipt records."""
        existing_rules = load_learned_fuzz_rules(self.store_path)
        existing_ids = {r.rule_id for r in existing_rules}
        existing_sigs = {(r.payload, r.pattern) for r in existing_rules}

        candidates = self.distill_candidate_rules(records, min_surprise=min_surprise)

        merged_clean: list[str] = []
        seen_clean: set[str] = set()
        for snippet in (
            list(_BUILTIN_CLEAN_SAMPLES)
            + _extract_clean_samples_from_records(records)
            + list(clean_samples or [])
        ):
            if snippet and snippet not in seen_clean:
                seen_clean.add(snippet)
                merged_clean.append(snippet)

        promoted: list[LearnedFuzzRule] = []
        rejected_fp = 0
        now_iso = datetime.now(timezone.utc).isoformat()

        for candidate in candidates:
            sig = (candidate.payload, candidate.pattern)
            if candidate.rule_id in existing_ids or sig in existing_sigs:
                continue

            ok, _fp_count = self.verify_zero_false_positives(
                candidate,
                merged_clean,
                clean_callable_code=_BUILTIN_HARDENED_CALLABLE_CODE,
            )
            if not ok:
                rejected_fp += 1
                continue

            candidate.promoted_at = now_iso
            candidate.fp_checks_passed = len(merged_clean) + (1 if candidate.payload else 0)
            promoted.append(candidate)
            existing_ids.add(candidate.rule_id)
            existing_sigs.add(sig)

        if promoted:
            self.store_path.parent.mkdir(parents=True, exist_ok=True)
            with self.store_path.open("a", encoding="utf-8") as fh:
                for rule in promoted:
                    fh.write(json.dumps(rule.to_dict(), ensure_ascii=False) + "\n")

        return EvolutionReport(
            inspected_receipts=len(records),
            candidates_distilled=len(candidates),
            promoted_rules=promoted,
            rejected_false_positive=rejected_fp,
            total_active_rules=len(existing_rules) + len(promoted),
            store_path=str(self.store_path),
        )

    def evolve_from_ledger(self, *, min_surprise: float = 0.5) -> EvolutionReport:
        """Read the empirical receipt ledger JSONL and evolve zero-FP learned rules."""
        records: list[dict[str, Any]] = []
        if self.ledger_path.is_file():
            try:
                raw_lines = self.ledger_path.read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines()
            except OSError as exc:
                logger.debug("Could not read receipt ledger %s: %s", self.ledger_path, exc)
                raw_lines = []
            for line in raw_lines:
                text = line.strip()
                if not text:
                    continue
                try:
                    obj = json.loads(text)
                except ValueError as exc:
                    logger.debug("Skipping malformed ledger line in %s: %s", self.ledger_path, exc)
                    continue
                if isinstance(obj, dict):
                    records.append(obj)
        return self.evolve_from_records(records, min_surprise=min_surprise)

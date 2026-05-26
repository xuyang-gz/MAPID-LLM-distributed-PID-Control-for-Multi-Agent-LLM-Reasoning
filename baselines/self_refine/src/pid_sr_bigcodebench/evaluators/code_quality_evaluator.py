from __future__ import annotations

import ast
import io
import unittest
from contextlib import redirect_stdout, redirect_stderr
from typing import Any, Dict, Tuple


class CodeQualityEvaluator:
    """Structured evaluator for code generation iterations."""

    def __init__(self, weights: Dict[str, float] | None = None) -> None:
        default = {
            "visible_test_pass_rate": 0.55,
            "syntax_valid": 0.15,
            "execution_valid": 0.10,
            "consistency_score": 0.10,
            "complexity_penalty": -0.05,
            "duplication_penalty": -0.05,
        }
        self.weights = dict(default if weights is None else weights)

    def _syntax_valid(self, code_text: str) -> Tuple[int, str]:
        try:
            ast.parse(code_text)
            return 1, ""
        except SyntaxError as exc:
            return 0, f"syntax_error: {exc}"

    def _execution_valid(
        self, code_text: str
    ) -> Tuple[int, Dict[str, Any], Dict[str, Any], str]:
        global_ns: Dict[str, Any] = {}
        local_ns: Dict[str, Any] = {}
        try:
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                exec(code_text, global_ns, local_ns)
            merged = dict(global_ns)
            merged.update(local_ns)
            return 1, merged, {}, ""
        except Exception as exc:
            note = f"execution_error: {type(exc).__name__}: {exc}"
            return 0, {}, {}, note

    def _visible_test_pass_rate(
        self, task: Dict[str, Any], code_text: str, execution_result: Dict[str, Any] | None = None
    ) -> Tuple[float, str]:
        test_code = task.get("test", "")
        if not test_code:
            return 0.0, "no_visible_tests"

        if execution_result and "visible_test_pass_rate" in execution_result:
            return float(execution_result["visible_test_pass_rate"]), "from_execution_result"

        ns: Dict[str, Any] = {}
        try:
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                exec(code_text, ns, ns)
                exec(test_code, ns, ns)

            suite = unittest.TestSuite()
            loader = unittest.TestLoader()
            for obj in ns.values():
                if isinstance(obj, type) and issubclass(obj, unittest.TestCase):
                    suite.addTests(loader.loadTestsFromTestCase(obj))

            if suite.countTestCases() == 0:
                return 0.0, "no_unittest_cases_discovered"

            stream = io.StringIO()
            result = unittest.TextTestRunner(stream=stream, verbosity=0).run(suite)
            total = max(1, result.testsRun)
            failed = len(result.failures) + len(result.errors)
            return float((total - failed) / total), ""
        except Exception as exc:
            return 0.0, f"visible_test_error: {type(exc).__name__}: {exc}"

    def _consistency_score(self, task: Dict[str, Any], namespace: Dict[str, Any], code_text: str) -> float:
        entry_point = task.get("entry_point")
        has_entry = 1.0 if entry_point and callable(namespace.get(entry_point)) else 0.0
        has_doc = 1.0 if '"""' in code_text or "'''" in code_text else 0.0
        return min(1.0, 0.7 * has_entry + 0.3 * has_doc)

    def _complexity_penalty(self, code_text: str) -> float:
        # TODO: replace with robust complexity metrics (e.g., radon CC / MI).
        lines = [ln for ln in code_text.splitlines() if ln.strip()]
        n_lines = len(lines)
        branch_tokens = (" if ", " for ", " while ", " try:", " except ", " elif ")
        branch_count = sum(sum(tok in f" {ln} " for tok in branch_tokens) for ln in lines)
        rough = 0.5 * max(0, n_lines - 40) / 120.0 + 0.5 * branch_count / max(1, n_lines)
        return max(0.0, min(1.0, rough))

    def _duplication_penalty(self, code_text: str) -> float:
        # TODO: replace with AST/token n-gram duplication metrics.
        stripped = [ln.strip() for ln in code_text.splitlines() if ln.strip()]
        if not stripped:
            return 0.0
        unique = len(set(stripped))
        duplication_ratio = 1.0 - (unique / len(stripped))
        return max(0.0, min(1.0, duplication_ratio))

    def evaluate(
        self,
        task: Dict[str, Any],
        code_text: str,
        execution_result: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        raw_notes = []

        syntax_valid, syntax_note = self._syntax_valid(code_text)
        if syntax_note:
            raw_notes.append(syntax_note)

        execution_valid, namespace, _, exec_note = self._execution_valid(code_text)
        if exec_note:
            raw_notes.append(exec_note)

        pass_rate, test_note = self._visible_test_pass_rate(task, code_text, execution_result)
        if test_note:
            raw_notes.append(test_note)

        consistency_score = self._consistency_score(task=task, namespace=namespace, code_text=code_text)
        complexity_penalty = self._complexity_penalty(code_text)
        duplication_penalty = self._duplication_penalty(code_text)

        composite = (
            self.weights.get("visible_test_pass_rate", 0.55) * pass_rate
            + self.weights.get("syntax_valid", 0.15) * float(syntax_valid)
            + self.weights.get("execution_valid", 0.10) * float(execution_valid)
            + self.weights.get("consistency_score", 0.10) * consistency_score
            + self.weights.get("complexity_penalty", -0.05) * complexity_penalty
            + self.weights.get("duplication_penalty", -0.05) * duplication_penalty
        )
        composite = max(0.0, min(1.0, composite))

        return {
            "syntax_valid": int(syntax_valid),
            "execution_valid": int(execution_valid),
            "visible_test_pass_rate": float(pass_rate),
            "consistency_score": float(consistency_score),
            "complexity_penalty": float(complexity_penalty),
            "duplication_penalty": float(duplication_penalty),
            "composite_score": float(composite),
            "raw_notes": "; ".join(raw_notes),
        }

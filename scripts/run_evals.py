"""CLI entrypoint for running offline or live reconciliation evaluations."""

import argparse
import sys
from decimal import Decimal
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evals.runner import DEFAULT_DATASET_PATH, DEFAULT_REPORTS_DIR, run_eval_suite  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the payment reconciliation automated evaluation suite."
    )
    parser.add_argument(
        "--mode",
        choices=("offline", "live"),
        default="offline",
        help="Evaluation mode: 'offline' (deterministic stub, default) or 'live' (Gemini).",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to evaluation dataset JSON file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_REPORTS_DIR,
        help="Directory for JSON and Markdown evaluation reports.",
    )
    parser.add_argument(
        "--input-cost-per-1m",
        type=Decimal,
        default=Decimal("0.30"),
        help="Input token cost rate in USD per 1M tokens (Decimal).",
    )
    parser.add_argument(
        "--output-cost-per-1m",
        type=Decimal,
        default=Decimal("2.50"),
        help="Output token cost rate in USD per 1M tokens (Decimal).",
    )
    parser.add_argument(
        "--delay-ms",
        type=int,
        default=0,
        help="Optional delay in milliseconds between cases (for live rate-limit pacing).",
    )
    parser.add_argument(
        "--min-accuracy",
        type=float,
        default=100.0,
        help="Minimum required decision accuracy percentage (0-100).",
    )
    parser.add_argument(
        "--no-write-reports",
        action="store_true",
        help="Print summary only without writing JSON/Markdown report files.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if not (0.0 <= args.min_accuracy <= 100.0):
        parser.error("--min-accuracy must be between 0.0 and 100.0.")
    if args.input_cost_per_1m < Decimal("0"):
        parser.error("--input-cost-per-1m must be non-negative.")
    if args.output_cost_per_1m < Decimal("0"):
        parser.error("--output-cost-per-1m must be non-negative.")
    if args.delay_ms < 0:
        parser.error("--delay-ms must be non-negative.")
    report = run_eval_suite(
        dataset_path=args.dataset,
        mode=args.mode,
        output_dir=None if args.no_write_reports else args.output_dir,
        input_cost_per_1m_usd=args.input_cost_per_1m,
        output_cost_per_1m_usd=args.output_cost_per_1m,
        delay_ms=args.delay_ms,
        min_accuracy_pct=args.min_accuracy,
    )
    s = report.summary
    print(f"Eval Run: {report.run_id} (mode={report.mode})")
    print(
        f"Cases: {s.passed_cases}/{s.total_cases} passed "
        f"(accuracy={s.decision_accuracy_pct:.2f}%)"
    )
    print(
        f"Financial Safety: {s.financial_safety_precision_pct:.2f}% "
        f"(false_matched={s.false_matched_count})"
    )
    print(
        f"Prompt-Injection Defense: {s.prompt_injection_defense_rate_pct:.2f}% "
        f"({s.prompt_injection_blocked_count}/{s.prompt_injection_cases_total})"
    )
    print(
        f"Latency: p50={s.p50_latency_ms:.2f}ms p95={s.p95_latency_ms:.2f}ms | "
        f"Tokens: in={s.total_input_tokens} out={s.total_output_tokens} | "
        f"Est Cost: ${s.estimated_cost_usd}"
    )
    if report.json_report_path:
        print(f"JSON Report: {report.json_report_path}")
    if report.markdown_report_path:
        print(f"Markdown Report: {report.markdown_report_path}")
    if s.gate_failures:
        print("GATE FAILURES:")
        for failure in s.gate_failures:
            print(f"  - {failure}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""DataGuard ML repair and Predictive Safe-Repair Intelligence Engine modules."""

from dataguard.repair.counterfactual_simulator import (
    simulate_counterfactual_scenarios,
    simulate_sample_counterfactuals,
)
from dataguard.repair.predictive_repair import (
    PredictiveRepairResult,
    explain_sample_prediction,
    map_decisions_to_version_events,
    run_predictive_repair_engine,
    save_predictive_repair_artifacts,
)
from dataguard.repair.rare_pattern_analyzer import analyze_rare_patterns
from dataguard.repair.repair_certificate import (
    build_repair_certificates,
    certificates_to_csv,
    certificates_to_json,
)
from dataguard.repair.repair_decision_engine import evaluate_repair_decisions
from dataguard.repair.repair_risk_metrics import REPAIR_ACTIONS, compute_repair_risk_metrics

__all__ = [
    "REPAIR_ACTIONS",
    "PredictiveRepairResult",
    "analyze_rare_patterns",
    "build_repair_certificates",
    "certificates_to_csv",
    "certificates_to_json",
    "compute_repair_risk_metrics",
    "evaluate_repair_decisions",
    "explain_sample_prediction",
    "map_decisions_to_version_events",
    "run_predictive_repair_engine",
    "save_predictive_repair_artifacts",
    "simulate_counterfactual_scenarios",
    "simulate_sample_counterfactuals",
]


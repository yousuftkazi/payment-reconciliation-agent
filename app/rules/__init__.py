"""Pure deterministic reconciliation engine and decision schemas.

Note: Keep DB-backed persistence service (app.rules.service) out of this module
so importing app.rules never triggers SQLAlchemy or database model imports.
"""

from app.rules.engine import ENGINE_VERSION, evaluate_reconciliation
from app.rules.schemas import (
    DecisionStatus,
    InvoiceInput,
    PurchaseOrderInput,
    ReasonCode,
    ReconciliationContext,
    ReconciliationDecision,
    RuleFinding,
    RuleId,
    VendorInput,
)

__all__ = [
    "ENGINE_VERSION",
    "DecisionStatus",
    "InvoiceInput",
    "PurchaseOrderInput",
    "ReasonCode",
    "ReconciliationContext",
    "ReconciliationDecision",
    "RuleFinding",
    "RuleId",
    "VendorInput",
    "evaluate_reconciliation",
]

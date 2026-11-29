"""Audit events for retained native numeric defects."""

from typing import Any

from socr.core.audit_log import AuditEvent


def native_numeric_retained_event_fields(page: Any) -> tuple[str, dict[str, Any]]:
    """Describe a retained defect consistently for live and offline finalization."""

    def field(name: str, default: Any) -> Any:
        return page.get(name, default) if isinstance(page, dict) else getattr(page, name, default)

    findings = [
        f
        for f in field("native_numeric_defects", ()) or ()
        if isinstance(f, dict) and f.get("disposition") in {"unresolved", "scan_failed"}
    ]
    failed = bool(field("native_numeric_defect_scan_failed", False)) or any(
        f.get("disposition") == "scan_failed" for f in findings
    )
    details = ", ".join(
        f"{f.get('code', 'unknown')} at {f.get('locator', 'unknown')}" for f in findings
    )
    if failed:
        details = f"{details}; scan failed" if details else "scan failed"
    return (
        f"Retained native numeric defect: {details}; numbers are unverified.",
        {"defects": findings, "scan_failed": failed},
    )


def native_numeric_retained_event(page_num: int, page: Any, engine: str) -> AuditEvent:
    """Build a retained-defect event for offline finalization."""
    detail, data = native_numeric_retained_event_fields(page)
    return AuditEvent(
        page_num=page_num,
        kind="native_numeric_defect_retained",
        engine=engine,
        detail=detail,
        data=data,
    )

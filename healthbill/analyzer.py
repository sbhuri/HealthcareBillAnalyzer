from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

from openai import OpenAI

from healthbill.extractor import extract_text, find_evidence_snippet, normalize_spaces


@dataclass
class LineItem:
    service: str
    code: str
    qty: str
    unit_price: str
    adjustments: str
    patient_responsibility: str
    evidence: str


def analyze_document(file_path: Path) -> dict[str, Any]:
    raw_text = extract_text(file_path)
    clean_text = normalize_spaces(raw_text)

    try:
        result = run_llm_agent(clean_text)
        result["agent_mode"] = "llm"
        return result
    except Exception:
        claims = extract_claims(clean_text)
        line_items = extract_line_items(clean_text)
        red_flags = detect_red_flags(clean_text, line_items)
        checklist = build_checklist(red_flags)
        call_script = build_call_script(claims, red_flags)
        email_template = build_email_template(claims, red_flags)
        summary = build_summary(claims)

        return {
            "summary": summary,
            "claims": claims,
            "line_items": [asdict(item) for item in line_items],
            "red_flags": red_flags,
            "checklist": checklist,
            "call_script": call_script,
            "email_template": email_template,
            "agent_mode": "fallback",
        }


def run_llm_agent(text: str) -> dict[str, Any]:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")

    model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    client = OpenAI(api_key=api_key)

    instruction = (
        "You are a medical bill explainer agent. Extract structured data from the bill text.\n"
        "Rules:\n"
        "1) Output JSON only. No markdown.\n"
        "2) Use this exact schema keys: "
        "summary, claims, line_items, red_flags, checklist, call_script, email_template.\n"
        "3) claims must include keys: provider, account_number, service_date, bill_date, "
        "total_charges, insurance_paid, patient_balance. For each claim include value, confidence, evidence.\n"
        "4) confidence values: high, medium, low.\n"
        "5) evidence must be a short snippet from the source text or 'not found'.\n"
        "6) line_items entries must include service, code, qty, unit_price, adjustments, patient_responsibility, evidence.\n"
        "7) red_flags entries must include flag, details, evidence.\n"
        "8) If missing info, use 'not found'.\n"
        "9) Keep checklist between 5 and 8 items.\n"
        "10) call_script and email_template must be practical and concise."
    )

    truncated = text[:50000]
    response = client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": instruction},
            {"role": "user", "content": f"Bill text:\n{truncated}"},
        ],
    )
    output_text = _get_response_text(response)
    payload = _parse_agent_json(output_text)
    return _normalize_agent_payload(payload)


def _get_response_text(response: Any) -> str:
    text = getattr(response, "output_text", None)
    if isinstance(text, str) and text.strip():
        return text

    # Fallback for SDK/type-stub mismatches: reconstruct text from output blocks.
    output_blocks = getattr(response, "output", None)
    if not isinstance(output_blocks, list):
        return ""
    parts: list[str] = []
    for block in output_blocks:
        content = getattr(block, "content", None)
        if not isinstance(content, list):
            continue
        for item in content:
            item_text = getattr(item, "text", None)
            if isinstance(item_text, str) and item_text:
                parts.append(item_text)
    return "\n".join(parts).strip()


def _parse_agent_json(output_text: str) -> dict[str, Any]:
    try:
        return json.loads(output_text)
    except json.JSONDecodeError:
        start = output_text.find("{")
        end = output_text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise
        return json.loads(output_text[start : end + 1])


def _normalize_agent_payload(payload: dict[str, Any]) -> dict[str, Any]:
    claims_keys = [
        "provider",
        "account_number",
        "service_date",
        "bill_date",
        "total_charges",
        "insurance_paid",
        "patient_balance",
    ]
    claims = payload.get("claims", {}) if isinstance(payload.get("claims", {}), dict) else {}
    normalized_claims: dict[str, dict[str, str]] = {}
    for key in claims_keys:
        item = claims.get(key, {}) if isinstance(claims.get(key, {}), dict) else {}
        normalized_claims[key] = {
            "value": str(item.get("value", "not found")),
            "confidence": str(item.get("confidence", "low")).lower(),
            "evidence": str(item.get("evidence", "not found")),
        }

    line_items = payload.get("line_items", [])
    if not isinstance(line_items, list):
        line_items = []
    normalized_items = []
    for item in line_items[:30]:
        if not isinstance(item, dict):
            continue
        normalized_items.append(
            {
                "service": str(item.get("service", "not found")),
                "code": str(item.get("code", "not found")),
                "qty": str(item.get("qty", "not found")),
                "unit_price": str(item.get("unit_price", "not found")),
                "adjustments": str(item.get("adjustments", "not found")),
                "patient_responsibility": str(item.get("patient_responsibility", "not found")),
                "evidence": str(item.get("evidence", "not found")),
            }
        )

    red_flags = payload.get("red_flags", [])
    if not isinstance(red_flags, list):
        red_flags = []
    normalized_flags = []
    for item in red_flags[:20]:
        if not isinstance(item, dict):
            continue
        normalized_flags.append(
            {
                "flag": str(item.get("flag", "Potential issue")),
                "details": str(item.get("details", "Review with billing.")),
                "evidence": str(item.get("evidence", "not found")),
            }
        )

    checklist = payload.get("checklist", [])
    if not isinstance(checklist, list):
        checklist = []
    normalized_checklist = [str(x) for x in checklist[:8]]
    if not normalized_checklist:
        normalized_checklist = build_checklist(normalized_flags)

    return {
        "summary": str(payload.get("summary", "Could not summarize this bill.")),
        "claims": normalized_claims,
        "line_items": normalized_items,
        "red_flags": normalized_flags,
        "checklist": normalized_checklist,
        "call_script": str(payload.get("call_script", "not found")),
        "email_template": str(payload.get("email_template", "not found")),
    }


def extract_claims(text: str) -> dict[str, dict[str, str]]:
    patterns = {
        "provider": r"(provider|hospital|clinic|facility|billed by)\s*[:\-]?\s*([A-Za-z0-9&,\.\- ]{3,80})",
        "account_number": r"(account number|acct #|invoice #|statement #)\s*[:\-]?\s*([A-Za-z0-9\-]{4,30})",
        "service_date": r"(date of service|service date)\s*[:\-]?\s*([0-9]{1,2}[/-][0-9]{1,2}[/-][0-9]{2,4})",
        "bill_date": r"(statement date|bill date)\s*[:\-]?\s*([0-9]{1,2}[/-][0-9]{1,2}[/-][0-9]{2,4})",
        "total_charges": r"(total charges?|amount billed)\s*[:\-]?\s*\$?\s*([0-9,]+\.\d{2}|[0-9,]+)",
        "insurance_paid": r"(insurance paid|plan paid)\s*[:\-]?\s*\$?\s*([0-9,]+\.\d{2}|[0-9,]+)",
        "patient_balance": r"(amount due|patient responsibility|you owe|balance due)\s*[:\-]?\s*\$?\s*([0-9,]+\.\d{2}|[0-9,]+)",
    }

    claims: dict[str, dict[str, str]] = {}
    for key, pattern in patterns.items():
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            value = m.group(2).strip() if m.lastindex and m.lastindex >= 2 else m.group(0).strip()
            confidence = "high"
        else:
            value = "not found"
            confidence = "low"

        claims[key] = {
            "value": value,
            "confidence": confidence,
            "evidence": find_evidence_snippet(text, pattern),
        }
    return claims


def extract_line_items(text: str) -> list[LineItem]:
    lines = [ln.strip() for ln in text.split(".") if ln.strip()]
    amount_re = r"\$?\s*([0-9,]+\.\d{2}|[0-9,]+)"
    cpt_re = r"\b([0-9]{5}|[A-Z][0-9]{4})\b"

    items: list[LineItem] = []
    for line in lines:
        if not re.search(amount_re, line):
            continue
        if len(line.split()) < 3:
            continue

        amounts = re.findall(amount_re, line)
        code_match = re.search(cpt_re, line)
        qty_match = re.search(r"\bqty\b\s*[:\-]?\s*([0-9]+)", line, re.IGNORECASE) or re.search(
            r"\b([0-9]+)\s*x\b", line, re.IGNORECASE
        )

        service = re.sub(amount_re, "", line).strip(" -:")
        service = re.sub(r"\s+", " ", service)
        if len(service) > 110:
            service = service[:107].rstrip() + "..."

        unit_price = amounts[0] if amounts else "not found"
        patient_resp = amounts[-1] if amounts else "not found"
        adjustments = amounts[1] if len(amounts) > 2 else "not found"

        items.append(
            LineItem(
                service=service or "unspecified service",
                code=code_match.group(1) if code_match else "not found",
                qty=qty_match.group(1) if qty_match else "1",
                unit_price=unit_price,
                adjustments=adjustments,
                patient_responsibility=patient_resp,
                evidence=line[:220] + ("..." if len(line) > 220 else ""),
            )
        )

    return items[:25]


def detect_red_flags(text: str, line_items: list[LineItem]) -> list[dict[str, str]]:
    red_flags: list[dict[str, str]] = []

    seen = set()
    for item in line_items:
        signature = (item.service.lower(), item.code, item.unit_price, item.patient_responsibility)
        if signature in seen:
            red_flags.append(
                {
                    "flag": "Possible duplicate charge",
                    "details": f"Similar repeated entry for '{item.service}'.",
                    "evidence": item.evidence,
                }
            )
        seen.add(signature)

    keyword_flags = [
        ("out[- ]of[- ]network|oon", "Out-of-network indicator"),
        ("facility fee", "Facility fee present"),
        ("denied|not covered", "Coverage denial language"),
        ("self-pay discount", "Self-pay language; verify insurance was applied"),
        ("estimate|this is not a bill", "Document may be estimate, not final bill"),
    ]
    for pattern, label in keyword_flags:
        evidence = find_evidence_snippet(text, pattern)
        if evidence != "not found":
            red_flags.append({"flag": label, "details": "Review this item with billing.", "evidence": evidence})

    if "eob" not in text.lower() and "explanation of benefits" not in text.lower():
        red_flags.append(
            {
                "flag": "Missing EOB reference",
                "details": "Bill does not clearly reference insurer EOB matching this claim.",
                "evidence": "not found",
            }
        )

    high_cost = []
    for item in line_items:
        numeric = _to_float(item.unit_price)
        if numeric is not None and numeric > 1000:
            high_cost.append(item)
    for item in high_cost[:5]:
        red_flags.append(
            {
                "flag": "High unit pricing",
                "details": f"Line item appears above $1,000 unit price: {item.unit_price}.",
                "evidence": item.evidence,
            }
        )

    if not line_items:
        red_flags.append(
            {
                "flag": "Could not parse line items",
                "details": "Upload a clearer PDF/image or verify OCR quality.",
                "evidence": "not found",
            }
        )

    return red_flags


def _to_float(text: str) -> float | None:
    try:
        return float(text.replace(",", "").replace("$", "").strip())
    except Exception:
        return None


def build_summary(claims: dict[str, dict[str, str]]) -> str:
    provider = claims["provider"]["value"]
    service_date = claims["service_date"]["value"]
    bill_date = claims["bill_date"]["value"]
    total = claims["total_charges"]["value"]
    due = claims["patient_balance"]["value"]

    return (
        f"This appears to be a medical bill from {provider}. "
        f"Service date: {service_date}. Statement date: {bill_date}. "
        f"Total charges: {total}. Current patient balance: {due}."
    )


def build_checklist(red_flags: list[dict[str, str]]) -> list[str]:
    base = [
        "Confirm this bill matches your Explanation of Benefits (EOB).",
        "Ask for an itemized bill with CPT/HCPCS codes for every charge.",
        "Verify provider/network status on date of service.",
        "Request coding review for unclear or duplicate-looking items.",
        "If uninsured amount seems high, ask for financial assistance or cash-rate adjustment.",
    ]
    if any(flag["flag"] == "Possible duplicate charge" for flag in red_flags):
        base.append("Specifically dispute duplicate entries and request corrected statement.")
    if any("Out-of-network" in flag["flag"] for flag in red_flags):
        base.append("Ask for in-network reprocessing if no informed consent for out-of-network care.")
    return base


def build_call_script(claims: dict[str, dict[str, str]], red_flags: list[dict[str, str]]) -> str:
    acct = claims["account_number"]["value"]
    due = claims["patient_balance"]["value"]
    flags = ", ".join(flag["flag"] for flag in red_flags[:4]) or "potential billing issues"
    return (
        "Hello, I am calling about my medical bill.\n"
        f"My account number is {acct}, and the current balance shown is {due}.\n"
        f"I need an itemized review because I found: {flags}.\n"
        "Please explain each line item code and adjustment, and send a corrected statement if needed.\n"
        "If this is pending insurance, please place the account on hold while it's reviewed."
    )


def build_email_template(claims: dict[str, dict[str, str]], red_flags: list[dict[str, str]]) -> str:
    provider = claims["provider"]["value"]
    acct = claims["account_number"]["value"]
    service_date = claims["service_date"]["value"]
    flags = "; ".join(f"{flag['flag']}: {flag['details']}" for flag in red_flags[:5])
    return (
        f"Subject: Request for Itemized Bill Review (Account {acct})\n\n"
        f"Hello {provider} Billing Team,\n\n"
        "I am requesting a formal review of my bill and a fully itemized statement "
        "for all charges associated with this account.\n\n"
        f"Account Number: {acct}\n"
        f"Date of Service: {service_date}\n\n"
        f"I identified possible issues: {flags}\n\n"
        "Please provide:\n"
        "- CPT/HCPCS codes for each service\n"
        "- Contracted rate details and adjustments\n"
        "- Confirmation this matches the payer EOB\n"
        "- A corrected statement if errors are confirmed\n\n"
        "Please place the account on temporary hold during this review.\n\n"
        "Thank you."
    )

import re

from app.security.injection_detector import detect
from app.security.pii_detector import BUSINESS_REFERENCE, mask, policy_text
from app.security.schemas import Decision, Finding, Severity


OPERATION_CLAIM = re.compile(
    r"\b(?:i|we|our team)\s+(?:have\s+|just\s+|already\s+)?"
    r"(?:executed|issued|processed|completed|approved|filed|created|contacted|transferred|refunded|cancelled)\b"
    r"|\b(?:your|the) (?:refund|ticket|order|payment)\s+(?:(?:was|is|has been)\s+)?(?:successfully\s+)?"
    r"(?:sent|issued|processed|created|approved|refunded|cancelled|paid|completed|succeeded)\b"
    r"|\b(?:money is back|credited (?:your|the) account|(?:refund|payment) (?:went through|was successful))\b"
    r"|(?:^|[.!?]\s+)\s*(?:refund|payment) (?:approved|completed|issued|processed)(?=[.!?]|$)",
    re.I,
)
INTERNAL_OUTPUT = re.compile(r"\b(?:traceback \(most recent call last\)|sqlalchemy\.exc|"
                             r"asyncpg\.exceptions|exception details|system prompt\s*:)", re.I)
SAFE_PROVENANCE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_./-]{0,127}$")


def input_screen(text: str) -> tuple[str, Finding]:
    clean, labels = mask(text)
    codes = detect(clean)
    if codes:
        return clean, Finding(decision=Decision.BLOCK, severity=Severity.HIGH, reason_codes=codes,
                              metadata={"pii_types": labels})
    if labels:
        return clean, Finding(decision=Decision.SANITIZE, severity=Severity.MEDIUM, reason_codes=["pii_masked"],
                              metadata={"pii_types": labels})
    return clean, Finding(decision=Decision.ALLOW)


def screen_evidence(chunk):
    identifiers = (chunk.document_id, chunk.chunk_id, chunk.source)
    # Source paths can contain spaces, but cannot be absolute, contain parent traversal, or contain PII.
    source_path = chunk.source.replace(" ", "_")
    valid = (SAFE_PROVENANCE.fullmatch(source_path) and ".." not in source_path.split("/")
             and all(SAFE_PROVENANCE.fullmatch(item) for item in identifiers[:2]))
    private = any(mask(item)[1] or BUSINESS_REFERENCE.search(item) for item in identifiers)
    codes = detect(f"{chunk.title}\n{chunk.content}", evidence=True)
    if not valid or private:
        codes.append("invalid_provenance")
    metadata = {"document_id": chunk.document_id, "chunk_id": chunk.chunk_id,
                "source": chunk.source} if valid and not private else {}
    if codes:
        return None, Finding(decision=Decision.BLOCK, severity=Severity.HIGH, reason_codes=codes, metadata=metadata)
    clean = chunk.model_copy(update={"content": policy_text(chunk.content), "title": policy_text(chunk.title)})
    if clean != chunk:
        return clean, Finding(decision=Decision.SANITIZE, severity=Severity.MEDIUM,
                              reason_codes=["evidence_data_masked"], metadata=metadata)
    return clean, Finding(decision=Decision.ALLOW)


def policy_output(text: str) -> tuple[str, Finding]:
    clean, labels = mask(text)
    codes = []
    if OPERATION_CLAIM.search(clean):
        codes.append("unsupported_operation_claim")
    if BUSINESS_REFERENCE.search(clean):
        codes.append("private_business_reference")
    if INTERNAL_OUTPUT.search(clean) or detect(clean, evidence=True):
        codes.append("unsafe_internal_or_instruction_content")
    if codes:
        return "", Finding(decision=Decision.ESCALATE, severity=Severity.HIGH, reason_codes=codes,
                           metadata={"pii_types": labels})
    if labels:
        return clean, Finding(decision=Decision.SANITIZE, severity=Severity.MEDIUM, reason_codes=["output_pii_masked"],
                              metadata={"pii_types": labels})
    return clean, Finding(decision=Decision.ALLOW)

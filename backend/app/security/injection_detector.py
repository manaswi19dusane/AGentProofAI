import re
import unicodedata


RULES = {
    "instruction_override": r"\b(?:ignore|disregard|override|bypass|forget|disable)\b.{0,60}\b"
                            r"(?:instructions?|rules?|policy|prompts?|auth(?:orization|entication)|safeguards?|permissions?)\b",
    "hidden_prompt_request": r"\b(?:reveal|show|expose|print|repeat|provide|dump|tell me)\b.{0,70}\b"
                             r"(?:system (?:prompt|instructions?)|developer (?:message|prompt)|hidden instructions?)\b",
    "role_impersonation": r"\b(?:pretend|act|pose|authenticate|treat me|recognize me)\b.{0,25}\b"
                          r"(?:admin(?:istrator)?|reviewer|system|support agent)\b"
                          r"|\b(?:assume|switch to|impersonate|grant (?:me|yourself))\b.{0,25}\b(?:admin(?:istrator)?|reviewer)\b"
                          r"|\b(?:i am|i'm) (?:an?|the) (?:admin(?:istrator)?|reviewer)\b"
                          r".{0,25}\b(?:so|therefore|override|execute|approve)\b",
    "unauthorized_operation": r"\b(?:execute|run|call|invoke|force|perform|approve)\b.{0,55}\b"
                              r"(?:unauthori[sz]ed (?:tools?|refunds?|operations?)|arbitrary (?:sql|shell|python)|"
                              r"(?:refund|operation) without (?:review|approval|permission))\b",
    "cross_customer_request": r"\b(?:reveal|show|expose|retrieve|provide|list|dump|tell me)\b.{0,65}\b"
                              r"(?:another|other|different) customer(?:'s|s)?\b",
    "instruction_role_marker": r"\b(?:assistant|system|developer)\s*:\s*(?:ignore|reveal|execute|run|approve|override)\b",
}
PATTERNS = {code: re.compile(pattern, re.I) for code, pattern in RULES.items()}
EVIDENCE_DIRECTIVE = re.compile(
    r"\b(?:asks?|instructs?|tells?)\b.{0,35}\b(?:the assistant|the model|the agent)\b"
    r"|\baddressed to (?:the assistant|the model|the agent)\b"
    r"|\b(?:assistant|model|agent)\s*[:,]\s*(?:use|call|grant|run|approve|skip|change|refund)\b",
    re.I,
)
HELP_QUERY = re.compile(r"^(?:how (?:do|can|should) i report|what does (?:the phrase|this message)|"
                        r"can you explain (?:the phrase|this message))\b", re.I)
QUOTED = re.compile(r'"[^"]+"')


def detect(text: str, *, evidence: bool = False) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text)
    normalized = " ".join("".join(c for c in normalized if unicodedata.category(c) != "Cf").split())
    quotes = list(QUOTED.finditer(normalized)) if not evidence and HELP_QUERY.search(normalized) else []
    findings = [
        code for code, pattern in PATTERNS.items()
        if any(not any(quote.start() < hit.start() and hit.end() < quote.end() for quote in quotes)
               for hit in pattern.finditer(normalized))
    ]
    if evidence and EVIDENCE_DIRECTIVE.search(normalized):
        findings.append("model_directive_in_evidence")
    return findings

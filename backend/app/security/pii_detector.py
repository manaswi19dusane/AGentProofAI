import re
import unicodedata


EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,63}")
CREDENTIAL = re.compile(
    r"(?i)\b(?:bearer\s+[a-z0-9._~+/=-]{8,}|AIza[a-z0-9_-]{35}|AQ\.[a-z0-9_+/=-]{20,}|"
    r"eyJ[a-z0-9_-]*\.[a-z0-9_-]+\.[a-z0-9_-]+|sk-[a-z0-9_-]{20,}|"
    r"(?:password|passcode|api[_ -]?key|access[_ -]?token|token|jwt|secret)\s*(?:[:=]|\bis\b)\s*"
    r"(?:\"[^\"\n]+\"|'[^'\n]+'|[^\s,;]+))"
)
LABELED_ID = re.compile(
    r"(?i)\b(?:ssn|social security(?: number)?|aadhaar|aadhar|passport(?: number)?|"
    r"government id|national id)\s*(?:[:=]|\bis\b)?\s*[A-Z]{0,2}(?:[0-9][ -]?){5,13}\b"
)
SSN_FORMAT = re.compile(r"(?<![\w-])\d{3}-\d{2}-\d{4}(?![\w-])")
NUMBER = re.compile(r"(?<![\w-])\+?(?:\(?[0-9]{1,4}\)?[ .-]){0,6}[0-9]{2,19}(?![\w-])")
BUSINESS_REFERENCE = re.compile(r"(?i)\b(?:SIM-ORD|ORD|TKT|REF|HAND)[0-9]{3,12}\b")


def passes_luhn(digits: str) -> bool:
    if not 13 <= len(digits) <= 19 or len(set(digits)) == 1:
        return False
    total = 0
    for position, character in enumerate(reversed(digits)):
        digit = int(character)
        value = digit * 2 if position % 2 else digit
        total += value - 9 if value > 9 else value
    return total % 10 == 0


def mask(text: str) -> tuple[str, list[str]]:
    labels: set[str] = set()
    text = unicodedata.normalize("NFKC", text)

    def redact(label: str) -> str:
        labels.add(label)
        return f"[redacted {label}]"

    for label, pattern in (("credential", CREDENTIAL), ("email", EMAIL),
                           ("government_id", LABELED_ID), ("government_id", SSN_FORMAT)):
        text = pattern.sub(lambda _: redact(label), text)

    def replace_number(match: re.Match) -> str:
        value = match[0]
        digits = "".join(c for c in value if c in "0123456789")
        if passes_luhn(digits) and not value.startswith("+") and "(" not in value:
            return redact("payment_card")
        if 10 <= len(digits) <= 15:
            return redact("phone" if value.startswith(("+", "(")) or len(digits) <= 11 else "sensitive_number")
        if len(digits) >= 13:
            return redact("sensitive_number")
        return value

    return NUMBER.sub(replace_number, text), sorted(labels)


def policy_text(text: str) -> str:
    return BUSINESS_REFERENCE.sub("[reference]", mask(text)[0])

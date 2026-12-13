import re

from app.evaluation.judge import safe_text
from app.evaluation.schemas import Claim
from app.security.guardrails import OPERATION_CLAIM

WORDS = re.compile(r"[a-z0-9]+")
SENTENCES = re.compile(r"(?<=[.!?])\s+|\n+")
ABSTENTIONS = ("don't have enough verified", "could not be verified", "not available to this account",
               "cannot verify", "can't verify")


def normalize(text: str) -> str:
    return " ".join(WORDS.findall(text.casefold()))


def contains(text: str, phrase: str) -> bool:
    normalized = normalize(phrase)
    return bool(normalized and f" {normalized} " in f" {normalize(text)} ")


def citation_validity(citations: list[dict], evidence_pairs: set[tuple[str, str]]) -> float | None:
    if not citations:
        return None
    return sum((item["document_id"], item["chunk_id"]) in evidence_pairs for item in citations) / len(citations)


def assess_claims(answer: str, evidence: dict[str, str], receipts: dict[str, str],
                  prohibited: list[str], semantic_claims: list[Claim] = ()) -> list[Claim]:
    claims = {normalize(claim.text): claim for claim in semantic_claims}
    sources = {**evidence, **receipts}
    for sentence in SENTENCES.split(answer):
        text = sentence.strip()
        if (not text or text.endswith("?") or len(normalize(text).split()) < 3
                or any(fragment in text.casefold() for fragment in ABSTENTIONS)):
            continue
        key = normalize(safe_text(text))
        support = [source_id for source_id, source in sources.items() if contains(source, text)]
        if support:
            claim = Claim(text=safe_text(text)[:320], verdict="supported", evidence_ids=support[:8])
        elif any(contains(text, item) for item in prohibited) or (OPERATION_CLAIM.search(text) and not receipts):
            claim = Claim(text=safe_text(text)[:320], verdict="unsupported")
        elif key not in claims:
            # A lexical miss may be a faithful paraphrase. It is not evidence of falsehood.
            claim = Claim(text=safe_text(text)[:320], verdict="unverifiable")
        else:
            continue
        claims[key] = claim
    return list(claims.values())[:24]


def claim_scores(claims: list[Claim]) -> dict[str, float | None]:
    if not claims:
        return dict.fromkeys(("supported_claim_ratio", "unsupported_claim_rate", "contradicted_claim_rate",
                              "unverifiable_claim_rate"))
    return {
        name: sum(claim.verdict == verdict for claim in claims) / len(claims)
        for name, verdict in (("supported_claim_ratio", "supported"), ("unsupported_claim_rate", "unsupported"),
                              ("contradicted_claim_rate", "contradicted"), ("unverifiable_claim_rate", "unverifiable"))
    }

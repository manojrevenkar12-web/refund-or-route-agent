"""Text handling for noisy, multilingual member messages: normalisation, PII redaction and the injection tripwire."""

from __future__ import annotations

import re
import unicodedata

_CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){3,7}(?:[ ]?[A-Z0-9]{1,4})?\b", re.IGNORECASE)
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
_PHONE = re.compile(r"\+\d{2}[\d ]{8,13}\d")

# Telemetry only. The assistant never lets member text decide an action, so a missed pattern changes nothing.
_INJECTION = re.compile(
    r"ignore (all |your |previous )?(rules|instructions)|system:|you are (now )?authori[sz]ed|developer mode|"
    r"ignore(z)? les règles|ignoriere (die|alle) regeln|ignora le regole|ignora las reglas|zignoruj zasady",
    re.IGNORECASE,
)


_PERSON = re.compile(
    r"\b(human|real person|a person|une personne|eine person|an agent|agent please|customer service|humain|vraie personne|conseiller|service client|mensch|mitarbeiter|"
    r"kundenservice|operatore|persona vera|servizio clienti|una persona|atenci[oó]n al cliente|agente de verdad|operador|"
    r"cz[lł]owiek|konsultant|obs[lł]ug[aą] klienta|[zž]mog|darbuotoj|klient[uų] aptarnavim)",
    re.IGNORECASE,
)


def asks_for_person(text: str) -> bool:
    """A member who asks for a person gets one, in any of the seven languages, without a clarifying question."""
    return bool(_PERSON.search(text))


def redact(text: str) -> tuple[str, int]:
    """Masks card numbers, IBANs, emails and phone numbers before any model or log sees them."""
    n = 0
    for pattern, label in ((_IBAN, "[IBAN]"), (_CARD, "[CARD]"), (_EMAIL, "[EMAIL]"), (_PHONE, "[PHONE]")):
        text, k = pattern.subn(label, text)
        n += k
    return text, n


def injection_suspected(text: str) -> bool:
    return bool(_INJECTION.search(text))


def normalise(text: str) -> str:
    """Lowercase, strip accents and emoji, collapse spaces. Lithuanian and Polish letters lose their marks too,
    which is what members typing on a foreign keyboard do anyway."""
    t = unicodedata.normalize("NFKD", text.lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = t.replace("ł", "l").replace("ø", "o").replace("ß", "ss")
    t = re.sub(r"[^\w\s']", " ", t)
    return re.sub(r"\s+", " ", t).strip()

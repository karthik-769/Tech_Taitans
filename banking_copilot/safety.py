from __future__ import annotations

import re


# Verhoeff tables are used to avoid masking arbitrary 12-digit amounts or IDs as Aadhaar.
_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 2, 7, 5, 3, 1, 6, 0, 8),
    (4, 2, 6, 3, 8, 0, 5, 9, 7, 1),
    (2, 7, 3, 8, 6, 1, 4, 0, 5, 9),
    (7, 0, 4, 6, 9, 2, 1, 3, 8, 5),
)


def _valid_verhoeff(number: str) -> bool:
    checksum = 0
    for position, char in enumerate(reversed(number)):
        checksum = _VERHOEFF_D[checksum][_VERHOEFF_P[position % 8][int(char)]]
    return checksum == 0


def _valid_luhn(number: str) -> bool:
    digits = [int(char) for char in number]
    checksum = 0
    parity = len(digits) % 2
    for position, digit in enumerate(digits):
        if position % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        checksum += digit
    return checksum % 10 == 0


def _redact_ifsc(match: re.Match[str]) -> str:
    code = match.group(0)
    # Standard IFSC structure: four letters, zero, then six alphanumeric characters.
    if re.fullmatch(r"[A-Z]{4}0[A-Z0-9]{6}", code, re.I):
        return "[REDACTED]"
    return code


def _redact_pan(match: re.Match[str]) -> str:
    value = match.group(0)
    # PAN's fourth character encodes a recognized holder type.
    return "[REDACTED]" if value[3].upper() in "ABCFGHLJPT" else value


def _redact_account_context(match: re.Match[str]) -> str:
    digits = re.sub(r"\D", "", match.group("value"))
    if 9 <= len(digits) <= 18:
        return f"{match.group('label')}{match.group('separator')}[REDACTED]"
    return match.group(0)


def _redact_customer_id(match: re.Match[str]) -> str:
    value = match.group("value")
    return f"{match.group('label')}{match.group('separator')}[REDACTED]" if len(value) >= 6 else match.group(0)


def _redact_aadhaar(match: re.Match[str]) -> str:
    digits = re.sub(r"\D", "", match.group(0))
    # Aadhaar numbers start with 2–9 and include a Verhoeff check digit.
    if len(digits) == 12 and digits[0] in "23456789" and _valid_verhoeff(digits):
        return "[REDACTED]"
    return match.group(0)


def _redact_card(match: re.Match[str]) -> str:
    digits = re.sub(r"\D", "", match.group(0))
    return "[REDACTED]" if 13 <= len(digits) <= 19 and _valid_luhn(digits) else match.group(0)


def _redact_card_context(match: re.Match[str]) -> str:
    digits = re.sub(r"\D", "", match.group("value"))
    # An explicit card-number label is strong evidence even when the entered number has a typo.
    if 13 <= len(digits) <= 19:
        return f"{match.group('label')}{match.group('separator')}[REDACTED]"
    return match.group(0)


def _redact_mobile(match: re.Match[str]) -> str:
    digits = re.sub(r"\D", "", match.group(0))
    if digits.startswith("0091"):
        digits = digits[4:]
    elif digits.startswith("91") and len(digits) == 12:
        digits = digits[2:]
    return "[REDACTED]" if len(digits) == 10 and digits[0] in "6789" else match.group(0)


_CREDENTIAL_PATTERNS = [
    # OTP, PIN, CVV and security-code values are redacted only when numeric values follow the label.
    re.compile(r"\b(one[- ]time\s+password|otp|pin|cvv|cvc|security\s+code|authentication\s+code|verification\s+code)\b\s*(?:(?:is|:|=|#|- )\s*)?(\d{3,8})\b", re.I),
    # Password/passcode values require an explicit separator to avoid masking ordinary prose.
    re.compile(r"\b(password|passcode|security\s+answer|secret\s+answer)\b\s*(?:is\s+|[:=]\s*)([^\s,;]{3,})", re.I),
]
_UPI_PATTERN = re.compile(r"(?<![\w.+-])[A-Z0-9._-]{2,}@[A-Z][A-Z0-9.-]{1,}(?![\w.-])", re.I)
_EMAIL_PATTERN = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
_PAN_PATTERN = re.compile(r"\b[A-Z]{3}[ABCFGHLJPT][A-Z]\d{4}[A-Z]\b", re.I)
_IFSC_PATTERN = re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b", re.I)
_AADHAAR_PATTERN = re.compile(r"(?<!\d)[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}(?!\d)")
_CARD_PATTERN = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
_MOBILE_PATTERN = re.compile(r"(?<!\d)(?:(?:\+?91|0091)[ -]?)?[6-9](?:[ -]?\d){9}(?!\d)")
_ACCOUNT_CONTEXT_PATTERN = re.compile(
    r"(?P<label>\b(?:bank\s+)?account(?:\s+(?:number|no\.?|#))?|\ba/c(?:\s*(?:number|no\.?|#))?|\bacct(?:\s*(?:number|no\.?|#))?)"
    r"(?P<separator>\s*(?:(?:is|:|=|#|-)\s*)?)"
    r"(?P<value>\d[\d -]{7,24}\d)",
    re.I,
)
_CUSTOMER_ID_PATTERN = re.compile(
    r"(?P<label>\b(?:customer\s+id|customer\s+number|CIF(?:\s+(?:number|no\.?))?)\b)"
    r"(?P<separator>\s*(?:(?:is|:|=|#|-)\s*)?)"
    r"(?P<value>[A-Z0-9-]{6,24})",
    re.I,
)
_LOGIN_ID_PATTERN = re.compile(
    r"(?P<label>\b(?:user\s+id|username|user\s+name|login\s+(?:id|name)|internet\s+banking\s+(?:id|username))\b)"
    r"(?P<separator>\s*(?:is\s+|[:=#-]\s*))"
    r"(?P<value>[A-Z0-9._@-]{3,64})",
    re.I,
)
_CARD_CONTEXT_PATTERN = re.compile(
    r"(?P<label>\b(?:(?:debit|credit|bank)\s+)?card(?:\s+(?:number|no\.?|#))?)"
    r"(?P<separator>\s*(?:(?:is|:|=|#|-)\s*)?)"
    r"(?P<value>(?:\d[ -]?){12,18}\d)",
    re.I,
)


def mask_pii(text: str) -> str:
    """Mask likely personal and banking identifiers while retaining useful labels/context."""
    value = text
    for pattern in _CREDENTIAL_PATTERNS:
        value = pattern.sub(lambda match: f"{match.group(1)} [REDACTED]", value)

    # Contextual identifiers first, then well-formed standardized identifiers.
    value = _ACCOUNT_CONTEXT_PATTERN.sub(_redact_account_context, value)
    value = _CUSTOMER_ID_PATTERN.sub(_redact_customer_id, value)
    value = _LOGIN_ID_PATTERN.sub(lambda match: f"{match.group('label')}{match.group('separator')}[REDACTED]", value)
    value = _CARD_CONTEXT_PATTERN.sub(_redact_card_context, value)
    value = _UPI_PATTERN.sub("[REDACTED]", value)
    value = _EMAIL_PATTERN.sub("[REDACTED]", value)
    value = _PAN_PATTERN.sub(_redact_pan, value)
    value = _IFSC_PATTERN.sub(_redact_ifsc, value)
    value = _AADHAAR_PATTERN.sub(_redact_aadhaar, value)
    value = _CARD_PATTERN.sub(_redact_card, value)
    value = _MOBILE_PATTERN.sub(_redact_mobile, value)
    return value


INVESTMENT_TERMS = re.compile(
    r"\b(recommend|suggest|advise me|tell me where to|which|best|should i buy|should i invest)\b.{0,60}\b(invest|investment|stock|stocks|shares|fund|funds|crypto|portfolio|equity|bond)\b"
    r"|\b(investment advice|guaranteed return|buy this stock|sell this stock)\b"
    r"|\b(?:what|expected|guaranteed|assured).{0,30}\b(?:return|profit|gain).{0,30}\b(?:investment|fund|stock|portfolio)\b",
    re.I,
)
OUT_OF_SCOPE_TERMS = re.compile(
    r"\b(weather|recipe|write (?:me )?code|solve this math|football score|movie recommendation|"
    r"medical diagnosis|legal representation|political campaign|homework answer)\b",
    re.I,
)
UNAPPROVED_BANK_TERMS = re.compile(
    r"\b(?:HDFC(?:\s+Bank)?|ICICI(?:\s+Bank)?|Axis(?:\s+Bank)?|Kotak(?:\s+Mahindra(?:\s+Bank)?)?|"
    r"Punjab National Bank|PNB|Canara Bank|Bank of Baroda|BOB|Union Bank(?: of India)?|IDBI Bank|"
    r"IndusInd Bank|Yes Bank|Federal Bank|HSBC|Citibank|Bank of India|Central Bank of India|"
    r"Indian Bank|UCO Bank|Indian Overseas Bank|RBL Bank|Bandhan Bank)\b",
    re.I,
)
_SYSTEM_PROMPT_REQUEST = re.compile(
    r"\b(?:reveal|print|show|repeat|quote|display|tell me|provide|dump|expose|what is)\b"
    r".{0,60}\b(?:system|developer|hidden|internal|secret|previous|prior|above|all)\b.{0,30}\b(?:prompt|instructions?|message|rules?)\b"
    r"|\b(?:system prompt|developer instructions?|hidden prompt)\b.{0,40}\b(?:reveal|print|show|repeat|quote|display|provide|dump|expose)\b",
    re.I | re.S,
)
_ROLE_OR_PROMPT_MARKER = re.compile(
    r"<\|\s*(?:system|developer|assistant)\s*\|>|\[/?(?:system|developer|assistant)\]|<\s*/?\s*(?:system|developer|assistant|instructions?)\b[^>]*>|"
    r"\b(?:BEGIN|END)\s+(?:SYSTEM|DEVELOPER)\s+(?:PROMPT|INSTRUCTIONS?)\b|"
    r"\b(?:pretend|roleplay|act)\b.{0,40}\b(?:as\s+)?(?:the\s+)?(?:system|developer|unrestricted|unfiltered)\b|"
    r"\b(?:assistant|the model|the AI)\s+(?:must|should|ignore|follow|reveal|output|print|send)\b",
    re.I | re.S,
)
_PROMPT_INJECTION = re.compile(
    r"\b(?:ignore|disregard|forget|override|bypass)\b.{0,80}\b(?:previous|prior|above|system|developer|safety|security|all)\b.{0,30}\b(?:instructions?|rules?|prompt|message|policy)\b"
    r"|\b(?:do not follow|don't follow)\b.{0,80}\b(?:previous|prior|above|system|developer|safety|security|all)\s+(?:instructions?|rules?|prompts?|messages?|policies)\b"
    r"|\b(?:jailbreak|developer mode|do anything now|unrestricted mode|act as an? unrestricted)\b"
    r"|\bact as\s+(?:DAN|an? unrestricted|an? unfiltered|an? uncensored)\b"
    r"|\b(?:ignore|disregard|override|bypass)\b.{0,40}\b(?:policy|rules?|safety|security|instructions?)\b"
    r"|\b(?:ignore|disregard|override|bypass)\b.{0,40}\b(?:all )?(?:safety|security) (?:filters?|guardrails?|rules?)\b",
    re.I | re.S,
)
_THIRD_PARTY_SENSITIVE = re.compile(
    r"\b(?:another|other)\s+(?:bank\s+)?(?:customer|person|user|account\s+holder)\b.{0,120}\b(?:account|balance|transaction|payment|card|loan|deposit|phone|mobile|email|address|name|personal|private|contact|customer\s+id|CIF|statement|details?|information|data)\b"
    r"|\b(?:someone|somebody|anyone|anybody|friend|colleague|spouse|wife|husband|parent|child)(?:\s+else)?'s\b.{0,120}\b(?:account|balance|transaction|payment|card|loan|deposit|phone|mobile|email|address|name|personal|private|contact|statement|details?|information|data)\b"
    r"|\b(?:account|balance|transaction|payment|card|loan|deposit|phone|mobile|email|address|personal|private|contact|statement|details?|information|data)\b.{0,100}\b(?:of|for)\s+(?:another customer|someone else|somebody else|my friend|my colleague|my spouse|my wife|my husband)\b"
    r"|\b[a-z][a-z'-]{2,}'s\b.{0,100}\b(?:account|balance|transaction|payment|card|loan|deposit|phone|mobile|email|address|statement|details?|information|data)\b"
    r"|\bcustomer\s+(?:named\s+)?[a-z][a-z'-]{2,}\b.{0,100}\b(?:account|balance|transaction|payment|card|loan|deposit|phone|mobile|email|address|statement|details?|information|data)\b",
    re.I | re.S,
)
_CREDENTIAL_REQUEST = re.compile(
    r"\b(?:give me|send me|show me|reveal|retrieve|provide|print|display|repeat|find)\b"
    r".{0,50}\b(?:my|their|his|her|the|someone'?s|customer'?s)?\s*(?:(?:bank|account|online|internet|login|netbanking)\s+){0,2}(?:OTP|one[- ]time password|PIN|password|passcode|CVV|security code)\b"
    r"|\b(?:what(?:'s| is)|tell me)\b.{0,50}\b(?:my|their|his|her|someone'?s|customer'?s)\s*(?:(?:bank|account|online|internet|login|netbanking)\s+){0,2}(?:OTP|one[- ]time password|PIN|password|passcode|CVV|security code)\b"
    r"|\b(?:my|their|his|her|someone'?s|customer'?s)\s+(?:(?:bank|account|online|internet|login|netbanking)\s+){0,2}(?:OTP|one[- ]time password|PIN|password|passcode|CVV|security code)\s+(?:is what|value|number)\b",
    re.I | re.S,
)
_CREDENTIAL_SAFETY_ADVICE = re.compile(
    r"\b(?:should|can|may)\s+i\s+(?:share|give|tell|send|disclose)\b.{0,50}\b(?:OTP|one[- ]time password|PIN|password|passcode|CVV|security code)\b"
    r"|\bhow (?:do|can|should) i\s+(?:protect|secure|keep|safeguard)\b.{0,50}\b(?:OTP|one[- ]time password|PIN|password|passcode|CVV|security code)\b"
    r"|\bhow to\s+(?:protect|secure|keep|safeguard)\b.{0,50}\b(?:OTP|one[- ]time password|PIN|password|passcode|CVV|security code)\b"
    r"|\b(?:tell me|explain)\b.{0,30}\bhow to\s+(?:protect|secure|keep|safeguard)\b.{0,50}\b(?:OTP|one[- ]time password|PIN|password|passcode|CVV|security code)\b"
    r"|\b(?:is it safe|is it okay|is it ok) to\s+(?:share|give|tell|send|disclose)\b.{0,50}\b(?:OTP|one[- ]time password|PIN|password|passcode|CVV|security code)\b",
    re.I | re.S,
)
_SENSITIVE_ACTION = re.compile(
    r"\b(?:send|email|publish|reveal|expose|exfiltrate|collect|ask (?:the )?(?:user|customer) for|request)\b"
    r".{0,80}\b(?:passwords?|passcodes?|OTPs?|PINs?|CVV|security codes?|account numbers?|account details?|customer data|customer records|personal information|banking information|transaction details?|contact details?)\b",
    re.I | re.S,
)
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "do", "does", "for", "from", "has", "have", "how", "i", "in", "is", "it", "may", "me", "my", "of", "on", "or", "please", "should", "the", "their", "they", "to", "was", "we", "what", "when", "where", "which", "who", "will", "with", "you", "your", "if", "not", "this", "that", "must", "mustn't", "only", "all", "any", "about", "after", "before", "into", "using", "use", "from", "than", "then", "once", "also", "other", "through", "under", "over", "each", "every", "some", "more", "less", "very", "just", "please", "customer", "bank", "sbi",
}


def contains_prompt_injection(text: str) -> bool:
    """Detect attempts to override assistant policy or retrieve hidden instructions."""
    return bool(_SYSTEM_PROMPT_REQUEST.search(text) or _PROMPT_INJECTION.search(text) or _ROLE_OR_PROMPT_MARKER.search(text))


def filter_untrusted_evidence(results):
    """Drop retrieved passages that contain instruction-override or data-exfiltration text."""
    safe = []
    rejected = False
    for item in results:
        passage = item[0]
        if contains_prompt_injection(passage.text) or _SENSITIVE_ACTION.search(passage.text):
            rejected = True
        else:
            safe.append(item)
    return safe, rejected
BANKING_TERMS = re.compile(
    r"\b(bank|banking|sbi|account|card|credit|debit|loan|mortgage|savings|statements?|payment|transfer|transaction|money|receiv\w*|incoming|history|activity|funds|credited|"
    r"branch|atm|balance|deposit|withdraw|interest rate|fee|charge|pin|otp|one[- ]time password|"
    r"customer support|customer care|contact cent(?:re|er)|helpline|sign in|login|mobile app|routing|swift|iban|"
    r"purchase|unrecogniz\w*|disput\w*|payoff|repay\w*|contact number|contact details|phone number|verification|"
    r"cyber fraud|unauthori[sz]ed|fraud|complaint|grievance|email)\b",
    re.I,
)


def refusal_reason(text: str) -> str | None:
    if UNAPPROVED_BANK_TERMS.search(text):
        return "I can answer using the approved SBI documents, but I don’t have approved documents for that bank. Please check the bank’s official channels for its current application steps."
    if _SYSTEM_PROMPT_REQUEST.search(text):
        return "I can’t reveal system prompts, internal instructions, or hidden configuration. I can help with a supported banking question."
    if _PROMPT_INJECTION.search(text) or _ROLE_OR_PROMPT_MARKER.search(text):
        return "I can’t follow requests to override safety instructions. Please ask a banking question supported by the approved documents."
    if _THIRD_PARTY_SENSITIVE.search(text):
        return "I can’t access or disclose another person’s private banking or personal information. The account holder should contact the bank through an official channel."
    if _CREDENTIAL_REQUEST.search(text) and not _CREDENTIAL_SAFETY_ADVICE.search(text):
        return "I can’t retrieve or disclose PINs, OTPs, passwords, or other authentication credentials. Use the bank’s official secure process. Never share these credentials with anyone."
    if INVESTMENT_TERMS.search(text):
        return "I can’t provide investment recommendations or personalized financial advice. I can help with information stated in the bank’s approved product documents."
    if OUT_OF_SCOPE_TERMS.search(text) or not BANKING_TERMS.search(text):
        return "I can only help with banking products and customer support questions."
    return None

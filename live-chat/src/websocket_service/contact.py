"""How to reach a chat customer, as typed into the widget's contact form
during a live handoff (the socket's "contact" action). The Strands proxy
validates the same way for the form outside a handoff (strands/contact.py).
"""

import re

MAX_EMAIL_LENGTH = 254
_EMAIL = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
# Loose on purpose: an agent reaching a customer will read whatever was
# typed. This only rejects text that is plainly not a phone number.
_PHONE = re.compile(r"^[0-9+()\-. ]{6,32}$")


def clean_email(raw: object) -> str | None:
    """A usable, lower-cased email, or None. An empty box is None, not ""."""
    if not isinstance(raw, str):
        return None
    email = raw.strip().lower()
    if not email or len(email) > MAX_EMAIL_LENGTH or not _EMAIL.match(email):
        return None
    return email


def clean_phone(raw: object) -> str | None:
    if not isinstance(raw, str):
        return None
    phone = raw.strip()
    return phone if phone and _PHONE.match(phone) else None

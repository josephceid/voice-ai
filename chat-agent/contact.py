import re

_MAX_EMAIL_LENGTH = 254
_EMAIL = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
_PHONE = re.compile(r"^[0-9+()\-. ]{6,32}$")
_EMAIL_IN_TEXT = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}")


def clean_email(raw: object) -> str | None:
    """A usable, lower-cased email, or None."""
    if not isinstance(raw, str):
        return None
    email = raw.strip().lower()
    if not email or len(email) > _MAX_EMAIL_LENGTH or not _EMAIL.match(email):
        return None
    return email


def clean_phone(raw: object) -> str | None:
    if not isinstance(raw, str):
        return None
    phone = raw.strip()
    return phone if phone and _PHONE.match(phone) else None


def email_in_text(text: str) -> str | None:
    """The one email a customer typed into their message - none if they typed two."""
    found = {match.lower() for match in _EMAIL_IN_TEXT.findall(text)}
    if len(found) != 1:
        return None
    return clean_email(found.pop())

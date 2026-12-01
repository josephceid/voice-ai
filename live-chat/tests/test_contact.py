from websocket_service.contact import clean_email, clean_phone


def test_clean_email_lowercases_and_rejects_blanks_and_junk() -> None:
    assert clean_email(" Jo@Example.com ") == "jo@example.com"
    assert clean_email("") is None
    assert clean_email("not an email") is None
    assert clean_email(None) is None


def test_clean_phone_keeps_what_a_person_would_dial() -> None:
    assert clean_phone("+44 (0)7700 900123") == "+44 (0)7700 900123"
    assert clean_phone("call me") is None

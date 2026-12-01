from unittest.mock import MagicMock, patch

from voice_ai.pipeline.call_control import CallTerminator


def test_call_terminator_ends_the_call_via_the_rest_api() -> None:
    fake_client = MagicMock()

    with (
        patch("twilio.rest.Client", return_value=fake_client),
        patch("time.sleep") as fake_sleep,
    ):
        terminator = CallTerminator(account_sid="ACtest", auth_token="secret")
        terminator.end_call("CA123")

    fake_sleep.assert_called_once()
    fake_client.calls.assert_called_once_with("CA123")
    fake_client.calls.return_value.update.assert_called_once_with(status="completed")


def test_call_terminator_swallows_failures_rather_than_breaking_the_call() -> None:
    # Ending the call is a nice-to-have - a Twilio API failure here must
    # never propagate, since the caller can just hang up manually.
    fake_client = MagicMock()
    fake_client.calls.return_value.update.side_effect = RuntimeError("boom")

    with (
        patch("twilio.rest.Client", return_value=fake_client),
        patch("time.sleep"),
    ):
        terminator = CallTerminator(account_sid="ACtest", auth_token="secret")
        terminator.end_call("CA123")  # must not raise

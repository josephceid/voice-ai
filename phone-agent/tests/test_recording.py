from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from voice_ai.pipeline.recording import RecordingStore


@pytest.mark.asyncio
async def test_recording_store_downloads_dual_channel_and_uploads_to_s3() -> None:
    fake_s3 = MagicMock()
    fake_response = MagicMock()
    fake_response.read.return_value = b"audio-bytes"
    fake_urlopen = MagicMock()
    fake_urlopen.return_value.__enter__.return_value = fake_response

    session_store = MagicMock()
    session_store.set_recording_key = AsyncMock()
    with (
        patch("boto3.client", return_value=fake_s3),
        patch("urllib.request.urlopen", fake_urlopen),
    ):
        store = RecordingStore(
            bucket_name="voice-ai-recordings-dev",
            region="eu-west-2",
            account_sid="ACtest",
            auth_token="secret",
            session_store=session_store,
        )
        await store.store_recording(
            call_id="CA123",
            recording_sid="RE123",
            recording_url="https://api.twilio.com/recordings/RE123",
        )

    requested = fake_urlopen.call_args.args[0]
    assert requested.full_url == "https://api.twilio.com/recordings/RE123.wav?RequestedChannels=2"
    assert requested.get_header("Authorization").startswith("Basic ")

    fake_s3.put_object.assert_called_once_with(
        Bucket="voice-ai-recordings-dev",
        Key="CA123/RE123.wav",
        Body=b"audio-bytes",
        ContentType="audio/wav",
    )
    # Links the recording back onto the session so the customer portal
    # (web/) can generate a presigned URL for it.
    session_store.set_recording_key.assert_called_once_with("CA123", "CA123/RE123.wav")

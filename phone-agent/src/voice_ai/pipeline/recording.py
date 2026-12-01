"""Real call recording: <Start><Recording> in main.py's _build_twiml()
starts a Twilio-side recording declaratively, as part of the same TwiML
response that sets up <Connect><Stream> - RecordingStore below mirrors the
finished recording into S3 once Twilio's recording-status callback
reports it's ready.

Started life as a REST-API call (`client.calls(sid).recordings.create()`)
instead of TwiML - abandoned after it returned a consistent 404 on every
real call despite exhaustively confirmed-correct credentials and account
(Twilio's own Usage/Records.json showed real calls counted/billed under
the exact account being used). Working theory: that REST mechanism doesn't
support calls bridged via <Connect><Stream> - a platform limitation, not a
bug on our side. <Start><Recording> sidesteps it entirely by never making
that REST call at all - see CLAUDE.md for the full story.

Not a swappable pipeline interface like stt.py/tts.py/llm.py - this talks
directly to Twilio's own API (which the rest of the pipeline never does;
audio arrives/leaves via the Media Streams WebSocket), so there's no
alternative provider to swap in. Kept alongside the other pipeline/ modules
for layout consistency, same reasoning as tools.py.
"""

import asyncio
import base64
import urllib.request

from voice_ai.pipeline.session import SessionStore


class RecordingStore:
    """Downloads a finished Twilio recording and mirrors it into S3, keyed
    by call_id/recording_sid."""

    def __init__(
        self,
        bucket_name: str,
        region: str,
        account_sid: str,
        auth_token: str,
        session_store: SessionStore,
    ) -> None:
        import boto3

        self._bucket_name = bucket_name
        self._s3 = boto3.client("s3", region_name=region)
        self._account_sid = account_sid
        self._auth_token = auth_token
        self._session_store = session_store

    async def store_recording(self, call_id: str, recording_sid: str, recording_url: str) -> None:
        audio = await asyncio.to_thread(self._download, recording_url)
        key = f"{call_id}/{recording_sid}.wav"
        await asyncio.to_thread(
            self._s3.put_object,
            Bucket=self._bucket_name,
            Key=key,
            Body=audio,
            ContentType="audio/wav",
        )
        # Links the recording back onto the session so the customer portal
        # (web/) can generate a presigned URL for it - this call runs inside
        # a FastAPI BackgroundTask (main.py's recording_status()), which
        # does have an event loop, unlike SessionStore.record_order_lookup_sync's
        # caller.
        await self._session_store.set_recording_key(call_id, key)

    def _download(self, recording_url: str) -> bytes:
        # Dual-channel to match recording_channels="dual" set when the
        # recording was started. Whole file loaded into memory - fine for
        # these short order-status calls; revisit (stream + multipart
        # upload) if call durations grow meaningfully.
        request = urllib.request.Request(f"{recording_url}.wav?RequestedChannels=2")
        credentials = base64.b64encode(f"{self._account_sid}:{self._auth_token}".encode()).decode()
        request.add_header("Authorization", f"Basic {credentials}")
        with urllib.request.urlopen(request) as response:  # noqa: S310 - fixed Twilio API host, not user input
            return response.read()

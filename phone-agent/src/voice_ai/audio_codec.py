"""8-bit mu-law <-> 16-bit linear PCM conversion for Twilio Media Streams,
which sends/expects audio/x-mulaw - everything else in this pipeline
(webrtcvad, Transcribe, the TTS providers) works in 16-bit PCM, so this is
the one boundary that needs a codec step.

Uses the stdlib `audioop` module: deprecated since Python 3.11, removed in
3.13 (PEP 594). Fine while this project targets 3.12 (see
pyproject.toml's requires-python) - `audioop` is still present there. On a
3.13 upgrade, swap this for the `audioop-lts` PyPI package (same function
names, drop-in replacement) - it only supports Python >=3.13, which is why
it isn't used already.
"""

import audioop  # noqa: deprecated in 3.12, removed in 3.13 - see module docstring

_SAMPLE_WIDTH_BYTES = 2  # 16-bit PCM


def ulaw_to_pcm16(ulaw_bytes: bytes) -> bytes:
    return audioop.ulaw2lin(ulaw_bytes, _SAMPLE_WIDTH_BYTES)


def pcm16_to_ulaw(pcm16_bytes: bytes) -> bytes:
    return audioop.lin2ulaw(pcm16_bytes, _SAMPLE_WIDTH_BYTES)

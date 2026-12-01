from voice_ai.audio_codec import pcm16_to_ulaw, ulaw_to_pcm16


def test_ulaw_decode_produces_16_bit_pcm() -> None:
    ulaw_bytes = bytes([0x00, 0xFF, 0x7F, 0x80])

    pcm = ulaw_to_pcm16(ulaw_bytes)

    assert len(pcm) == len(ulaw_bytes) * 2  # 8-bit mu-law -> 16-bit PCM per sample


def test_ulaw_pcm_round_trip_is_stable_except_for_the_negative_zero_byte() -> None:
    # G.711 mu-law decode picks a fixed PCM value per byte; re-encoding that
    # exact value should quantize back to the same byte for 255 of the 256
    # possible bytes - the invariant this pipeline actually depends on
    # (inbound audio round-trips through PCM for VAD/Transcribe, then back
    # to mu-law for playback).
    #
    # The one exception, 0x7F, is standard G.711 behaviour, not a bug: 0x7F
    # and 0xFF both represent zero amplitude ("negative zero" and "positive
    # zero"), and a standards-compliant encoder canonicalizes true-zero PCM
    # to one of them (0xFF here) - see test below.
    all_ulaw_bytes = bytes(b for b in range(256) if b != 0x7F)

    pcm = ulaw_to_pcm16(all_ulaw_bytes)
    re_encoded = pcm16_to_ulaw(pcm)

    assert re_encoded == all_ulaw_bytes


def test_negative_and_positive_zero_ulaw_bytes_decode_to_the_same_pcm_silence() -> None:
    negative_zero_pcm = ulaw_to_pcm16(b"\x7f")
    positive_zero_pcm = ulaw_to_pcm16(b"\xff")

    assert negative_zero_pcm == positive_zero_pcm
    assert pcm16_to_ulaw(negative_zero_pcm) == b"\xff"  # canonicalizes to positive zero

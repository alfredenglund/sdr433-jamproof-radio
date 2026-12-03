"""Test suite for the frame + modem layers.

Run with:  pytest -v
(To let pytest auto-discover this file, rename it to test_modem.py --
 pytest only picks up files matching test_*.py / *_test.py by default.
 Otherwise run it explicitly: `pytest test.py -v`.)
"""

import numpy as np
import pytest

from frame import Fragment, ToBytes, FromBytes, PREAMBLE, SYNC, MAX_PAYLOAD
from modem import (
    modulate,
    demodulate,
    findPreamble,
    frequencyOffset,
    findSync,
    samples_per_symbol,
)

# The preamble is the only region where +/-2400 are balanced, so it's the
# only region where the mean instantaneous frequency equals the offset.
PREAMBLE_SAMPLES = len(PREAMBLE) * 8 * samples_per_symbol

# A message long enough to span several fragments (exercises seq + more).
MESSAGE = (b"Lorem ipsum dolor sit amet, consectetur adipiscing elit. "
           b"Quisque faucibus ex sapien vitae pellentesque sem placerat. "
           b"In id cursus mi pretium tellus duis convallis.") * 2

# Bits of preamble + sync that sit in front of every frame body.
HEADER_BITS = len(PREAMBLE + SYNC) * 8      # 11 bytes -> 88 bits


def bits_of(data):
    """bytes -> MSB-first bit array (matches np.packbits/unpackbits)."""
    return np.unpackbits(np.frombuffer(data, np.uint8))


def add_noise(iq, snr_db):
    """Add complex AWGN at a given per-sample SNR (signal power = 1)."""
    snr   = 10 ** (snr_db / 10)
    sigma = np.sqrt(1 / (2 * snr))
    noise = sigma * (np.random.randn(len(iq)) + 1j * np.random.randn(len(iq)))
    return iq + noise


# --------------------------------------------------------------------------
# Frame layer
# --------------------------------------------------------------------------

def test_fragment_covers_whole_message():
    frames = Fragment(MESSAGE)
    rebuilt = b"".join(f.payload for f in frames)
    assert rebuilt == MESSAGE


def test_fragment_more_flag():
    frames = Fragment(MESSAGE)
    # every frame but the last says "more coming"; the last says done
    assert all(f.more for f in frames[:-1])
    assert not frames[-1].more


def test_frame_roundtrips_through_wire():
    for frame in Fragment(MESSAGE):
        wire = ToBytes(frame)
        body = wire[len(PREAMBLE + SYNC):]      # strip preamble + sync
        assert FromBytes(body) == frame


def test_corrupted_crc_is_rejected():
    wire = bytearray(ToBytes(Fragment(b"hello world")[0]))
    body = bytearray(wire[len(PREAMBLE + SYNC):])
    body[4] ^= 0x01                              # flip a bit in the payload
    assert FromBytes(bytes(body)) is None


def test_oversized_length_is_rejected():
    assert FromBytes(bytes([MAX_PAYLOAD + 1, 0, 0])) is None


# --------------------------------------------------------------------------
# Modem: modulate / demodulate
# --------------------------------------------------------------------------

def test_modem_bit_roundtrip_is_lossless():
    bits = np.random.randint(2, size=1000)
    out  = demodulate(modulate(bits))
    assert np.array_equal(bits, out)


@pytest.mark.parametrize("snr_db", [12, 6, 0, -3])
def test_ber_improves_with_snr(snr_db):
    """Higher SNR must not give more errors; high SNR is ~error-free."""
    bits = np.random.randint(2, size=20000)
    out  = demodulate(add_noise(modulate(bits), snr_db))
    ber  = np.mean(bits != out)
    if snr_db >= 12:
        assert ber < 1e-2            # energy detector + 10x gain -> near zero
    else:
        assert ber <= 0.5            # never worse than a coin flip


def test_ber_is_monotonic_in_snr():
    bits = np.random.randint(2, size=20000)
    tx   = modulate(bits)
    bers = [np.mean(bits != demodulate(add_noise(tx, s))) for s in (-3, 3, 9)]
    assert bers[0] >= bers[1] >= bers[2]


# --------------------------------------------------------------------------
# Modem: receive-side sync chain
# --------------------------------------------------------------------------

def frame_samples(data=b"hello world"):
    """One frame -> its on-air IQ samples."""
    frame   = Fragment(data)[0]
    samples = modulate(bits_of(ToBytes(frame)))
    return frame, samples


def test_findpreamble_detects_a_real_frame():
    _, samples = frame_samples()
    assert findPreamble(samples) is True or findPreamble(samples)  # truthy


def test_findpreamble_rejects_noise():
    noise = add_noise(np.zeros(4000, dtype=complex), snr_db=0)
    assert not findPreamble(noise)


def test_frequency_offset_is_near_zero_without_offset():
    _, samples = frame_samples()
    offset = frequencyOffset(samples[:PREAMBLE_SAMPLES])   # preamble only
    assert abs(offset) < 50                                # Hz, modulate adds none


def test_findsync_locates_frame_start():
    _, samples = frame_samples()
    offset = frequencyOffset(samples[:PREAMBLE_SAMPLES])
    start  = findSync(samples, offset)
    assert start == HEADER_BITS                   # payload begins at bit 88


def test_full_modem_roundtrip_recovers_frame():
    frame, samples = frame_samples()
    offset = frequencyOffset(samples[:PREAMBLE_SAMPLES])
    start  = findSync(samples, offset)
    body   = np.packbits(demodulate(samples)[start:]).tobytes()
    assert FromBytes(body) == frame

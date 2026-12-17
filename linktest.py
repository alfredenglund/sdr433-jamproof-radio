"""Link test: PER / BER / measured SNR without protection (no ARQ).

AI-written test code. Started from trx.py:

  python trx.py B --test                         receiver: measures, prints, saves CSV
  python trx.py A --test --jam -20 -10 -4 0      J/S sweep (jammer.py noise at each level)
  python trx.py A --test --snr 0 -12 -18 -22     SNR sweep (signal scaled down, no jammer)

For each level A first sends a clean control frame (type 2) saying
"level p, value X, N frames", then N identical test frames, one every
PERIOD_S. B knows every bit of the test frame, so it counts bit errors in
every frame it detects (CRC-failed ones too), and measures noise power in
the 50 ms before each frame against signal + noise power during it.
"""

import csv
import os
import struct
import time

import numpy as np

import jammer
import modem
from frame import Frame, ToBytes, FromBytes, PREAMBLE, SYNC

PERIOD_S = 0.5          # measured: transmit() pushes ~250 ms + 207 ms playout; less cuts frames off
CTRL_COPIES = 3         # control frames are sent clean, 3 times, in case one is lost
MAGIC = 0x4C            # first byte of a control payload
START, DONE = 1, 2      # control commands
MODES = ["jam", "snr"]
SILENT_PAD_DB = -200    # snr mode: jammer.py's 50 ms pads, but with no noise in them
MAX_BOOST_DB = 24       # never raise TX gain more than this above normal (safety)
RX_KERNEL_BUFFERS = 8   # chat uses 2 (low latency), but then B drops samples between captures
                        # when A's pushes stall the link, and frames across the seam break

TEST_FRAME = Frame(seq=0, type=0, more=0,
                   payload=np.random.default_rng(0).bytes(48))    # fixed, full-size payload
TEST_WIRE = ToBytes(TEST_FRAME)
HEADER = len(PREAMBLE) + len(SYNC)
EXPECTED_BITS = np.unpackbits(np.frombuffer(TEST_WIRE[HEADER:], np.uint8))
FRAME_SAMPLES = len(TEST_WIRE) * 8 * modem.samples_per_symbol    # preamble start -> frame end


def _ctrl(cmd, mode=0, p=0, value=0.0, n=0):
    return ToBytes(Frame(seq=0, type=2, more=0,
                         payload=struct.pack(">BBBBfH", MAGIC, cmd, mode, p, value, n)))


# ------------------------------------------------------------ transmitter --

_BASE_SCALE = None


def _set_level(trx, mode=None, value=None):
    """mode None: clean, normal power. jam: jammer at J/S value. snr: signal value dB lower.

    snr scales the samples digitally and keeps the TX gain fixed: at normal gain the
    noise B sees is mostly the transmitter's own analog noise, which would drop along
    with a lower TX gain and leave the SNR unchanged.
    """
    global _BASE_SCALE
    if _BASE_SCALE is None:
        _BASE_SCALE = trx.TX_SCALE
    trx.TX_SCALE = _BASE_SCALE
    if mode is None:
        jammer.JAM_DB, boost = None, 0
    elif mode == "jam":
        jammer.JAM_DB, boost = value, jammer.gain_boost_db(value)
    else:
        assert value <= 0, "snr steps only lower the signal"
        jammer.JAM_DB, boost = SILENT_PAD_DB, 0
        trx.TX_SCALE = _BASE_SCALE * 10 ** (value / 20)
    assert boost <= MAX_BOOST_DB
    with trx.radio_lock:
        for ch in (0, 1):
            setattr(trx.sdr, f"tx_hardwaregain_chan{ch}", trx.TX_GAIN_DB + boost)


def transmitter(trx, mode, levels, n):
    m = MODES.index(mode)
    for p, value in enumerate(levels):
        _set_level(trx)
        for _ in range(CTRL_COPIES):
            trx.transmit(_ctrl(START, m, p, value, n))
            time.sleep(0.3)
        _set_level(trx, mode, value)
        time.sleep(PERIOD_S)
        t0 = time.monotonic()
        for i in range(n):
            trx.transmit(TEST_WIRE)
            time.sleep(max(0, t0 + (i + 1) * PERIOD_S - time.monotonic()))
        print(f"  {mode} {value:>6} dB: sent {n}", flush=True)
    _set_level(trx)
    for _ in range(CTRL_COPIES):
        trx.transmit(_ctrl(DONE))
        time.sleep(0.3)


# --------------------------------------------------------------- receiver --

def _frame_in(iq):
    """Find and demodulate one frame -> (preamble position, body bits), or None."""
    pos = modem.findPreamble(iq)
    if pos is None:
        return None
    if pos + FRAME_SAMPLES + 200 > len(iq):  # cut off at the end: comes whole in the next capture
        return None
    sps = modem.samples_per_symbol
    frame = iq[pos:]
    offset = modem.frequencyOffset(frame[:32 * sps])
    start = modem.findSync(frame[:100 * sps], offset)
    return pos, modem.demodulate(frame)[start:]


def _snr_db(iq, pos):
    """Signal power during the frame vs noise (or jammer) power in the pad before it."""
    if pos < 2200:
        return None
    noise = np.mean(np.abs(iq[pos - 2200:pos - 200]) ** 2)
    total = np.mean(np.abs(iq[pos + 200:pos + FRAME_SAMPLES - 200]) ** 2)
    if total <= noise:
        return -99.0
    return 10 * np.log10((total - noise) / noise)


def _row(level):
    s = level
    per = 1 - s["crc_ok"] / s["sent"]
    ber = s["bit_errors"] / s["bits"] if s["bits"] else float("nan")
    snr = float(np.median(s["snr"])) if s["snr"] else float("nan")
    return dict(mode=s["mode"], set_db=s["value"], sent=s["sent"], detected=s["detected"],
                crc_ok=s["crc_ok"], per=round(per, 4), ber=f"{ber:.2e}", bits=s["bits"],
                measured_snr_db=round(snr, 1))


def receiver(trx):
    overlap = trx.RX_OVERLAP // trx.RESAMPLE          # 48 kHz samples repeated from the last capture
    stream_end = 0                                    # 48 kHz sample count of everything captured so far
    last_frame = -10 ** 9                             # stream position of the last frame counted
    levels, cur = [], None
    path = None
    trx.sdr._rxadc.set_kernel_buffers_count(RX_KERNEL_BUFFERS)   # before the first rx() creates the buffer
    for _ in range(3):
        trx.capture()                                 # flush stale kernel buffers
    print("READY", flush=True)
    print(f"{'mode':>4} {'set':>6} {'sent':>5} {'det':>5} {'ok':>5} {'PER':>6} {'BER':>9} {'SNR':>6}", flush=True)

    def finish(level):
        nonlocal path
        r = _row(level)
        print(f"{r['mode']:>4} {r['set_db']:>6} {r['sent']:>5} {r['detected']:>5} {r['crc_ok']:>5} "
              f"{r['per']:>6.3f} {r['ber']:>9} {r['measured_snr_db']:>6}", flush=True)
        if path is None:
            os.makedirs("results", exist_ok=True)
            path = time.strftime(f"results/linktest_{r['mode']}_%Y%m%d-%H%M%S.csv")
        with open(path, "w", newline="") as f:            # rewritten after every level: nothing is lost
            w = csv.DictWriter(f, fieldnames=list(r))
            w.writeheader()
            w.writerows(_row(lv) for lv in levels)

    while True:
        # DONE lost (all copies): stop once the last level has had time to finish
        if cur is not None and time.monotonic() > cur["started"] + cur["sent"] * PERIOD_S + 8:
            finish(cur)
            print(f"SAVED {path}", flush=True)
            return
        # Both RX channels (swap per open). The uncabled one can pick up the same frame
        # by crosstalk, and frames are > 1 capture apart, so keep only the best hit.
        hits = []
        blocks = trx.capture()
        array_start = stream_end - overlap                # stream position of sample 0 of this capture
        stream_end = array_start + len(blocks[0])
        for iq in blocks:
            hit = _frame_in(iq)
            # dedup by stream time: the capture overlap and the second RX channel can both
            # show a frame again, and findPreamble's position jitters by up to ~80 samples
            if hit is not None and array_start + hit[0] - last_frame > FRAME_SAMPLES:
                pos, bits = hit
                frame = FromBytes(np.packbits(bits).tobytes()) if len(bits) >= 40 else None
                got = bits[:len(EXPECTED_BITS)]
                errors = int(np.sum(got != EXPECTED_BITS[:len(got)]))
                hits.append((frame, errors, len(got), iq, pos))
        if not hits:
            continue
        last_frame = array_start + hits[0][4]

        ctrl = [h[0] for h in hits if h[0] is not None and h[0].type == 2
                and h[0].payload[:1] == bytes([MAGIC])]
        if ctrl:
            _, cmd, m, p, value, n = struct.unpack(">BBBBfH", ctrl[0].payload[:10])
            if cmd == DONE:
                if cur is not None:
                    finish(cur)
                print(f"SAVED {path}", flush=True)
                return
            if cur is None or p != cur["p"]:              # ignore the repeated copies
                if cur is not None:
                    finish(cur)
                cur = dict(mode=MODES[m], p=p, value=round(value, 2), sent=n, detected=0,
                           crc_ok=0, bit_errors=0, bits=0, snr=[], started=time.monotonic())
                levels.append(cur)
            continue

        if cur is None:
            continue
        frame, errors, nbits, iq, pos = min(hits, key=lambda h: (h[0] != TEST_FRAME, h[1]))
        cur["detected"] += 1
        if frame == TEST_FRAME:
            cur["crc_ok"] += 1
        cur["bit_errors"] += errors
        cur["bits"] += nbits
        snr = _snr_db(iq, pos)
        if snr is not None:
            cur["snr"].append(snr)

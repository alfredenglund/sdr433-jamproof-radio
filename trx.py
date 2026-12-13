import threading
import argparse
import numpy as np
from scipy.signal import resample_poly
import threading
import argparse
import queue
import time
import radio
import modem
import chat
import crypto
from frame import Frame, Fragment, ToBytes, FromBytes

LO_HZ        = radio.LO_HZ          # 433.92 MHz, centre of the 433 SRD band
SAMPLE_RATE  = radio.SAMPLE_RATE    # 2.4 MS/s, captures the whole band
RF_BANDWIDTH = radio.RF_BANDWIDTH   # 2 MHz analog filter around the band
TX_GAIN_DB   = radio.SAFE_TX_GAIN   # -47 dB, through 13-14 dB of attenuators per cable
RX_GAIN_DB   = 40                   # tone ~65-77 of 2048 full scale at TX -47 dB over cable

# --- sample-rate bridge between the 48 kHz modem and the 2.4 MS/s radio ---
RESAMPLE   = SAMPLE_RATE // modem.sample_rate   # 2_400_000 / 48_000 = 50
TX_SCALE   = 2 ** 14                            # unit-amplitude IQ -> AD9361 DAC range
RX_BUFSIZE = 1 << 19                            # samples per rx() capture (~0.22 s)
RX_KERNEL_BUFFERS = 2    # driver queue depth: latency ~ this x 0.22 s (default 4 made ACKs ~2 s late)
RX_TRIES   = 10    
TX_TRIES   = 10                                   
RX_ACK_TRIES   = 5                                 

RX_SEQUENCE = None
TX_SEQUENCE = 0

ACK_QUEUE = queue.Queue()

def _bits_of(wire):
    """bytes -> MSB-first bit array, the input modem.modulate expects."""
    return np.unpackbits(np.frombuffer(wire, np.uint8))


# This box's radio handle and channel map. Set once in main() from the
# command line (A or B); every function below uses them.
sdr  = None
node = None

# The chat runs send and receive on two threads; pyadi is not thread-safe,
# so every touch of the radio goes through this lock.
radio_lock = threading.Lock()


def transmit(wire):
    """Modulate a wire frame and push it out of the radio (one-shot).

    Sent on BOTH TX channels: like the RX side, the AD9361 comes up with its
    TX channel indices randomly swapped per open (measured: index 0 reached
    the cabled TX1 port in only half the runs), so only sending on both
    guarantees it leaves through TX1. Terminate the unused TX2 port.
    """
    iq   = modem.modulate(_bits_of(wire))        # 48 kHz complex baseband
    up   = resample_poly(iq, RESAMPLE, 1)        # -> 2.4 MS/s (anti-imaging filtered)
    samples = (up * TX_SCALE).astype(np.complex64)

    with radio_lock:
        sdr.tx_destroy_buffer()                  # must go first: settings below are locked while a buffer exists
        sdr.tx_enabled_channels = [0, 1]
        sdr.tx_cyclic_buffer    = False          # send once, not on a loop
        sdr.tx([samples, samples])


RX_OVERLAP = 300_000     # raw samples (125 ms) kept from the previous block: > longest frame (107 ms)
RX_CHANNELS = [0, 1]
_rx_tail   = [np.zeros(0, np.complex64) for _ in RX_CHANNELS]


def capture():
    """Grab one block from BOTH RX channels and bring each down to 48 kHz.

    Returns a list, one 48 kHz array per channel. Both are captured because
    the AD9361 comes up with its two RX channels randomly swapped on each
    open (measured: the data cable lands on rx0 or rx1, coin flip per run),
    so a fixed "data channel" index only works half the time.

    The end of the previous block is glued on the front, so a frame that
    straddles two rx() blocks still shows up whole in the second one.
    """
    with radio_lock:
        sdr.rx_enabled_channels = RX_CHANNELS
        sdr.rx_buffer_size      = RX_BUFSIZE
        blocks = sdr.rx()                        # list: one 2.4 MS/s block per channel
    out = []
    for k, hi in enumerate(blocks):
        hi = np.concatenate([_rx_tail[k], hi])
        _rx_tail[k] = hi[-RX_OVERLAP:]
        out.append(resample_poly(hi, 1, RESAMPLE))   # -> 48 kHz (anti-alias filtered)
    return out


def _decode(iq):
    """Preamble -> offset -> sync -> body bytes for one channel, or None."""
    pos = modem.findPreamble(iq)                 # sample where the preamble was seen
    if pos is None:
        return None
    sps    = modem.samples_per_symbol
    frame  = iq[pos:]                            # everything from the preamble on
    offset = modem.frequencyOffset(frame[:32 * sps])       # 4 preamble bytes
    start  = modem.findSync(frame[:100 * sps], offset)     # rest of preamble + sync
    body_bits = modem.demodulate(frame)[start:]
    return np.packbits(body_bits).tobytes()


def receive_bytes(tries=None):
    """Keep capturing until a preamble shows up, then decode that frame.

    Gives up and returns None after `tries` captures (default RX_TRIES).
    """
    if tries is None:
        tries = RX_TRIES

    for _ in range(tries):
        fallback = None
        for iq in capture():                     # try each RX channel
            body = _decode(iq)
            if body is None:
                continue                         # no preamble on this channel
            if len(body) >= 5 and FromBytes(body) is not None:
                return body                      # CRC-valid frame: done
            if len(body) >= 5:
                fallback = fallback or body          # CRC failed; let the caller decide
        if fallback is not None:
            return fallback                      # preamble seen but CRC failed
    return None                                  # retry limit hit, no packet

NODES = {
    "A": dict(serial=radio.BOX_A_SERIAL, tx_data=0, rx_data=1, tx_jam=1, rx_jam=0),
    "B": dict(serial=radio.BOX_B_SERIAL, tx_data=0, rx_data=0, tx_jam=1, rx_jam=1),
}


def setup(name):
    node = NODES[name]
    sdr = radio.open_box(node["serial"])

    sdr.sample_rate     = SAMPLE_RATE
    sdr.rx_rf_bandwidth = RF_BANDWIDTH
    sdr.tx_rf_bandwidth = RF_BANDWIDTH
    sdr.rx_lo           = LO_HZ
    sdr.tx_lo           = LO_HZ

    for ch in (0, 1):
        setattr(sdr, f"gain_control_mode_chan{ch}", "manual")
        setattr(sdr, f"rx_hardwaregain_chan{ch}", RX_GAIN_DB)
        setattr(sdr, f"tx_hardwaregain_chan{ch}", TX_GAIN_DB)

    sdr._rxadc.set_kernel_buffers_count(RX_KERNEL_BUFFERS)   # before the first rx() creates the buffer
    return sdr, node

def await_ack(seq):
    deadline = time.monotonic() + 3

    while True:
        remaining = deadline - time.monotonic()

        if remaining <= 0:
            return 0

        try:
            received_seq = ACK_QUEUE.get(timeout=remaining)
        except queue.Empty:
            return 0

        if received_seq == seq:
            return 1

def send_ack(seq):
    ack = Frame(seq, 1, 0, b"")
    transmit(ToBytes(ack))
    
def send(frames, tries=None):
    global TX_SEQUENCE

    if tries is None:
        tries = TX_TRIES

    for frame in frames:
        frame.seq = TX_SEQUENCE
        TX_SEQUENCE = (TX_SEQUENCE + 1) % 256
        wire = ToBytes(frame)

        for _ in range(tries):
            transmit(wire)

            if await_ack(frame.seq):
                break

            if _ == tries - 1:
                return 0

    return 1

def receive():
    global RX_SEQUENCE
    payloadSum = bytearray()

    while 1:
        data = receive_bytes()

        if data is None:
            continue

        frame = FromBytes(data)

        if frame is None:
            continue

        # Forward ACK frames to the queue
        if frame.type == 1:
            ACK_QUEUE.put(frame.seq)
            continue

        # Ignore frames that aren't data
        if frame.type != 0:
            continue

        if frame.seq == RX_SEQUENCE:
            send_ack(RX_SEQUENCE)
            continue

        payloadSum += frame.payload
        RX_SEQUENCE = frame.seq
        send_ack(frame.seq)

        if not frame.more:
            return payloadSum



def main():
    parser = argparse.ArgumentParser(description="433 MHz transceiver node")
    parser.add_argument("node", choices=NODES.keys(), help="which box this is: A or B")
    args = parser.parse_args()

    global sdr, node
    sdr, node = setup(args.node)

    def chat_send(data):
        if not send(Fragment(crypto.encrypt(data))):
            print("  [not delivered - no ACK]")

    def chat_receive():
        text = crypto.decrypt(bytes(receive()))
        return text if text is not None else b"[message failed authentication]"

    peer = "B" if args.node == "A" else "A"
    chat.run(send=chat_send, receive=chat_receive,
             name=args.node, peer=peer)

if __name__ == "__main__":
    main()


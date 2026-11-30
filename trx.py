import threading
import argparse
import radio

LO_HZ        = radio.LO_HZ          # 433.92 MHz, centre of the 433 SRD band
SAMPLE_RATE  = radio.SAMPLE_RATE    # 2.5 MS/s, captures the whole band
RF_BANDWIDTH = radio.RF_BANDWIDTH   # 2 MHz analog filter around the band
TX_GAIN_DB   = radio.SAFE_TX_GAIN   # -30 dB: no attenuators in the cables yet
RX_GAIN_DB   = 45                   # manual RX gain, well clear of clipping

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

    return sdr, node


def main():
    parser = argparse.ArgumentParser(description="433 MHz transceiver node")
    parser.add_argument("node", choices=NODES.keys(), help="which box this is: A or B")
    args = parser.parse_args()

    sdr, node = setup(args.node)

if __name__ == "__main__":
    main()

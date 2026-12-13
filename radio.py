import adi

BOX_A_SERIAL = "db622827d7181021"  # node A
BOX_B_SERIAL = "db6254401f105137"  # node B

DATA_CH   = 0                      # voltage0 = TX1 / RX1  (data)
JAMMER_CH = 1                      # voltage1 = TX2 / RX2  (jammer, over cable)

SAFE_TX_GAIN = -47                 # ~-40 dBm out, then 13-14 dB attenuators per cable; RX damage limit ~+2.5 dBm

BAND_LO_HZ   = 433_050_000
BAND_HI_HZ   = 434_790_000
BAND_CENTER  = (BAND_LO_HZ + BAND_HI_HZ) // 2     # 433.92 MHz
SAMPLE_RATE  = 2_400_000          # 2.4 MS/s -> integer /50 down to the 48 kHz modem
RF_BANDWIDTH = 2_000_000          # pass the 1.74 MHz band, reject the rest
LO_HZ        = BAND_CENTER


def _uri_for_serial(serial):
    """Find the libiio URI (prefers USB) for a given box serial."""
    import iio
    usb_uri = None
    for uri, desc in iio.scan_contexts().items():
        if serial in desc:
            if uri.startswith("usb:"):
                usb_uri = uri          # prefer USB: survives the IP collision
            elif usb_uri is None:
                usb_uri = uri          # fall back to ip:/local: if no USB
    if usb_uri is None:
        raise RuntimeError(f"no AntSDR with serial {serial} found")
    return usb_uri


def open_box(serial, uri=None):
    """Open one AntSDR by serial (or an explicit uri) and return the sdr handle."""
    if uri is None:
        uri = _uri_for_serial(serial)
    sdr = adi.ad9361(uri=uri)
    return sdr


def configure_433(sdr):
    """Apply the 433-band capture config to an open box. Does NOT transmit."""
    sdr.sample_rate      = SAMPLE_RATE
    sdr.rx_rf_bandwidth  = RF_BANDWIDTH
    sdr.tx_rf_bandwidth  = RF_BANDWIDTH
    sdr.rx_lo            = LO_HZ
    sdr.tx_lo            = LO_HZ
    return sdr


def summary(sdr):
    """Read back the live config as a dict, to confirm settings took."""
    return {
        "sample_rate":    sdr.sample_rate,
        "rx_lo":          sdr.rx_lo,
        "tx_lo":          sdr.tx_lo,
        "rx_rf_bandwidth": sdr.rx_rf_bandwidth,
        "tx_rf_bandwidth": sdr.tx_rf_bandwidth,
    }

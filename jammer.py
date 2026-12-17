import numpy as np

JAM_DB = None        # None disables simulated jamming, else J/S in dB (jammer power / signal power)
PAD = 2400           # 50 ms of jammer before and after the frame (48 kHz): already on when the preamble starts
MAX_JAM_DB = 20      # above this the receiver ADC starts to clip; the link is dead long before
rng = np.random.default_rng()


def headroom(jam_db):
    """How much data + jammer must shrink to fit the DAC (Gaussian peaks stay under 4.5x RMS)."""
    if jam_db is None:
        return 1.0
    return 1 + 4.5 * 10 ** (jam_db / 20)


def gain_boost_db(jam_db):
    """Extra TX gain that undoes the shrink, so the signal leaves the radio at its normal level."""
    return round(20 * np.log10(headroom(jam_db)) * 4) / 4      # AD9361 gain steps are 0.25 dB


def add_gwn(iq, jam_db):
    """Add white Gaussian noise to 48 kHz baseband, BEFORE resampling.

    The resampler then limits it to +-24 kHz around our channel, so it jams
    our channel only and leaves the rest of the band clean.
    """
    if jam_db is None:
        return iq
    assert jam_db <= MAX_JAM_DB

    signal_power = np.mean(np.abs(iq) ** 2)      # 1 for our CPFSK
    iq = np.pad(iq, PAD)

    noise_power = signal_power * 10 ** (jam_db / 10)

    sigma = np.sqrt(noise_power / 2)

    noise = sigma * (
        rng.standard_normal(iq.shape) +
        1j * rng.standard_normal(iq.shape)
    )

    return (iq + noise) / headroom(jam_db)

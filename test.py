from frame import Fragment, ToBytes, FromBytes
from link import send_ack, receive
from modem import modulate, demodulate
import numpy as np

message = b"""Lorem ipsum dolor sit amet consectetur adipiscing elit. Quisque faucibus ex sapien vitae pellentesque sem placerat. In id cursus mi pretium tellus duis convallis. Tempus leo eu aenean sed diam urna tempor. Pulvinar vivamus fringilla lacus nec metus bibendum egestas. Iaculis massa nisl malesuada lacinia integer nunc posuere. Ut hendrerit semper vel class aptent taciti sociosqu. Ad litora torquent per conubia nostra inceptos himenaeos.

Lorem ipsum dolor sit amet consectetur adipiscing elit. Quisque faucibus ex sapien vitae pellentesque sem placerat. In id cursus mi pretium tellus duis convallis. Tempus leo eu aenean sed diam urna tempor. Pulvinar vivamus fringilla lacus nec metus bibendum egestas. Iaculis massa nisl malesuada lacinia integer nunc posuere. Ut hendrerit semper vel class aptent taciti sociosqu. Ad litora torquent per conubia nostra inceptos himenaeos.

Lorem ipsum dolor sit amet consectetur adipiscing elit. Quisque faucibus ex sapien vitae pellentesque sem placerat. In id cursus mi pretium tellus duis convallis. Tempus leo eu aenean sed diam urna tempor. Pulvinar vivamus fringilla lacus nec metus bibendum egestas. Iaculis massa nisl malesuada lacinia integer nunc posuere. Ut hendrerit semper vel class aptent taciti sociosqu. Ad litora torquent per conubia nostra inceptos himenaeos."""
frames = Fragment(message)

bytes_sent = []
for f in frames:
    byte = ToBytes(f)
    bytes_sent.append(byte)


frames_recv = []
for byte in bytes_sent:
    frame = FromBytes(byte[11:]) # Strip premable, sync
    frames_recv.append(frame)


for frame_sent, frame_recv in zip(frames, frames_recv):
    assert  frame_sent == frame_recv

print(f"PASS: all {len(frames)} frames round-tripped correctly")

rand_bits = np.random.randint(2, size=1000)

mod = modulate(rand_bits)
demod = demodulate(mod)

for i in range(0, len(rand_bits)):
    assert rand_bits[i] == demod[i]

print(f"PASS: modulated, and demodulated 1000 bits successfuly")

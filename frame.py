from dataclasses import dataclass 

PREAMBLE = b'\xAA' * 8
SYNC     = b'\x2D\xD4\x1C'

MAX_PAYLOAD = 48

@dataclass 
class Frame:
    seq : int
    type: int # DATA = 0 / ACK = 1 / CTRL = 2
    more : bool # MORE IS COMING = 0 / DONE = 1
    payload : bytes

    
    def __post_init__(self):
        assert 0 <= self.seq <= 255
        assert 0 <= self.type <= 2
        assert 0 <= self.more <= 1



def Fragment(data):

    frames = []

    for i in range(0, len(data), MAX_PAYLOAD):
        chunk = data[i:i+MAX_PAYLOAD]

        frames.append(Frame(
            seq = i // MAX_PAYLOAD,
            type = 0,
            more = (i + MAX_PAYLOAD) < len(data),
            payload = chunk 
        ))

    return frames

def ToBytes(frame):
    body = bytearray()
    body.append(len(frame.payload))  
    body.append(frame.seq)      # Byte: 1
    flags = (frame.type << 6) | (frame.more << 5)
    body.append(flags)          # byte 2
    body += frame.payload       # Up to 48 bytes

    crc = crc16(body)
    return bytes(PREAMBLE + SYNC + body + crc.to_bytes(2, 'big'))

def FromBytes(bytes):
    length = bytes[0]
    if length > MAX_PAYLOAD:  # reject 
        return None
    seq    = bytes[1]
    kind   = (bytes[2] >> 6) & 0x03
    more   = bool((bytes[2] >> 5) & 0x01)
    payload = bytes[3:3+length]
    got_crc = int.from_bytes(bytes[3+length:5+length], 'big')
    if crc16(bytes[0:3+length]) != got_crc:  
        return None
    return Frame(seq, kind, more, payload)

def crc16(data):
    reg = 0xFFFF
    for byte in data:
        reg ^= byte << 8         
        for _ in range(8):
            if reg & 0x8000:     
                reg = ((reg << 1) ^ 0x1021) & 0xFFFF
            else:               
                reg = (reg << 1) & 0xFFFF
    return reg
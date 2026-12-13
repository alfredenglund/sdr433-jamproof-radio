from frame import FromBytes, Frame, ToBytes

def await_ack(seq):
    return 1

def send_ack(seq):
    ack = Frame(seq, 1, 0, b"")
    transmit(ToBytes(ack))
    
def transmit(bytes):
    return 1

def receive_bytes():
    return b""   

def send(frames):

    for frame in frames:
        bytes = ToBytes(frame)

        while True: # TODO: We need some sort of retry cap -> trigger channel switch
            transmit(bytes)
            if await_ack(frame.seq):
                break

def receive():
    payloadSum = bytearray()
    while 1:
        data = receive_bytes()
        frame = FromBytes(data)

        if frame == None:
            #Invalid/Corrupt frame, we need a retransmission, we simply wait and dont ack
            continue
        else:
            #Valid frame, we receive and ack
            payloadSum += frame.payload
            send_ack(frame.seq)
            if not frame.more:
                return payloadSum





           

        
             



        

"""Terminal chat window.

Deliberately knows nothing about the link, modem or radio. It is handed two
callables and only talks through them:

    send(data: bytes) -> None        # hand a message to the link to deliver
    receive() -> bytes | None        # block until a full message arrives

trx.py wires these to the real link; the __main__ block below wires them to a
local loopback so the UI can be exercised with no hardware.
"""

import sys
import threading


def run(send, receive, name="me", peer="peer"):
    """Run the chat loop until EOF (Ctrl-D/Ctrl-Z) or Ctrl-C."""
    stop = threading.Event()

    def rx_loop():
        # Prints incoming messages as they arrive, on their own line.
        while not stop.is_set():
            msg = receive()
            if not msg:
                continue
            sys.stdout.write(f"\r{peer}: {msg.decode(errors='replace')}\n")
            sys.stdout.flush()

    threading.Thread(target=rx_loop, daemon=True).start()

    print(f"[{name}] chat ready - type a message and press enter (Ctrl-D to quit)")
    try:
        while True:
            line = input()
            if line:
                send(line.encode())
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        stop.set()
        print(f"\n[{name}] chat closed")


if __name__ == "__main__":
    # Loopback smoke test: whatever you type is echoed straight back,
    # so you can confirm the send + receive + threading behave before
    # any radio exists.
    import queue

    loop = queue.Queue()
    run(
        send=lambda data: loop.put(data),
        receive=lambda: loop.get(),
        name="A",
        peer="loopback",
    )

import os 
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.exceptions import InvalidTag


KEY_FILE = "key.bin"


def load_key():
    if not os.path.exists(KEY_FILE):
        with open(KEY_FILE, "wb") as f:
            f.write(AESGCM.generate_key(bit_length=128))
    with open(KEY_FILE, "rb") as f:
        return f.read()

KEY = load_key()

def encrypt(text):
    nonce = os.urandom(12)  # 12 byte
    ct = AESGCM(KEY).encrypt(nonce, text, None) # len(text) + 16 byte
    return nonce + ct

def decrypt(ciphertext):
    if len(ciphertext) < 28: 
        return None
    nonce = ciphertext[:12]
    ct = ciphertext[12:]
    try:
        return AESGCM(KEY).decrypt(nonce, ct, None)
    except InvalidTag:
        return None
        


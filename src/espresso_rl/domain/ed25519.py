"""Pure-Python RFC 8032 Ed25519 signatures and Hashcash registration PoW.

Domain-layer cryptographic primitives using only the Python standard library
(`hashlib`, `hmac`, `secrets`) so core modules stay dependency-free and
deterministic across platforms.
"""

from __future__ import annotations

import hashlib
import secrets

# Ed25519 curve parameters (RFC 8032 Section 5.1)
_P = (1 << 255) - 19
_L = (1 << 252) + 27742317777372353535851937790883648493
_D = (-121665 * pow(121666, _P - 2, _P)) % _P
_I = pow(2, (_P - 1) // 4, _P)

_BY = (4 * pow(5, _P - 2, _P)) % _P
_BX = 15112221349535400772501151409588531511454012693041857206046113283949847762202
_B = (_BX, _BY, 1, (_BX * _BY) % _P)
_IDENTITY = (0, 1, 1, 0)

ED25519_SEED_BYTES = 32
ED25519_PUBLIC_KEY_BYTES = 32
ED25519_SIGNATURE_BYTES = 64

DEFAULT_REGISTRATION_POW_BITS = 16


def _sha512(data: bytes) -> bytes:
    return hashlib.sha512(data).digest()


def _point_add(
    p1: tuple[int, int, int, int],
    p2: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    x1, y1, z1, t1 = p1
    x2, y2, z2, t2 = p2
    a = ((y1 - x1) * (y2 - x2)) % _P
    b = ((y1 + x1) * (y2 + x2)) % _P
    c = (2 * _D * t1 * t2) % _P
    d = (2 * z1 * z2) % _P
    e = (b - a) % _P
    f = (d - c) % _P
    g = (d + c) % _P
    h = (b + a) % _P
    return (
        (e * f) % _P,
        (g * h) % _P,
        (f * g) % _P,
        (e * h) % _P,
    )


def _point_double(p: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    x1, y1, z1, _t1 = p
    a = (x1 * x1) % _P
    b = (y1 * y1) % _P
    c = (2 * z1 * z1) % _P
    h = (a + b) % _P
    e = (h - ((x1 + y1) * (x1 + y1)) % _P) % _P
    g = (a - b) % _P
    f = (c + g) % _P
    return (
        (e * f) % _P,
        (g * h) % _P,
        (f * g) % _P,
        (e * h) % _P,
    )


def _scalar_mult(s: int, p: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    res = _IDENTITY
    addend = p
    k = s
    while k > 0:
        if k & 1:
            res = _point_add(res, addend)
        addend = _point_double(addend)
        k >>= 1
    return res


def _encode_point(p: tuple[int, int, int, int]) -> bytes:
    x, y, z, _t = p
    zinv = pow(z, _P - 2, _P)
    ax = (x * zinv) % _P
    ay = (y * zinv) % _P
    encoded = ay | ((ax & 1) << 255)
    return encoded.to_bytes(32, "little")


def _decode_point(enc: bytes) -> tuple[int, int, int, int] | None:
    if len(enc) != 32:
        return None
    val = int.from_bytes(enc, "little")
    y = val & ((1 << 255) - 1)
    sign_bit = (val >> 255) & 1
    if y >= _P:
        return None
    y2 = (y * y) % _P
    u = (y2 - 1) % _P
    v = (_D * y2 + 1) % _P
    # x = u * v^3 * (u * v^7)^((p - 5) / 8) mod p
    v3 = (v * v * v) % _P
    v7 = (v3 * v3 * v) % _P
    x = (u * v3 * pow((u * v7) % _P, (_P - 5) // 8, _P)) % _P
    vx2 = (v * x * x) % _P
    if vx2 == u:
        pass
    elif vx2 == (-u) % _P:
        x = (x * _I) % _P
    else:
        return None
    if x == 0 and sign_bit == 1:
        return None
    if (x & 1) != sign_bit:
        x = (_P - x) % _P
    return (x, y, 1, (x * y) % _P)


def _point_equal(
    p1: tuple[int, int, int, int],
    p2: tuple[int, int, int, int],
) -> bool:
    x1, y1, z1, _ = p1
    x2, y2, z2, _ = p2
    return (x1 * z2 - x2 * z1) % _P == 0 and (y1 * z2 - y2 * z1) % _P == 0


def _clamp_scalar(digest_low_32: bytes) -> int:
    arr = bytearray(digest_low_32)
    arr[0] &= 248
    arr[31] &= 127
    arr[31] |= 64
    return int.from_bytes(arr, "little")


def generate_keypair() -> tuple[bytes, bytes]:
    """Generate a fresh 32-byte Ed25519 private seed and 32-byte public key."""
    seed = secrets.token_bytes(ED25519_SEED_BYTES)
    return seed, public_key_from_seed(seed)


def public_key_from_seed(seed: bytes) -> bytes:
    """Derive the 32-byte RFC 8032 Ed25519 public key from a 32-byte seed."""
    if not isinstance(seed, (bytes, bytearray)) or len(seed) != ED25519_SEED_BYTES:
        raise ValueError("Ed25519 seed must be exactly 32 bytes")
    h = _sha512(bytes(seed))
    a = _clamp_scalar(h[:32])
    return _encode_point(_scalar_mult(a, _B))


def sign(seed: bytes, message: bytes) -> bytes:
    """Compute a deterministic 64-byte RFC 8032 Ed25519 signature."""
    if not isinstance(seed, (bytes, bytearray)) or len(seed) != ED25519_SEED_BYTES:
        raise ValueError("Ed25519 seed must be exactly 32 bytes")
    if not isinstance(message, (bytes, bytearray)):
        raise TypeError("message must be bytes")
    msg = bytes(message)
    h = _sha512(bytes(seed))
    a = _clamp_scalar(h[:32])
    prefix = h[32:]
    pub = _encode_point(_scalar_mult(a, _B))

    r = int.from_bytes(_sha512(prefix + msg), "little") % _L
    r_point = _encode_point(_scalar_mult(r, _B))
    k = int.from_bytes(_sha512(r_point + pub + msg), "little") % _L
    s = (r + k * a) % _L
    return r_point + s.to_bytes(32, "little")


def verify(public_key: bytes, message: bytes, signature: bytes) -> bool:
    """Verify an RFC 8032 Ed25519 signature with strict canonical S < L check."""
    if (
        not isinstance(public_key, (bytes, bytearray))
        or not isinstance(message, (bytes, bytearray))
        or not isinstance(signature, (bytes, bytearray))
    ):
        return False
    if len(public_key) != ED25519_PUBLIC_KEY_BYTES or len(signature) != ED25519_SIGNATURE_BYTES:
        return False

    pub_bytes = bytes(public_key)
    sig_bytes = bytes(signature)
    msg_bytes = bytes(message)

    a_point = _decode_point(pub_bytes)
    if a_point is None:
        return False
    r_bytes = sig_bytes[:32]
    r_point = _decode_point(r_bytes)
    if r_point is None:
        return False
    s = int.from_bytes(sig_bytes[32:], "little")
    if s >= _L:
        return False

    k = int.from_bytes(_sha512(r_bytes + pub_bytes + msg_bytes), "little") % _L
    lhs = _scalar_mult(s, _B)
    rhs = _point_add(r_point, _scalar_mult(k, a_point))
    return _point_equal(lhs, rhs)


def _leading_zero_bits(digest: bytes) -> int:
    total = 0
    for byte in digest:
        if byte == 0:
            total += 8
        else:
            total += 8 - byte.bit_length()
            break
    return total


def verify_registration_pow(
    *,
    public_key_hex: str,
    timestamp: int,
    nonce: str,
    difficulty_bits: int = DEFAULT_REGISTRATION_POW_BITS,
) -> bool:
    """Verify a lightweight SHA-256 Hashcash registration proof-of-work."""
    if not isinstance(public_key_hex, str) or len(public_key_hex) != 64:
        return False
    if not isinstance(nonce, str) or not (1 <= len(nonce) <= 64):
        return False
    if isinstance(timestamp, bool) or not isinstance(timestamp, int) or timestamp <= 0:
        return False
    bits = max(0, min(32, int(difficulty_bits)))
    payload = f"espressorl-register-v1:{public_key_hex.lower()}:{timestamp}:{nonce}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return _leading_zero_bits(digest) >= bits


def solve_registration_pow(
    *,
    public_key_hex: str,
    timestamp: int,
    difficulty_bits: int = DEFAULT_REGISTRATION_POW_BITS,
    max_attempts: int = 2_000_000,
) -> str:
    """Solve SHA-256 Hashcash registration PoW for anti-Sybil registration throttling."""
    key_lower = public_key_hex.lower()
    if len(key_lower) != 64:
        raise ValueError("public_key_hex must be 64 hex chars")
    bits = max(0, min(28, int(difficulty_bits)))
    prefix = f"espressorl-register-v1:{key_lower}:{int(timestamp)}:".encode("utf-8")
    for counter in range(max_attempts):
        nonce = f"{counter:x}"
        if _leading_zero_bits(hashlib.sha256(prefix + nonce.encode("ascii")).digest()) >= bits:
            return nonce
    raise RuntimeError("failed to find registration proof-of-work within max_attempts")

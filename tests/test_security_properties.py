"""Hypothesis property-based security, Ed25519, and signed ESP32 binary tests."""

from __future__ import annotations

import unittest

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from espresso_rl.domain.ed25519 import (
    _L,
    public_key_from_seed,
    sign as ed25519_sign,
    solve_registration_pow,
    verify as ed25519_verify,
    verify_registration_pow,
)
from espresso_rl.domain.esp32_binary_codec import (
    decode_actor_bin,
    decode_h3_bin,
    encode_actor_bin,
    encode_h3_bin,
)
from espresso_rl.domain.neubay_policy import NeubayActorArtifact, PolicySafetyConfig, policy_obs_dim
from espresso_rl.domain.preference_reward import (
    REWARD_FEATURE_DIM,
    PreferenceRewardArtifact,
)


class Ed25519AndPowSecurityTests(unittest.TestCase):
    def test_rfc8032_section_7_1_official_test_vectors(self) -> None:
        # RFC 8032 Section 7.1 TEST 1 (empty message)
        seed1 = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
        pub1 = bytes.fromhex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
        sig1 = bytes.fromhex(
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
            "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
        )
        self.assertEqual(public_key_from_seed(seed1), pub1)
        self.assertEqual(ed25519_sign(seed1, b""), sig1)
        self.assertTrue(ed25519_verify(pub1, b"", sig1))

        # RFC 8032 Section 7.1 TEST 2 (1-byte message 0x72)
        seed2 = bytes.fromhex("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb")
        pub2 = bytes.fromhex("3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c")
        sig2 = bytes.fromhex(
            "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da"
            "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"
        )
        self.assertEqual(public_key_from_seed(seed2), pub2)
        self.assertEqual(ed25519_sign(seed2, b"\x72"), sig2)
        self.assertTrue(ed25519_verify(pub2, b"\x72", sig2))

        # RFC 8032 Section 7.1 TEST 3 (2-byte message 0xaf82)
        seed3 = bytes.fromhex("c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7")
        pub3 = bytes.fromhex("fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025")
        sig3 = bytes.fromhex(
            "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac"
            "18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a"
        )
        self.assertEqual(public_key_from_seed(seed3), pub3)
        self.assertEqual(ed25519_sign(seed3, b"\xaf\x82"), sig3)
        self.assertTrue(ed25519_verify(pub3, b"\xaf\x82", sig3))

        # Malleability rejection: adding L to S makes S >= L and MUST be rejected.
        s_int = int.from_bytes(sig1[32:], "little")
        malleated = sig1[:32] + (s_int + _L).to_bytes(32, "little")
        self.assertFalse(ed25519_verify(pub1, b"", malleated))

    @settings(max_examples=25, deadline=None)
    @given(
        seed=st.binary(min_size=32, max_size=32),
        message=st.binary(min_size=1, max_size=256),
        flip_pos=st.integers(min_value=0, max_value=63),
    )
    def test_ed25519_property_roundtrip_and_tamper_rejection(
        self,
        seed: bytes,
        message: bytes,
        flip_pos: int,
    ) -> None:
        pub = public_key_from_seed(seed)
        sig = ed25519_sign(seed, message)
        self.assertTrue(ed25519_verify(pub, message, sig))

        # Flipping any bit in signature MUST fail verification.
        tampered_sig = bytearray(sig)
        tampered_sig[flip_pos] ^= 0x01
        self.assertFalse(ed25519_verify(pub, message, bytes(tampered_sig)))

        # Flipping a byte in message MUST fail verification.
        tampered_msg = bytearray(message)
        tampered_msg[0] ^= 0x80
        self.assertFalse(ed25519_verify(pub, bytes(tampered_msg), sig))

    @settings(max_examples=20, deadline=None)
    @given(
        pub=st.binary(min_size=32, max_size=32),
        ts=st.integers(min_value=1_700_000_000, max_value=1_900_000_000),
    )
    def test_registration_pow_property(self, pub: bytes, ts: int) -> None:
        pub_hex = pub.hex()
        nonce = solve_registration_pow(public_key_hex=pub_hex, timestamp=ts, difficulty_bits=8)
        self.assertTrue(verify_registration_pow(public_key_hex=pub_hex, timestamp=ts, nonce=nonce, difficulty_bits=8))
        self.assertFalse(
            verify_registration_pow(public_key_hex=pub_hex, timestamp=ts + 1, nonce=nonce, difficulty_bits=16)
            and verify_registration_pow(public_key_hex=pub_hex, timestamp=ts + 2, nonce=nonce, difficulty_bits=16)
        )


class SignedEsp32BinaryPropertyTests(unittest.TestCase):
    @settings(max_examples=20, deadline=None)
    @given(
        seed=st.binary(min_size=32, max_size=32),
        prior_strength=st.floats(min_value=0.1, max_value=5.0, allow_nan=False, allow_infinity=False),
        local_prior_decay=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
        corrupt_offset=st.integers(min_value=0, max_value=100_000),
    )
    def test_signed_esp32_h3_and_actor_binaries_reject_wrong_keys_unsigned_and_single_bit_flips(
        self,
        seed: bytes,
        prior_strength: float,
        local_prior_decay: float,
        corrupt_offset: int,
    ) -> None:
        pub = public_key_from_seed(seed)
        wrong_pub = public_key_from_seed(bytes([(seed[0] ^ 0xFF)]) + seed[1:])

        h, e = 8, 4
        h3 = PreferenceRewardArtifact(
            feature_median=tuple(0.0 for _ in range(REWARD_FEATURE_DIM)),
            feature_scale=tuple(1.0 for _ in range(REWARD_FEATURE_DIM)),
            g_lin=tuple(0.1 for _ in range(REWARD_FEATURE_DIM)),
            g_quad=tuple(-0.05 for _ in range(REWARD_FEATURE_DIM)),
            g_rel_quad=tuple(-0.02 for _ in range(REWARD_FEATURE_DIM)),
            phi_fc1_weight=tuple(tuple(0.01 for _ in range(2 * REWARD_FEATURE_DIM)) for _ in range(h)),
            phi_fc1_bias=tuple(0.0 for _ in range(h)),
            phi_ln_weight=tuple(1.0 for _ in range(h)),
            phi_ln_bias=tuple(0.0 for _ in range(h)),
            phi_fc2_weight=tuple(tuple(0.02 for _ in range(h)) for _ in range(e)),
            phi_fc2_bias=tuple(0.0 for _ in range(e)),
            log_lengthscale=0.0,
            kernel_weight=2.0,
            temperature=1.0,
            max_history_pairs=10,
            use_local_override=True,
            prior_strength=prior_strength,
            local_prior_decay=local_prior_decay,
        )
        signed_h3 = encode_h3_bin(h3, signing_seed=seed)
        unsigned_h3 = encode_h3_bin(h3)

        decoded_h3 = decode_h3_bin(signed_h3, public_key=pub, require_signature=True)
        self.assertTrue(decoded_h3.use_local_override)
        self.assertAlmostEqual(decoded_h3.prior_strength, prior_strength, places=5)
        self.assertAlmostEqual(decoded_h3.local_prior_decay, local_prior_decay, places=5)

        with self.assertRaises(ValueError):
            decode_h3_bin(unsigned_h3, public_key=pub, require_signature=True)
        with self.assertRaises(ValueError):
            decode_h3_bin(signed_h3, public_key=wrong_pub, require_signature=True)
        bad_h3 = bytearray(signed_h3)
        bad_h3[corrupt_offset % len(signed_h3)] ^= 0x01
        with self.assertRaises(ValueError):
            decode_h3_bin(bytes(bad_h3), public_key=pub, require_signature=True)

        obs_d = policy_obs_dim(e, dual_limit=True)
        shapes = NeubayActorArtifact.expected_weight_shapes(obs_d, 8, 8, skip_bean_context=True, dual_limit=True)
        weights = {k: np.zeros(sh, dtype=np.float32) for k, sh in shapes.items()}
        actor = NeubayActorArtifact(
            obs_dim=obs_d,
            h3_emb_dim=e,
            rnn_hidden_dim=8,
            mlp_hidden_dim=8,
            safety_config=PolicySafetyConfig(min_pressure_bar=0.5, max_flow_ml_s=8.0, max_yield_stop_g=85.0),
            weights=weights,
            skip_bean_context=True,
            dual_limit=True,
        )
        signed_act = encode_actor_bin(actor, signing_seed=seed)
        unsigned_act = encode_actor_bin(actor)
        decoded_act = decode_actor_bin(signed_act, public_key=pub, require_signature=True)
        self.assertTrue(decoded_act.dual_limit)
        self.assertEqual(decoded_act.action_dim, 4)

        with self.assertRaises(ValueError):
            decode_actor_bin(unsigned_act, public_key=pub, require_signature=True)
        with self.assertRaises(ValueError):
            decode_actor_bin(signed_act, public_key=wrong_pub, require_signature=True)
        bad_act = bytearray(signed_act)
        bad_act[corrupt_offset % len(signed_act)] ^= 0x01
        with self.assertRaises(ValueError):
            decode_actor_bin(bytes(bad_act), public_key=pub, require_signature=True)


if __name__ == "__main__":
    unittest.main()

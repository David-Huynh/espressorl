"""CLI to export trained NEUBAY Actor + H3 Preference Reward JSON artifacts to ESP32-S3 binaries.

Produces:
  - `actor.bin` (`ACT1` little-endian float32 + CRC32 + optional Ed25519 signature)
  - `h3.bin` (`H3R1` little-endian float32 + CRC32 + optional Ed25519 signature)
  - `esp32_neubay_golden_v1.json` (bit-for-bit Python-vs-C++ parity vectors for `pio test -e native`)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from espresso_rl.adapters.file_neubay_policy_store import FileNeubayPolicyStore
from espresso_rl.adapters.visualizer_preference_reward_source import FilePreferenceRewardStore
from espresso_rl.domain.ed25519 import ED25519_SEED_BYTES, public_key_from_seed
from espresso_rl.domain.esp32_binary_codec import (
    ACTOR_QUANT_INT8_PER_CHANNEL,
    ACTOR_QUANT_MODES,
    build_esp32_golden_parity_fixture,
    decode_actor_bin,
    decode_h3_bin,
    encode_actor_bin,
    encode_h3_bin,
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export NEUBAY Actor and H3 Reward models to ESP32-S3 binaries.")
    parser.add_argument(
        "--actor-json",
        type=Path,
        default=Path("data/models/neubay_actor_v6_deepsets.json"),
        help="Input NEUBAY actor JSON artifact.",
    )
    parser.add_argument(
        "--h3-json",
        type=Path,
        default=Path("data/models/preference_reward_h3.json"),
        help="Input H3 preference reward JSON artifact.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/export"),
        help="Output directory for actor.bin and h3.bin.",
    )
    parser.add_argument(
        "--golden-out",
        type=Path,
        default=Path("tests/fixtures/esp32_neubay_golden_v1.json"),
        help="Output path for deterministic C++ parity fixture JSON.",
    )
    parser.add_argument(
        "--signing-seed-hex",
        type=str,
        default=None,
        help="Optional 64-hex-char (32-byte) Ed25519 private signing seed.",
    )
    parser.add_argument(
        "--quantize",
        type=str,
        default=ACTOR_QUANT_INT8_PER_CHANNEL,
        choices=ACTOR_QUANT_MODES,
        help="Actor 2D weight storage format (default: int8_per_channel, ~191 KiB; or fp32, ~717 KiB).",
    )
    args = parser.parse_args(argv)

    actor = FileNeubayPolicyStore(args.actor_json).load_artifact()
    if actor is None:
        raise FileNotFoundError(f"Actor artifact not found: {args.actor_json}")
    reward = FilePreferenceRewardStore(args.h3_json).load_artifact()
    if reward is None:
        raise FileNotFoundError(f"H3 reward artifact not found: {args.h3_json}")

    signing_seed: bytes | None = None
    pub_key: bytes | None = None
    if args.signing_seed_hex:
        signing_seed = bytes.fromhex(args.signing_seed_hex.strip())
        if len(signing_seed) != ED25519_SEED_BYTES:
            raise ValueError("--signing-seed-hex must decode to exactly 32 bytes")
        pub_key = public_key_from_seed(signing_seed)

    actor_bin = encode_actor_bin(actor, signing_seed=signing_seed, quantize=args.quantize)
    h3_bin = encode_h3_bin(reward, signing_seed=signing_seed)

    # Zero-trust round-trip verification immediately before writing to disk.
    decode_actor_bin(actor_bin, public_key=pub_key, require_signature=(signing_seed is not None))
    decode_h3_bin(h3_bin, public_key=pub_key, require_signature=(signing_seed is not None))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    actor_out = args.out_dir / "actor.bin"
    h3_out = args.out_dir / "h3.bin"
    actor_out.write_bytes(actor_bin)
    h3_out.write_bytes(h3_bin)

    fixture = build_esp32_golden_parity_fixture(
        actor,
        reward,
        signing_seed=signing_seed,
        include_binary_b64=False,
        quantize=args.quantize,
    )
    args.golden_out.parent.mkdir(parents=True, exist_ok=True)
    args.golden_out.write_text(json.dumps(fixture, indent=2) + "\n", encoding="utf-8")

    print(
        f"Exported ESP32-S3 binaries ({args.quantize}):\n"
        f"  actor.bin: {len(actor_bin):,} bytes ({len(actor_bin) / 1024.0:.1f} KB) -> {actor_out}\n"
        f"  h3.bin:    {len(h3_bin):,} bytes ({len(h3_bin) / 1024.0:.1f} KB) -> {h3_out}\n"
        f"  total:     {(len(actor_bin) + len(h3_bin)) / 1024.0:.1f} KB\n"
        f"  golden:    {args.golden_out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

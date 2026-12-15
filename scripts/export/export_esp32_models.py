"""CLI to export trained NEUBAY Actor + H3 or A3 Sequence Reward JSON artifacts to ESP32-S3 binaries.

Produces:
  - `actor.bin` (`ACT1` little-endian per-channel INT8 or FP32 + CRC32 + optional Ed25519 signature)
  - `h3.bin` (`A3E1` Sequence RbRL trajectory encoder OR legacy `H3R1` preference encoder + CRC32 + optional Ed25519 signature)
  - golden parity fixture JSON (bit-for-bit Python-vs-C++ parity vectors for `pio test -e native`)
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
    build_esp32_sequence_golden_parity_fixture,
    build_esp32_stackelberg_outer_golden_fixture,
    decode_actor_bin,
    decode_follower_value_bin,
    decode_h3_bin,
    decode_sequence_reward_bin,
    encode_actor_bin,
    encode_follower_value_bin,
    encode_h3_bin,
    encode_sequence_reward_bin,
)
from espresso_rl.domain.stackelberg_follower_value import FollowerValueSurfaceArtifact
from espresso_rl.domain.neubay_policy import HISTORY_ENCODER_H3_V2, HISTORY_ENCODER_SEQUENCE_A3
from espresso_rl.domain.sequence_preference_reward import (
    SEQ_REWARD_ENSEMBLE_FORMAT,
    SEQ_REWARD_SUPPORTED_FORMATS,
    SequencePreferenceRewardArtifact,
    SequencePreferenceRewardEnsembleArtifact,
)


def _load_sequence_reward_member(path: Path) -> SequencePreferenceRewardArtifact:
    if not path.is_file():
        raise FileNotFoundError(f"Sequence A3 reward artifact not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    fmt = payload.get("format")
    if fmt == SEQ_REWARD_ENSEMBLE_FORMAT:
        return SequencePreferenceRewardEnsembleArtifact.from_dict(payload).representative_member
    if fmt in SEQ_REWARD_SUPPORTED_FORMATS:
        return SequencePreferenceRewardArtifact.from_dict(payload)
    raise ValueError(f"unsupported sequence reward artifact format: {fmt!r}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export NEUBAY Actor and H3/A3 Reward models to ESP32-S3 binaries.")
    parser.add_argument(
        "--actor-json",
        type=Path,
        default=Path("data/models/neubay_actor_v9_single.json"),
        help="Input NEUBAY actor JSON artifact.",
    )
    parser.add_argument(
        "--h3-json",
        type=Path,
        default=Path("data/models/preference_reward_h3.json"),
        help="Input H3 preference reward JSON artifact (used when actor uses h3_v2).",
    )
    parser.add_argument(
        "--seq-reward-json",
        type=Path,
        default=None,
        help="Input Sequence RbRL A3 reward/ensemble JSON artifact (required when actor uses sequence_rbrl_a3).",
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
        default=Path("tests/fixtures/esp32_neubay_a3_golden_v1.json"),
        help="Output path for deterministic C++ parity fixture JSON.",
    )
    parser.add_argument(
        "--follower-value-json",
        type=Path,
        default=None,
        help="Optional distilled Stackelberg Follower Value Surface JSON (exports fv.bin FVS1 + outer golden fixture).",
    )
    parser.add_argument(
        "--stackelberg-golden-out",
        type=Path,
        default=Path("tests/fixtures/esp32_stackelberg_outer_golden_v1.json"),
        help="Output path for deterministic C++ Stackelberg outer-loop parity fixture JSON.",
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

    signing_seed: bytes | None = None
    pub_key: bytes | None = None
    if args.signing_seed_hex:
        signing_seed = bytes.fromhex(args.signing_seed_hex.strip())
        if len(signing_seed) != ED25519_SEED_BYTES:
            raise ValueError("--signing-seed-hex must decode to exactly 32 bytes")
        pub_key = public_key_from_seed(signing_seed)

    actor_bin = encode_actor_bin(actor, signing_seed=signing_seed, quantize=args.quantize)
    decoded_actor = decode_actor_bin(actor_bin, public_key=pub_key, require_signature=(signing_seed is not None))
    if decoded_actor.history_encoder_type != actor.history_encoder_type:
        raise RuntimeError("ACT1 round-trip history_encoder_type mismatch")

    use_a3 = args.seq_reward_json is not None or actor.history_encoder_type == HISTORY_ENCODER_SEQUENCE_A3
    if use_a3:
        if actor.history_encoder_type != HISTORY_ENCODER_SEQUENCE_A3:
            raise ValueError(
                f"--seq-reward-json provided, but actor uses history_encoder_type={actor.history_encoder_type!r}"
            )
        seq_path = args.seq_reward_json or Path("data/models/sequence_reward_rbrl_k5.json")
        seq_reward = _load_sequence_reward_member(seq_path)
        if actor.h3_emb_dim != seq_reward.emb_dim:
            raise ValueError(f"actor h3_emb_dim ({actor.h3_emb_dim}) != A3 emb_dim ({seq_reward.emb_dim})")
        encoder_bin = encode_sequence_reward_bin(seq_reward, signing_seed=signing_seed)
        decode_sequence_reward_bin(encoder_bin, public_key=pub_key, require_signature=(signing_seed is not None))
        fixture = build_esp32_sequence_golden_parity_fixture(
            actor,
            seq_reward,
            signing_seed=signing_seed,
            include_binary_b64=False,
            quantize=args.quantize,
        )
        encoder_label = "h3.bin (A3E1)"
    else:
        if actor.history_encoder_type != HISTORY_ENCODER_H3_V2:
            raise ValueError(f"unsupported actor history_encoder_type: {actor.history_encoder_type!r}")
        reward = FilePreferenceRewardStore(args.h3_json).load_artifact()
        if reward is None:
            raise FileNotFoundError(f"H3 reward artifact not found: {args.h3_json}")
        if actor.h3_emb_dim != reward.emb_dim:
            raise ValueError(f"actor h3_emb_dim ({actor.h3_emb_dim}) != H3 emb_dim ({reward.emb_dim})")
        encoder_bin = encode_h3_bin(reward, signing_seed=signing_seed)
        decode_h3_bin(encoder_bin, public_key=pub_key, require_signature=(signing_seed is not None))
        fixture = build_esp32_golden_parity_fixture(
            actor,
            reward,
            signing_seed=signing_seed,
            include_binary_b64=False,
            quantize=args.quantize,
        )
        encoder_label = "h3.bin (H3R1)"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    actor_out = args.out_dir / "actor.bin"
    h3_out = args.out_dir / "h3.bin"
    actor_out.write_bytes(actor_bin)
    h3_out.write_bytes(encoder_bin)

    fv_bytes_len = 0
    if args.follower_value_json is not None:
        if not args.follower_value_json.is_file():
            raise FileNotFoundError(f"Follower value artifact not found: {args.follower_value_json}")
        fv_art = FollowerValueSurfaceArtifact.from_dict(
            json.loads(args.follower_value_json.read_text(encoding="utf-8"))
        )
        fv_bin = encode_follower_value_bin(fv_art, signing_seed=signing_seed)
        decode_follower_value_bin(fv_bin, public_key=pub_key, require_signature=(signing_seed is not None))
        fv_out = args.out_dir / "fv.bin"
        fv_out.write_bytes(fv_bin)
        fv_bytes_len = len(fv_bin)
        stack_fixture = build_esp32_stackelberg_outer_golden_fixture(fv_art, signing_seed=signing_seed)
        args.stackelberg_golden_out.parent.mkdir(parents=True, exist_ok=True)
        args.stackelberg_golden_out.write_text(json.dumps(stack_fixture, indent=2), encoding="utf-8")
        print(f"  fv.bin (FVS1): {fv_bytes_len:,} bytes ({fv_bytes_len / 1024.0:.1f} KB) -> {fv_out}")
        print(f"  outer golden:  {args.stackelberg_golden_out}")

    args.golden_out.parent.mkdir(parents=True, exist_ok=True)
    args.golden_out.write_text(json.dumps(fixture, indent=2) + "\n", encoding="utf-8")

    print(
        f"Exported ESP32-S3 binaries ({args.quantize}):\n"
        f"  actor.bin:     {len(actor_bin):,} bytes ({len(actor_bin) / 1024.0:.1f} KB) -> {actor_out}\n"
        f"  {encoder_label}: {len(encoder_bin):,} bytes ({len(encoder_bin) / 1024.0:.1f} KB) -> {h3_out}\n"
        f"  total:         {(len(actor_bin) + len(encoder_bin)) / 1024.0:.1f} KB\n"
        f"  golden:        {args.golden_out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

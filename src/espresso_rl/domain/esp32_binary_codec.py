"""Zero-trust little-endian binary codecs for ESP32-S3 on-board RL deployment.

Produces and verifies compact, pickle-free, CRC32 + optional RFC 8032 Ed25519-signed binary
artifacts for native C++17 execution inside `gaggiuino-gaggimate/lib/EspressoRLCore`:
  - `ACT1` (`actor.bin`): Closed-loop Recurrent NEUBAY Actor (`~191 KiB` per-channel INT8 or `~717 KiB` FP32)
  - `H3R1` (`h3.bin`): History-Conditioned Distance-Gated H3 Preference Encoder (`~20.4 KiB` FP32)
  - `A3E1` (`h3.bin`): Extraction-Physics Per-Step Sequence RbRL Trajectory Encoder (`~50.0 KiB` FP32)

All numeric headers, 1D biases, LayerNorm parameters, and row scales are stored little-endian
IEEE-754 `float32` (`<f4`); 2D Actor weight matrices support both FP32 and per-channel symmetric
`int8` (`[-127, +127]`, `ACTOR_FLAG_INT8_PER_CHANNEL`) with strict bounds, size, finiteness,
CRC32, and Ed25519 signature validation on decode.
"""
from __future__ import annotations

import base64
import math
import struct
import zlib
from typing import Any, Mapping, Sequence

import numpy as np

from espresso_rl.domain.ed25519 import (
    ED25519_PUBLIC_KEY_BYTES,
    ED25519_SEED_BYTES,
    ED25519_SIGNATURE_BYTES,
    public_key_from_seed,
    sign as ed25519_sign,
    verify as ed25519_verify,
)
from espresso_rl.domain.neubay_policy import (
    HISTORY_ENCODER_H3_V2,
    HISTORY_ENCODER_SEQUENCE_A3,
    HISTORY_ENCODING_DEEPSETS,
    HISTORY_ENCODING_DEEPSETS_H3_ONLY,
    HISTORY_ENCODING_LEGACY,
    HISTORY_ENCODING_WINNER_SUMMARY,
    STYLE_MODE_FLOW,
    STYLE_MODE_PRESSURE,
    BrewStylePrior,
    NeubayActorArtifact,
    PolicySafetyConfig,
    apply_control_mode_override,
    build_live_policy_obs,
    resolve_initial_live_targets,
    uses_history_set_encoder,
)
from espresso_rl.domain.preference_reward import (
    REWARD_FEATURE_DIM,
    BeanPreferenceHistory,
    HistoricalPreferenceObservation,
    PreferenceRewardArtifact,
    RewardShotFeatures,
    extract_reward_features_22d,
)
from espresso_rl.domain.profile import PUMP_TARGET_MODE_FLOW, PUMP_TARGET_MODE_PRESSURE
from espresso_rl.domain.sequence_preference_reward import (
    SEQ_REWARD_ENCODER_MLP,
    SEQ_REWARD_ENCODER_TCN,
    SEQ_REWARD_FORMAT,
    SEQ_REWARD_IN_DIM,
    SEQ_REWARD_TCN_DILATION2,
    SEQ_REWARD_TCN_KERNEL_SIZE,
    SEQ_REWARD_TERM_DIM,
    SEQ_REWARD_V2_FORMAT,
    SEQ_REWARD_V2_IN_DIM,
    SEQ_REWARD_V2_TERM_DIM,
    SequenceHistoricalPreferenceObservation,
    SequencePreferenceHistory,
    SequencePreferenceRewardArtifact,
    SequenceShotObservation,
    extract_sequence_reward_observation,
    extract_shot_physical_summary_8d_from_sequence,
)
from espresso_rl.domain.cpbo import PreferenceLabel
from espresso_rl.domain.models import GrinderStepDirection
from espresso_rl.domain.puck_hydraulics_kalman import (
    GrinderHydraulicsPrior,
    HydraulicsObservation,
    KalmanHydraulicsConfig,
    PuckHydraulicsKalmanFilter,
)
from espresso_rl.domain.stackelberg_follower_value import (
    FOLLOWER_VALUE_BASE_FEAT_DIM,
    FollowerValueSurfaceArtifact,
)
from espresso_rl.domain.stackelberg_outer_core import (
    StackelbergComparison,
    StackelbergShotPoint,
    StackelbergStepConfig,
    run_stackelberg_2d_bo_step,
)

ACTOR_BIN_MAGIC = 0x31544341  # "ACT1" little-endian
H3_BIN_MAGIC = 0x31523348     # "H3R1" little-endian
A3_BIN_MAGIC = 0x31453341     # "A3E1" little-endian
FV_BIN_MAGIC = 0x31535646     # "FVS1" little-endian (Stackelberg Follower Value Surface V^{pi*})
BIN_FORMAT_VERSION = 1

HEADER_STRUCT = struct.Struct("<5I")  # magic, version, flags, payload_bytes, payload_crc32
HEADER_SIZE = HEADER_STRUCT.size      # 20 bytes

FLAG_SIGNED = 0x0001
ACTOR_FLAG_SKIP_BEAN_CONTEXT = 0x0002
ACTOR_FLAG_DUAL_LIMIT = 0x0004
ACTOR_FLAG_WINNER_SUMMARY = 0x0008
ACTOR_FLAG_DEEPSETS = 0x0010
ACTOR_FLAG_DEEPSETS_H3_ONLY = 0x0020
ACTOR_FLAG_INT8_PER_CHANNEL = 0x0040
ACTOR_FLAG_ENCODER_SEQUENCE_A3 = 0x0080
H3_FLAG_USE_LOCAL_OVERRIDE = 0x0002
H3_FLAG_HAS_INTERACTION_PRIOR = 0x0004
A3_FLAG_TCN_V2 = 0x0002

ACTOR_QUANT_FP32 = "fp32"
ACTOR_QUANT_INT8_PER_CHANNEL = "int8_per_channel"
ACTOR_QUANT_MODES = (ACTOR_QUANT_FP32, ACTOR_QUANT_INT8_PER_CHANNEL)
MAX_INT8_ROW_SCALE = 1.0e6

ACTOR_META_STRUCT = struct.Struct("<6I10f4I")  # 80 bytes
ACTOR_DEEPSETS_META_STRUCT = struct.Struct("<2I")  # 8 bytes: history_set_hidden_dim, history_set_out_dim
H3_META_STRUCT = struct.Struct("<4I5f")        # 36 bytes
H3_INT_META_STRUCT = struct.Struct("<I")       # 4 bytes: interaction_hidden_dim
A3_META_STRUCT = struct.Struct("<6I5f")        # 44 bytes: in_dim, term_dim, step_h, emb_d, phi_h, max_hist + 5 floats
A3_TCN_META_STRUCT = struct.Struct("<2I")      # 8 bytes: tcn_kernel_size, tcn_dilation2 (when A3_FLAG_TCN_V2 set)
FV_META_STRUCT = struct.Struct("<3I")          # 12 bytes: input_dim, hidden_dim, history_dim

MAX_ACTOR_BIN_BYTES = 2 * 1024 * 1024  # 2 MiB hard zero-trust ceiling
MAX_H3_BIN_BYTES = 512 * 1024          # 512 KiB hard zero-trust ceiling
MAX_A3_BIN_BYTES = 512 * 1024          # 512 KiB hard zero-trust ceiling
MAX_FV_BIN_BYTES = 128 * 1024          # 128 KiB hard zero-trust ceiling

ACTOR_WEIGHT_ORDER: tuple[str, ...] = (
    "enc_in_w",
    "enc_in_b",
    "enc_ln_w",
    "enc_ln_b",
    "gru_w_ih",
    "gru_b_ih",
    "gru_w_hh",
    "gru_b_hh",
    "fc1_w",
    "fc1_b",
    "ln1_w",
    "ln1_b",
    "fc2_w",
    "fc2_b",
    "ln2_w",
    "ln2_b",
    "mu_w",
    "mu_b",
)

ACTOR_HISTORY_SET_WEIGHT_ORDER: tuple[str, ...] = (
    "hist_fc1_w",
    "hist_fc1_b",
    "hist_ln1_w",
    "hist_ln1_b",
    "hist_val_w",
    "hist_val_b",
    "hist_attn_w",
    "hist_attn_b",
    "hist_pool_w",
    "hist_pool_b",
    "hist_pool_ln_w",
    "hist_pool_ln_b",
)


def _pack_f32(arr: np.ndarray, expected_shape: tuple[int, ...], name: str) -> bytes:
    c = np.ascontiguousarray(arr, dtype="<f4")
    if c.shape != expected_shape or not np.all(np.isfinite(c)):
        raise ValueError(f"tensor {name} must be finite with shape {expected_shape}, got {c.shape}")
    return c.tobytes()


def _unpack_f32(buf: memoryview, offset: int, shape: tuple[int, ...], name: str) -> tuple[np.ndarray, int]:
    count = 1
    for dim in shape:
        count *= int(dim)
    n_bytes = count * 4
    if offset + n_bytes > len(buf):
        raise ValueError(f"truncated binary payload while reading {name}")
    arr = np.frombuffer(buf[offset : offset + n_bytes], dtype="<f4").astype(np.float32, copy=True).reshape(shape)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"non-finite float32 values in {name}")
    return arr, offset + n_bytes


def _pack_int8_per_channel(arr: np.ndarray, expected_shape: tuple[int, ...], name: str) -> bytes:
    """Pack a 2D weight matrix as `<f4` per-row scales `[rows]` followed by symmetric `<i1` `[-127, +127]` weights."""
    if len(expected_shape) != 2:
        raise ValueError(f"per-channel INT8 packing requires 2D tensor for {name}, got {expected_shape}")
    c = np.ascontiguousarray(arr, dtype=np.float32)
    if c.shape != expected_shape or not np.all(np.isfinite(c)):
        raise ValueError(f"tensor {name} must be finite with shape {expected_shape}, got {c.shape}")
    rows, _cols = expected_shape
    row_max = np.max(np.abs(c), axis=1).astype(np.float32)
    scales = (row_max / np.float32(127.0)).astype("<f4")
    if not np.all(np.isfinite(scales)) or np.any(scales < 0.0) or np.any(scales > MAX_INT8_ROW_SCALE):
        raise ValueError(f"per-channel INT8 scales out of bounds for {name}")
    safe_scales = np.where(scales > 0.0, scales, np.float32(1.0)).reshape(rows, 1)
    q = np.where(
        scales.reshape(rows, 1) > 0.0,
        np.clip(np.rint(c / safe_scales), -127.0, 127.0),
        0.0,
    ).astype("<i1")
    return scales.tobytes() + q.tobytes()


def _unpack_int8_per_channel(
    buf: memoryview,
    offset: int,
    shape: tuple[int, ...],
    name: str,
) -> tuple[np.ndarray, int]:
    """Zero-trust unpack & dequantize a per-channel symmetric INT8 2D weight matrix."""
    if len(shape) != 2:
        raise ValueError(f"per-channel INT8 unpacking requires 2D tensor for {name}, got {shape}")
    rows, cols = int(shape[0]), int(shape[1])
    scale_bytes = rows * 4
    weight_bytes = rows * cols
    if offset + scale_bytes + weight_bytes > len(buf):
        raise ValueError(f"truncated INT8 binary payload while reading {name}")
    scales = np.frombuffer(buf[offset : offset + scale_bytes], dtype="<f4").astype(np.float32, copy=True)
    offset += scale_bytes
    if not np.all(np.isfinite(scales)) or np.any(scales < 0.0) or np.any(scales > MAX_INT8_ROW_SCALE):
        raise ValueError(f"invalid per-channel INT8 scales in {name}")
    q = np.frombuffer(buf[offset : offset + weight_bytes], dtype="<i1").reshape(rows, cols)
    offset += weight_bytes
    if np.any(q < -127):
        raise ValueError(f"asymmetric INT8 weight (-128) rejected in {name}")
    deq = (q.astype(np.float32) * scales.reshape(rows, 1)).astype(np.float32, copy=False)
    if not np.all(np.isfinite(deq)):
        raise ValueError(f"non-finite dequantized float32 values in {name}")
    return deq, offset


def _wrap_envelope(
    *,
    magic: int,
    flags: int,
    payload: bytes,
    signing_seed: bytes | None,
) -> bytes:
    if signing_seed is not None:
        if not isinstance(signing_seed, (bytes, bytearray)) or len(signing_seed) != ED25519_SEED_BYTES:
            raise ValueError("signing_seed must be exactly 32 bytes")
        flags |= FLAG_SIGNED
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    header = HEADER_STRUCT.pack(magic, BIN_FORMAT_VERSION, flags, len(payload), crc)
    body = header + payload
    if signing_seed is not None:
        sig = ed25519_sign(bytes(signing_seed), body)
        return body + sig
    return body


def _unwrap_envelope(
    raw: bytes | bytearray | memoryview,
    *,
    expected_magic: int,
    max_bytes: int,
    public_key: bytes | None = None,
    require_signature: bool = False,
) -> tuple[int, memoryview]:
    data = bytes(raw)
    if len(data) < HEADER_SIZE or len(data) > max_bytes:
        raise ValueError(f"binary artifact length {len(data)} outside valid envelope range")
    magic, version, flags, payload_bytes, expected_crc = HEADER_STRUCT.unpack_from(data, 0)
    if magic != expected_magic:
        raise ValueError(f"invalid binary magic: expected 0x{expected_magic:08x}, got 0x{magic:08x}")
    if version != BIN_FORMAT_VERSION:
        raise ValueError(f"unsupported binary version: {version}")
    is_signed = bool(flags & FLAG_SIGNED)
    if require_signature and not is_signed:
        raise ValueError("binary artifact signature is required but FLAG_SIGNED is unset")
    expected_total = HEADER_SIZE + payload_bytes + (ED25519_SIGNATURE_BYTES if is_signed else 0)
    if len(data) != expected_total:
        raise ValueError(f"binary artifact length mismatch: expected {expected_total}, got {len(data)}")
    payload_mv = memoryview(data)[HEADER_SIZE : HEADER_SIZE + payload_bytes]
    actual_crc = zlib.crc32(payload_mv) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        raise ValueError("binary artifact CRC32 mismatch")
    if is_signed:
        if public_key is not None:
            if len(public_key) != ED25519_PUBLIC_KEY_BYTES:
                raise ValueError("public_key must be exactly 32 bytes")
            sig = data[HEADER_SIZE + payload_bytes :]
            if not ed25519_verify(public_key, data[: HEADER_SIZE + payload_bytes], sig):
                raise ValueError("binary artifact Ed25519 signature verification failed")
        elif require_signature:
            raise ValueError("public_key is required when require_signature=True")
    return flags, payload_mv


def encode_actor_bin(
    artifact: NeubayActorArtifact,
    *,
    signing_seed: bytes | None = None,
    quantize: str = ACTOR_QUANT_FP32,
) -> bytes:
    """Serialize a validated `NeubayActorArtifact` into compact little-endian `ACT1` binary."""
    if quantize not in ACTOR_QUANT_MODES:
        raise ValueError(f"unsupported actor quantization mode {quantize!r}; expected one of {ACTOR_QUANT_MODES}")
    use_int8 = quantize == ACTOR_QUANT_INT8_PER_CHANNEL
    flags = 0
    if artifact.skip_bean_context:
        flags |= ACTOR_FLAG_SKIP_BEAN_CONTEXT
    if artifact.dual_limit:
        flags |= ACTOR_FLAG_DUAL_LIMIT
    if artifact.history_encoding_mode == HISTORY_ENCODING_WINNER_SUMMARY:
        flags |= ACTOR_FLAG_WINNER_SUMMARY
    elif artifact.history_encoding_mode == HISTORY_ENCODING_DEEPSETS:
        flags |= ACTOR_FLAG_DEEPSETS
    elif artifact.history_encoding_mode == HISTORY_ENCODING_DEEPSETS_H3_ONLY:
        flags |= ACTOR_FLAG_DEEPSETS_H3_ONLY
    elif artifact.history_encoding_mode != HISTORY_ENCODING_LEGACY:
        raise ValueError(
            f"history_encoding_mode {artifact.history_encoding_mode!r} is not supported by ACT1 binary codec yet"
        )
    if use_int8:
        flags |= ACTOR_FLAG_INT8_PER_CHANNEL
    if artifact.history_encoder_type == HISTORY_ENCODER_SEQUENCE_A3:
        flags |= ACTOR_FLAG_ENCODER_SEQUENCE_A3
    elif artifact.history_encoder_type != HISTORY_ENCODER_H3_V2:
        raise ValueError(
            f"history_encoder_type {artifact.history_encoder_type!r} is not supported by ACT1 binary codec"
        )
    s = artifact.safety_config
    meta = ACTOR_META_STRUCT.pack(
        int(artifact.obs_dim),
        int(artifact.h3_emb_dim),
        int(artifact.rnn_hidden_dim),
        int(artifact.mlp_hidden_dim),
        int(artifact.action_dim),
        int(artifact.live_obs_dim),
        float(s.min_pressure_bar),
        float(s.max_pressure_bar),
        float(s.max_pressure_slew_bar_s),
        float(s.min_flow_ml_s),
        float(s.max_flow_ml_s),
        float(s.max_flow_slew_ml_s2),
        float(s.min_yield_stop_g),
        float(s.max_yield_stop_g),
        float(s.min_yield_ratio_mult),
        float(s.max_yield_ratio_mult),
        int(s.min_shot_steps),
        int(s.max_shot_steps),
        int(artifact.world_model_ensemble_size),
        int(artifact.training_steps),
    )
    expected_shapes = NeubayActorArtifact.expected_weight_shapes(
        artifact.obs_dim,
        artifact.rnn_hidden_dim,
        artifact.mlp_hidden_dim,
        skip_bean_context=artifact.skip_bean_context,
        dual_limit=artifact.dual_limit,
        h3_emb_dim=artifact.h3_emb_dim,
        history_encoding_mode=artifact.history_encoding_mode,
        history_set_hidden_dim=artifact.history_set_hidden_dim,
        history_set_out_dim=artifact.history_set_out_dim,
    )
    chunks = [meta]
    for key in ACTOR_WEIGHT_ORDER:
        shape = expected_shapes[key]
        if use_int8 and len(shape) == 2:
            chunks.append(_pack_int8_per_channel(artifact.weights[key], shape, key))
        else:
            chunks.append(_pack_f32(artifact.weights[key], shape, key))
    if artifact.has_history_set_encoder:
        chunks.append(
            ACTOR_DEEPSETS_META_STRUCT.pack(
                int(artifact.history_set_hidden_dim),
                int(artifact.history_set_out_dim),
            )
        )
        for key in ACTOR_HISTORY_SET_WEIGHT_ORDER:
            shape = expected_shapes[key]
            if use_int8 and len(shape) == 2:
                chunks.append(_pack_int8_per_channel(artifact.weights[key], shape, key))
            else:
                chunks.append(_pack_f32(artifact.weights[key], shape, key))
    payload = b"".join(chunks)
    if HEADER_SIZE + len(payload) + ED25519_SIGNATURE_BYTES > MAX_ACTOR_BIN_BYTES:
        raise ValueError("actor binary exceeds ESP32 size budget")
    return _wrap_envelope(magic=ACTOR_BIN_MAGIC, flags=flags, payload=payload, signing_seed=signing_seed)


def decode_actor_bin(
    raw: bytes | bytearray | memoryview,
    *,
    public_key: bytes | None = None,
    require_signature: bool = False,
) -> NeubayActorArtifact:
    """Parse and verify an `ACT1` binary artifact (FP32 or per-channel INT8) into a validated `NeubayActorArtifact`."""
    flags, payload = _unwrap_envelope(
        raw,
        expected_magic=ACTOR_BIN_MAGIC,
        max_bytes=MAX_ACTOR_BIN_BYTES,
        public_key=public_key,
        require_signature=require_signature,
    )
    known_flags = (
        FLAG_SIGNED
        | ACTOR_FLAG_SKIP_BEAN_CONTEXT
        | ACTOR_FLAG_DUAL_LIMIT
        | ACTOR_FLAG_WINNER_SUMMARY
        | ACTOR_FLAG_DEEPSETS
        | ACTOR_FLAG_DEEPSETS_H3_ONLY
        | ACTOR_FLAG_INT8_PER_CHANNEL
        | ACTOR_FLAG_ENCODER_SEQUENCE_A3
    )
    if flags & ~known_flags:
        raise ValueError(f"unsupported ACT1 flags: 0x{flags:x}")
    use_int8 = bool(flags & ACTOR_FLAG_INT8_PER_CHANNEL)
    enc_type = (
        HISTORY_ENCODER_SEQUENCE_A3
        if (flags & ACTOR_FLAG_ENCODER_SEQUENCE_A3)
        else HISTORY_ENCODER_H3_V2
    )
    hist_flag_bits = (
        int(bool(flags & ACTOR_FLAG_WINNER_SUMMARY))
        + int(bool(flags & ACTOR_FLAG_DEEPSETS))
        + int(bool(flags & ACTOR_FLAG_DEEPSETS_H3_ONLY))
    )
    if hist_flag_bits > 1:
        raise ValueError("ACT1 flags cannot set multiple mutually exclusive history encoding flags")
    if flags & ACTOR_FLAG_DEEPSETS_H3_ONLY:
        hist_mode = HISTORY_ENCODING_DEEPSETS_H3_ONLY
    elif flags & ACTOR_FLAG_DEEPSETS:
        hist_mode = HISTORY_ENCODING_DEEPSETS
    elif flags & ACTOR_FLAG_WINNER_SUMMARY:
        hist_mode = HISTORY_ENCODING_WINNER_SUMMARY
    else:
        hist_mode = HISTORY_ENCODING_LEGACY
    if len(payload) < ACTOR_META_STRUCT.size:
        raise ValueError("ACT1 payload shorter than metadata header")
    (
        obs_dim,
        h3_emb_dim,
        rnn_h,
        mlp_h,
        action_dim,
        live_obs_dim,
        min_p,
        max_p,
        max_p_slew,
        min_q,
        max_q,
        max_q_slew,
        min_y,
        max_y,
        min_y_mult,
        max_y_mult,
        min_steps,
        max_steps,
        wm_ens,
        train_steps,
    ) = ACTOR_META_STRUCT.unpack_from(payload, 0)
    skip_bean = bool(flags & ACTOR_FLAG_SKIP_BEAN_CONTEXT)
    dual_limit = bool(flags & ACTOR_FLAG_DUAL_LIMIT)
    base_expected = NeubayActorArtifact.expected_weight_shapes(
        obs_dim,
        rnn_h,
        mlp_h,
        skip_bean_context=skip_bean,
        dual_limit=dual_limit,
        h3_emb_dim=h3_emb_dim,
        history_encoding_mode=HISTORY_ENCODING_LEGACY,
    )
    offset = ACTOR_META_STRUCT.size
    weights: dict[str, np.ndarray] = {}
    for key in ACTOR_WEIGHT_ORDER:
        shape = base_expected[key]
        if use_int8 and len(shape) == 2:
            weights[key], offset = _unpack_int8_per_channel(payload, offset, shape, key)
        else:
            weights[key], offset = _unpack_f32(payload, offset, shape, key)
    hist_set_h = 0
    hist_set_o = 0
    if uses_history_set_encoder(hist_mode):
        if offset + ACTOR_DEEPSETS_META_STRUCT.size > len(payload):
            raise ValueError("ACT1 payload truncated before DeepSets metadata header")
        hist_set_h, hist_set_o = ACTOR_DEEPSETS_META_STRUCT.unpack_from(payload, offset)
        offset += ACTOR_DEEPSETS_META_STRUCT.size
        full_expected = NeubayActorArtifact.expected_weight_shapes(
            obs_dim,
            rnn_h,
            mlp_h,
            skip_bean_context=skip_bean,
            dual_limit=dual_limit,
            h3_emb_dim=h3_emb_dim,
            history_encoding_mode=hist_mode,
            history_set_hidden_dim=int(hist_set_h),
            history_set_out_dim=int(hist_set_o),
        )
        for key in ACTOR_HISTORY_SET_WEIGHT_ORDER:
            shape = full_expected[key]
            if use_int8 and len(shape) == 2:
                weights[key], offset = _unpack_int8_per_channel(payload, offset, shape, key)
            else:
                weights[key], offset = _unpack_f32(payload, offset, shape, key)
    if offset != len(payload):
        raise ValueError("ACT1 payload has trailing unread bytes")

    safety = PolicySafetyConfig(
        min_pressure_bar=float(min_p),
        max_pressure_bar=float(max_p),
        max_pressure_slew_bar_s=float(max_p_slew),
        min_flow_ml_s=float(min_q),
        max_flow_ml_s=float(max_q),
        max_flow_slew_ml_s2=float(max_q_slew),
        min_yield_stop_g=float(min_y),
        max_yield_stop_g=float(max_y),
        min_yield_ratio_mult=float(min_y_mult),
        max_yield_ratio_mult=float(max_y_mult),
        min_shot_steps=int(min_steps),
        max_shot_steps=int(max_steps),
    )
    artifact = NeubayActorArtifact(
        obs_dim=int(obs_dim),
        h3_emb_dim=int(h3_emb_dim),
        rnn_hidden_dim=int(rnn_h),
        mlp_hidden_dim=int(mlp_h),
        safety_config=safety,
        weights=weights,
        world_model_ensemble_size=int(wm_ens),
        training_steps=int(train_steps),
        skip_bean_context=skip_bean,
        dual_limit=dual_limit,
        history_encoding_mode=hist_mode,
        history_set_hidden_dim=int(hist_set_h),
        history_set_out_dim=int(hist_set_o),
        history_encoder_type=enc_type,
    )
    if artifact.action_dim != int(action_dim) or artifact.live_obs_dim != int(live_obs_dim):
        raise ValueError("ACT1 action_dim/live_obs_dim header mismatch")
    return artifact


def encode_h3_bin(
    artifact: PreferenceRewardArtifact,
    *,
    signing_seed: bytes | None = None,
) -> bytes:
    """Serialize a validated `PreferenceRewardArtifact` into compact little-endian `H3R1` binary."""
    flags = H3_FLAG_USE_LOCAL_OVERRIDE if artifact.use_local_override else 0
    if artifact.has_interaction_prior:
        flags |= H3_FLAG_HAS_INTERACTION_PRIOR
    d = REWARD_FEATURE_DIM
    h = artifact.hidden_dim
    e = artifact.emb_dim
    meta = H3_META_STRUCT.pack(
        int(d),
        int(h),
        int(e),
        int(artifact.max_history_pairs),
        float(artifact.log_lengthscale),
        float(artifact.kernel_weight),
        float(artifact.temperature),
        float(artifact.prior_strength),
        float(artifact.local_prior_decay),
    )
    chunks = [
        meta,
        _pack_f32(np.asarray(artifact.feature_median, dtype=np.float32), (d,), "feature_median"),
        _pack_f32(np.asarray(artifact.feature_scale, dtype=np.float32), (d,), "feature_scale"),
        _pack_f32(np.asarray(artifact.g_lin, dtype=np.float32), (d,), "g_lin"),
        _pack_f32(np.asarray(artifact.g_quad, dtype=np.float32), (d,), "g_quad"),
        _pack_f32(np.asarray(artifact.g_rel_quad, dtype=np.float32), (d,), "g_rel_quad"),
        _pack_f32(np.asarray(artifact.phi_fc1_weight, dtype=np.float32), (h, 2 * d), "phi_fc1_weight"),
        _pack_f32(np.asarray(artifact.phi_fc1_bias, dtype=np.float32), (h,), "phi_fc1_bias"),
        _pack_f32(np.asarray(artifact.phi_ln_weight, dtype=np.float32), (h,), "phi_ln_weight"),
        _pack_f32(np.asarray(artifact.phi_ln_bias, dtype=np.float32), (h,), "phi_ln_bias"),
        _pack_f32(np.asarray(artifact.phi_fc2_weight, dtype=np.float32), (e, h), "phi_fc2_weight"),
        _pack_f32(np.asarray(artifact.phi_fc2_bias, dtype=np.float32), (e,), "phi_fc2_bias"),
    ]
    if artifact.has_interaction_prior:
        h_int = artifact.interaction_hidden_dim
        chunks.extend(
            [
                H3_INT_META_STRUCT.pack(int(h_int)),
                _pack_f32(np.asarray(artifact.g_int_fc1_weight, dtype=np.float32), (h_int, d), "g_int_fc1_weight"),
                _pack_f32(np.asarray(artifact.g_int_fc1_bias, dtype=np.float32), (h_int,), "g_int_fc1_bias"),
                _pack_f32(np.asarray(artifact.g_int_ln_weight, dtype=np.float32), (h_int,), "g_int_ln_weight"),
                _pack_f32(np.asarray(artifact.g_int_ln_bias, dtype=np.float32), (h_int,), "g_int_ln_bias"),
                _pack_f32(np.asarray(artifact.g_int_fc2_weight, dtype=np.float32), (h_int,), "g_int_fc2_weight"),
                _pack_f32(np.asarray([float(artifact.g_int_fc2_bias or 0.0)], dtype=np.float32), (1,), "g_int_fc2_bias"),
            ]
        )
    payload = b"".join(chunks)
    if HEADER_SIZE + len(payload) + ED25519_SIGNATURE_BYTES > MAX_H3_BIN_BYTES:
        raise ValueError("H3 binary exceeds ESP32 size budget")
    return _wrap_envelope(magic=H3_BIN_MAGIC, flags=flags, payload=payload, signing_seed=signing_seed)


def decode_h3_bin(
    raw: bytes | bytearray | memoryview,
    *,
    public_key: bytes | None = None,
    require_signature: bool = False,
) -> PreferenceRewardArtifact:
    """Parse and verify an `H3R1` binary artifact into a validated `PreferenceRewardArtifact`."""
    flags, payload = _unwrap_envelope(
        raw,
        expected_magic=H3_BIN_MAGIC,
        max_bytes=MAX_H3_BIN_BYTES,
        public_key=public_key,
        require_signature=require_signature,
    )
    known_flags = FLAG_SIGNED | H3_FLAG_USE_LOCAL_OVERRIDE | H3_FLAG_HAS_INTERACTION_PRIOR
    if flags & ~known_flags:
        raise ValueError(f"unsupported H3R1 flags: 0x{flags:x}")
    if len(payload) < H3_META_STRUCT.size:
        raise ValueError("H3R1 payload shorter than metadata header")
    d, h, e, max_hist, log_ls, kw, temp, ps, lpd = H3_META_STRUCT.unpack_from(payload, 0)
    if int(d) != REWARD_FEATURE_DIM:
        raise ValueError(f"H3R1 feature_dim mismatch: expected {REWARD_FEATURE_DIM}, got {d}")
    if int(h) < 4 or int(h) > 512 or int(e) < 4 or int(e) > 256:
        raise ValueError("H3R1 hidden_dim/emb_dim out of bounds")

    offset = H3_META_STRUCT.size
    med, offset = _unpack_f32(payload, offset, (d,), "feature_median")
    sc, offset = _unpack_f32(payload, offset, (d,), "feature_scale")
    g_lin, offset = _unpack_f32(payload, offset, (d,), "g_lin")
    g_quad, offset = _unpack_f32(payload, offset, (d,), "g_quad")
    g_rel, offset = _unpack_f32(payload, offset, (d,), "g_rel_quad")
    w1, offset = _unpack_f32(payload, offset, (h, 2 * d), "phi_fc1_weight")
    b1, offset = _unpack_f32(payload, offset, (h,), "phi_fc1_bias")
    ln_w, offset = _unpack_f32(payload, offset, (h,), "phi_ln_weight")
    ln_b, offset = _unpack_f32(payload, offset, (h,), "phi_ln_bias")
    w2, offset = _unpack_f32(payload, offset, (e, h), "phi_fc2_weight")
    b2, offset = _unpack_f32(payload, offset, (e,), "phi_fc2_bias")
    iw1 = ib1 = iln_w = iln_b = iw2 = None
    ib2: float | None = None
    if flags & H3_FLAG_HAS_INTERACTION_PRIOR:
        if offset + H3_INT_META_STRUCT.size > len(payload):
            raise ValueError("H3R1 payload truncated before interaction prior header")
        (h_int,) = H3_INT_META_STRUCT.unpack_from(payload, offset)
        offset += H3_INT_META_STRUCT.size
        if int(h_int) < 4 or int(h_int) > 256:
            raise ValueError("H3R1 interaction_hidden_dim out of bounds")
        iw1, offset = _unpack_f32(payload, offset, (int(h_int), d), "g_int_fc1_weight")
        ib1, offset = _unpack_f32(payload, offset, (int(h_int),), "g_int_fc1_bias")
        iln_w, offset = _unpack_f32(payload, offset, (int(h_int),), "g_int_ln_weight")
        iln_b, offset = _unpack_f32(payload, offset, (int(h_int),), "g_int_ln_bias")
        iw2, offset = _unpack_f32(payload, offset, (int(h_int),), "g_int_fc2_weight")
        ib2_arr, offset = _unpack_f32(payload, offset, (1,), "g_int_fc2_bias")
        ib2 = float(ib2_arr[0])
    if offset != len(payload):
        raise ValueError("H3R1 payload has trailing unread bytes")

    return PreferenceRewardArtifact(
        feature_median=tuple(float(v) for v in med),
        feature_scale=tuple(float(v) for v in sc),
        g_lin=tuple(float(v) for v in g_lin),
        g_quad=tuple(float(v) for v in g_quad),
        g_rel_quad=tuple(float(v) for v in g_rel),
        phi_fc1_weight=tuple(tuple(float(x) for x in row) for row in w1),
        phi_fc1_bias=tuple(float(v) for v in b1),
        phi_ln_weight=tuple(float(v) for v in ln_w),
        phi_ln_bias=tuple(float(v) for v in ln_b),
        phi_fc2_weight=tuple(tuple(float(x) for x in row) for row in w2),
        phi_fc2_bias=tuple(float(v) for v in b2),
        log_lengthscale=float(log_ls),
        kernel_weight=float(kw),
        temperature=float(temp),
        max_history_pairs=int(max_hist),
        use_local_override=bool(flags & H3_FLAG_USE_LOCAL_OVERRIDE),
        prior_strength=float(ps),
        local_prior_decay=float(lpd),
        g_int_fc1_weight=(tuple(tuple(float(x) for x in row) for row in iw1) if iw1 is not None else None),
        g_int_fc1_bias=(tuple(float(v) for v in ib1) if ib1 is not None else None),
        g_int_ln_weight=(tuple(float(v) for v in iln_w) if iln_w is not None else None),
        g_int_ln_bias=(tuple(float(v) for v in iln_b) if iln_b is not None else None),
        g_int_fc2_weight=(tuple(float(v) for v in iw2) if iw2 is not None else None),
        g_int_fc2_bias=ib2,
    )


def encode_sequence_reward_bin(
    artifact: SequencePreferenceRewardArtifact,
    *,
    signing_seed: bytes | None = None,
) -> bytes:
    """Serialize a validated `SequencePreferenceRewardArtifact` (`v1 MLP` or `v2 Causal-TCN`) into `A3E1` binary."""
    is_tcn = artifact.encoder_type == SEQ_REWARD_ENCODER_TCN
    flags = A3_FLAG_TCN_V2 if is_tcn else 0
    in_dim = int(artifact.in_dim)
    term_dim = int(artifact.term_dim)
    h = int(artifact.step_hidden_dim)
    e = int(artifact.emb_dim)
    p_h = int(artifact.phi_hidden_dim)
    sum_dim = 2 * h + term_dim
    fc1_in = int(artifact.tcn_kernel_size) * in_dim if is_tcn else in_dim
    fc2_in = int(artifact.tcn_kernel_size) * h if is_tcn else h

    meta = A3_META_STRUCT.pack(
        in_dim,
        term_dim,
        h,
        e,
        p_h,
        int(artifact.max_history_pairs),
        float(artifact.log_lengthscale),
        float(artifact.kernel_weight),
        float(artifact.temperature),
        float(artifact.prior_strength),
        float(artifact.local_prior_decay),
    )
    chunks: list[bytes] = [meta]
    if is_tcn:
        assert artifact.step_skip_weight is not None and artifact.step_skip_bias is not None
        chunks.extend(
            [
                A3_TCN_META_STRUCT.pack(int(artifact.tcn_kernel_size), int(artifact.tcn_dilation2)),
                _pack_f32(np.asarray(artifact.step_skip_weight, dtype=np.float32), (h, in_dim), "step_skip_weight"),
                _pack_f32(np.asarray(artifact.step_skip_bias, dtype=np.float32), (h,), "step_skip_bias"),
            ]
        )
    chunks.extend(
        [
            _pack_f32(np.asarray(artifact.step_fc1_weight, dtype=np.float32), (h, fc1_in), "step_fc1_weight"),
            _pack_f32(np.asarray(artifact.step_fc1_bias, dtype=np.float32), (h,), "step_fc1_bias"),
            _pack_f32(np.asarray(artifact.step_ln1_weight, dtype=np.float32), (h,), "step_ln1_weight"),
            _pack_f32(np.asarray(artifact.step_ln1_bias, dtype=np.float32), (h,), "step_ln1_bias"),
            _pack_f32(np.asarray(artifact.step_fc2_weight, dtype=np.float32), (h, fc2_in), "step_fc2_weight"),
            _pack_f32(np.asarray(artifact.step_fc2_bias, dtype=np.float32), (h,), "step_fc2_bias"),
            _pack_f32(np.asarray(artifact.step_ln2_weight, dtype=np.float32), (h,), "step_ln2_weight"),
            _pack_f32(np.asarray(artifact.step_ln2_bias, dtype=np.float32), (h,), "step_ln2_bias"),
            _pack_f32(np.asarray(artifact.step_rew_weight, dtype=np.float32), (h,), "step_rew_weight"),
            _pack_f32(np.asarray([float(artifact.step_rew_bias)], dtype=np.float32), (1,), "step_rew_bias"),
            _pack_f32(np.asarray(artifact.term_fc1_weight, dtype=np.float32), (h, sum_dim), "term_fc1_weight"),
            _pack_f32(np.asarray(artifact.term_fc1_bias, dtype=np.float32), (h,), "term_fc1_bias"),
            _pack_f32(np.asarray(artifact.term_ln_weight, dtype=np.float32), (h,), "term_ln_weight"),
            _pack_f32(np.asarray(artifact.term_ln_bias, dtype=np.float32), (h,), "term_ln_bias"),
            _pack_f32(np.asarray(artifact.term_fc2_weight, dtype=np.float32), (h,), "term_fc2_weight"),
            _pack_f32(np.asarray([float(artifact.term_fc2_bias)], dtype=np.float32), (1,), "term_fc2_bias"),
            _pack_f32(np.asarray(artifact.base_fc_weight, dtype=np.float32), (e, sum_dim), "base_fc_weight"),
            _pack_f32(np.asarray(artifact.base_fc_bias, dtype=np.float32), (e,), "base_fc_bias"),
            _pack_f32(np.asarray(artifact.base_ln_weight, dtype=np.float32), (e,), "base_ln_weight"),
            _pack_f32(np.asarray(artifact.base_ln_bias, dtype=np.float32), (e,), "base_ln_bias"),
            _pack_f32(np.asarray(artifact.phi_fc1_weight, dtype=np.float32), (p_h, 2 * e), "phi_fc1_weight"),
            _pack_f32(np.asarray(artifact.phi_fc1_bias, dtype=np.float32), (p_h,), "phi_fc1_bias"),
            _pack_f32(np.asarray(artifact.phi_ln_weight, dtype=np.float32), (p_h,), "phi_ln_weight"),
            _pack_f32(np.asarray(artifact.phi_ln_bias, dtype=np.float32), (p_h,), "phi_ln_bias"),
            _pack_f32(np.asarray(artifact.phi_fc2_weight, dtype=np.float32), (e, p_h), "phi_fc2_weight"),
            _pack_f32(np.asarray(artifact.phi_fc2_bias, dtype=np.float32), (e,), "phi_fc2_bias"),
        ]
    )
    payload = b"".join(chunks)
    if HEADER_SIZE + len(payload) + ED25519_SIGNATURE_BYTES > MAX_A3_BIN_BYTES:
        raise ValueError("A3E1 binary exceeds ESP32 size budget")
    return _wrap_envelope(magic=A3_BIN_MAGIC, flags=flags, payload=payload, signing_seed=signing_seed)


def decode_sequence_reward_bin(
    raw: bytes | bytearray | memoryview,
    *,
    public_key: bytes | None = None,
    require_signature: bool = False,
) -> SequencePreferenceRewardArtifact:
    """Parse and verify an `A3E1` binary artifact (`v1 MLP` or `v2 Causal-TCN`) into a validated artifact."""
    flags, payload = _unwrap_envelope(
        raw,
        expected_magic=A3_BIN_MAGIC,
        max_bytes=MAX_A3_BIN_BYTES,
        public_key=public_key,
        require_signature=require_signature,
    )
    known_flags = FLAG_SIGNED | A3_FLAG_TCN_V2
    if flags & ~known_flags:
        raise ValueError(f"unsupported A3E1 flags: 0x{flags:x}")
    is_tcn = bool(flags & A3_FLAG_TCN_V2)
    if len(payload) < A3_META_STRUCT.size:
        raise ValueError("A3E1 payload shorter than metadata header")
    in_dim, term_dim, h, e, p_h, max_hist, log_ls, kw, temp, ps, lpd = A3_META_STRUCT.unpack_from(payload, 0)
    expected_in = SEQ_REWARD_V2_IN_DIM if is_tcn else SEQ_REWARD_IN_DIM
    expected_term = SEQ_REWARD_V2_TERM_DIM if is_tcn else SEQ_REWARD_TERM_DIM
    if int(in_dim) != expected_in or int(term_dim) != expected_term:
        raise ValueError(f"A3E1 input/term dim mismatch: expected ({expected_in}, {expected_term}), got ({in_dim}, {term_dim})")
    if not (4 <= int(h) <= 256) or not (4 <= int(e) <= 128) or not (4 <= int(p_h) <= 256):
        raise ValueError(f"A3E1 hidden/emb dimensions out of bounds: ({h}, {e}, {p_h})")
    if not (1 <= int(max_hist) <= 100):
        raise ValueError(f"A3E1 max_history_pairs out of bounds: {max_hist}")

    sum_dim = 2 * int(h) + int(term_dim)
    offset = A3_META_STRUCT.size
    step_skip_w = None
    step_skip_b = None
    k_sz = 1
    dil2 = 1
    if is_tcn:
        if offset + A3_TCN_META_STRUCT.size > len(payload):
            raise ValueError("A3E1 v2 payload truncated before TCN header")
        k_sz, dil2 = A3_TCN_META_STRUCT.unpack_from(payload, offset)
        offset += A3_TCN_META_STRUCT.size
        if int(k_sz) != SEQ_REWARD_TCN_KERNEL_SIZE or int(dil2) != SEQ_REWARD_TCN_DILATION2:
            raise ValueError(f"A3E1 v2 unsupported TCN kernel/dilation: ({k_sz}, {dil2})")
        step_skip_w, offset = _unpack_f32(payload, offset, (int(h), int(in_dim)), "step_skip_weight")
        step_skip_b, offset = _unpack_f32(payload, offset, (int(h),), "step_skip_bias")

    fc1_in = int(k_sz) * int(in_dim) if is_tcn else int(in_dim)
    fc2_in = int(k_sz) * int(h) if is_tcn else int(h)
    step_fc1_w, offset = _unpack_f32(payload, offset, (int(h), fc1_in), "step_fc1_weight")
    step_fc1_b, offset = _unpack_f32(payload, offset, (int(h),), "step_fc1_bias")
    step_ln1_w, offset = _unpack_f32(payload, offset, (int(h),), "step_ln1_weight")
    step_ln1_b, offset = _unpack_f32(payload, offset, (int(h),), "step_ln1_bias")
    step_fc2_w, offset = _unpack_f32(payload, offset, (int(h), fc2_in), "step_fc2_weight")
    step_fc2_b, offset = _unpack_f32(payload, offset, (int(h),), "step_fc2_bias")
    step_ln2_w, offset = _unpack_f32(payload, offset, (int(h),), "step_ln2_weight")
    step_ln2_b, offset = _unpack_f32(payload, offset, (int(h),), "step_ln2_bias")
    step_rew_w, offset = _unpack_f32(payload, offset, (int(h),), "step_rew_weight")
    step_rew_b, offset = _unpack_f32(payload, offset, (1,), "step_rew_bias")
    term_fc1_w, offset = _unpack_f32(payload, offset, (int(h), sum_dim), "term_fc1_weight")
    term_fc1_b, offset = _unpack_f32(payload, offset, (int(h),), "term_fc1_bias")
    term_ln_w, offset = _unpack_f32(payload, offset, (int(h),), "term_ln_weight")
    term_ln_b, offset = _unpack_f32(payload, offset, (int(h),), "term_ln_bias")
    term_fc2_w, offset = _unpack_f32(payload, offset, (int(h),), "term_fc2_weight")
    term_fc2_b, offset = _unpack_f32(payload, offset, (1,), "term_fc2_bias")
    base_fc_w, offset = _unpack_f32(payload, offset, (int(e), sum_dim), "base_fc_weight")
    base_fc_b, offset = _unpack_f32(payload, offset, (int(e),), "base_fc_bias")
    base_ln_w, offset = _unpack_f32(payload, offset, (int(e),), "base_ln_weight")
    base_ln_b, offset = _unpack_f32(payload, offset, (int(e),), "base_ln_bias")
    phi_fc1_w, offset = _unpack_f32(payload, offset, (int(p_h), 2 * int(e)), "phi_fc1_weight")
    phi_fc1_b, offset = _unpack_f32(payload, offset, (int(p_h),), "phi_fc1_bias")
    phi_ln_w, offset = _unpack_f32(payload, offset, (int(p_h),), "phi_ln_weight")
    phi_ln_b, offset = _unpack_f32(payload, offset, (int(p_h),), "phi_ln_bias")
    phi_fc2_w, offset = _unpack_f32(payload, offset, (int(e), int(p_h)), "phi_fc2_weight")
    phi_fc2_b, offset = _unpack_f32(payload, offset, (int(e),), "phi_fc2_bias")
    if offset != len(payload):
        raise ValueError("A3E1 payload has trailing unread bytes")

    return SequencePreferenceRewardArtifact(
        step_fc1_weight=tuple(tuple(float(x) for x in row) for row in step_fc1_w),
        step_fc1_bias=tuple(float(v) for v in step_fc1_b),
        step_ln1_weight=tuple(float(v) for v in step_ln1_w),
        step_ln1_bias=tuple(float(v) for v in step_ln1_b),
        step_fc2_weight=tuple(tuple(float(x) for x in row) for row in step_fc2_w),
        step_fc2_bias=tuple(float(v) for v in step_fc2_b),
        step_ln2_weight=tuple(float(v) for v in step_ln2_w),
        step_ln2_bias=tuple(float(v) for v in step_ln2_b),
        step_rew_weight=tuple(float(v) for v in step_rew_w),
        step_rew_bias=float(step_rew_b[0]),
        term_fc1_weight=tuple(tuple(float(x) for x in row) for row in term_fc1_w),
        term_fc1_bias=tuple(float(v) for v in term_fc1_b),
        term_ln_weight=tuple(float(v) for v in term_ln_w),
        term_ln_bias=tuple(float(v) for v in term_ln_b),
        term_fc2_weight=tuple(float(v) for v in term_fc2_w),
        term_fc2_bias=float(term_fc2_b[0]),
        base_fc_weight=tuple(tuple(float(x) for x in row) for row in base_fc_w),
        base_fc_bias=tuple(float(v) for v in base_fc_b),
        base_ln_weight=tuple(float(v) for v in base_ln_w),
        base_ln_bias=tuple(float(v) for v in base_ln_b),
        phi_fc1_weight=tuple(tuple(float(x) for x in row) for row in phi_fc1_w),
        phi_fc1_bias=tuple(float(v) for v in phi_fc1_b),
        phi_ln_weight=tuple(float(v) for v in phi_ln_w),
        phi_ln_bias=tuple(float(v) for v in phi_ln_b),
        phi_fc2_weight=tuple(tuple(float(x) for x in row) for row in phi_fc2_w),
        phi_fc2_bias=tuple(float(v) for v in phi_fc2_b),
        log_lengthscale=float(log_ls),
        kernel_weight=float(kw),
        temperature=float(temp),
        prior_strength=float(ps),
        local_prior_decay=float(lpd),
        max_history_pairs=int(max_hist),
        format=SEQ_REWARD_V2_FORMAT if is_tcn else SEQ_REWARD_FORMAT,
        encoder_type=SEQ_REWARD_ENCODER_TCN if is_tcn else SEQ_REWARD_ENCODER_MLP,
        in_dim=int(in_dim),
        term_dim=int(term_dim),
        step_skip_weight=(tuple(tuple(float(x) for x in row) for row in step_skip_w) if step_skip_w is not None else None),
        step_skip_bias=(tuple(float(v) for v in step_skip_b) if step_skip_b is not None else None),
        tcn_kernel_size=int(k_sz),
        tcn_dilation2=int(dil2),
    )


def build_esp32_golden_parity_fixture(
    actor: NeubayActorArtifact,
    reward: PreferenceRewardArtifact,
    *,
    signing_seed: bytes | None = None,
    include_binary_b64: bool = False,
    quantize: str = ACTOR_QUANT_FP32,
) -> dict[str, Any]:
    """Generate deterministic golden Python-vs-C++ parity vectors for `pio test -e native`."""
    actor_bytes = encode_actor_bin(actor, signing_seed=signing_seed, quantize=quantize)
    h3_bytes = encode_h3_bin(reward, signing_seed=signing_seed)
    pub_hex = public_key_from_seed(signing_seed).hex() if signing_seed is not None else None

    # Decode right back through binary path so golden expectations match float32 binary weights bit-for-bit!
    pub_bytes = public_key_from_seed(signing_seed) if signing_seed is not None else None
    actor_f32 = decode_actor_bin(actor_bytes, public_key=pub_bytes, require_signature=(signing_seed is not None))
    h3_f32 = decode_h3_bin(h3_bytes, public_key=pub_bytes, require_signature=(signing_seed is not None))

    # Build three contrasting synthetic preference shots (SOUP, Modern Turbo, and Classic 9-bar)
    # so multi-pair DeepSets attention pooling and H3 kernel voting are exercised non-trivially.
    soup_vec = [
        3.2, 18.0, 24.0, 3.0, 2.6, 2.2, 2.7, 2.8, 0.3, 1.8, 1.2, 0.6, 0.25, 88.0,
        1.9, 2.4, 0.2, 1.2, 0.4, 0.15, 0.3, -0.5,
    ]
    turbo_vec = [
        2.6, 18.0, 19.0, 4.0, 2.3, 1.9, 2.4, 2.5, 0.4, 5.8, 4.9, 0.9, 0.20, 91.5,
        1.05, 1.35, 0.15, 1.15, 0.30, 0.12, 0.22, -0.25,
    ]
    classic_vec = [
        2.0, 18.0, 30.0, 6.0, 1.2, 0.8, 1.3, 1.4, 0.2, 9.0, 7.8, 1.2, 0.15, 93.0,
        0.45, 0.55, 0.05, 1.1, 0.1, 0.20, 0.2, 0.0,
    ]
    f_soup = RewardShotFeatures(tuple(soup_vec))
    f_turbo = RewardShotFeatures(tuple(turbo_vec))
    f_classic = RewardShotFeatures(tuple(classic_vec))
    hist_soup_pairs_json = [
        {"winner": soup_vec, "loser": classic_vec, "confidence": 1.2},
        {"winner": turbo_vec, "loser": classic_vec, "confidence": 0.85},
    ]
    hist_soup_prior_json = [soup_vec, turbo_vec, classic_vec]
    hist_soup = BeanPreferenceHistory(
        comparisons=(
            HistoricalPreferenceObservation(f_soup, f_classic, confidence=1.2),
            HistoricalPreferenceObservation(f_turbo, f_classic, confidence=0.85),
        ),
        prior_shot_features=(f_soup, f_turbo, f_classic),
    )

    h3_cases = [
        {
            "name": "cold_soup",
            "features": soup_vec,
            "history_pairs": [],
            "prior_shot_features": [],
            "expected_score": float(h3_f32.score(f_soup, BeanPreferenceHistory.empty())),
        },
        {
            "name": "warm_soup_given_soup_history",
            "features": soup_vec,
            "history_pairs": hist_soup_pairs_json,
            "prior_shot_features": hist_soup_prior_json,
            "expected_score": float(h3_f32.score(f_soup, hist_soup)),
        },
        {
            "name": "warm_classic_given_soup_history",
            "features": classic_vec,
            "history_pairs": hist_soup_pairs_json,
            "prior_shot_features": hist_soup_prior_json,
            "expected_score": float(h3_f32.score(f_classic, hist_soup)),
        },
    ]

    # Deterministic 22D feature extraction parity vector (includes extended-recording & cup-removal ticks to test filtering).
    fe_elapsed: list[float] = []
    fe_p: list[float] = []
    fe_pt: list[float] = []
    fe_q: list[float] = []
    fe_w: list[float] = []
    fe_temp: list[float] = []
    fe_valve: list[int] = []
    fe_sys: list[int] = []
    w_acc = 0.0
    for i in range(44):
        t_s = 0.25 * i
        is_ext = i >= 42
        is_cup_drop = i == 41
        valve_on = 1 if i < 40 else 0
        p_t = 2.0 if i < 8 else (8.5 - 0.08 * (i - 8) if i < 40 else 0.0)
        p_v = max(0.0, p_t - 0.15 * math.sin(0.3 * i)) if valve_on else 0.0
        q_v = 0.0 if i < 8 else (1.55 + 0.02 * (i - 8) if valve_on else 0.0)
        if not is_cup_drop and not is_ext:
            w_acc += 0.25 * q_v
            w_v = w_acc
        elif is_cup_drop:
            w_v = max(0.0, w_acc - 5.0)
        else:
            w_v = w_acc
        fe_elapsed.append(round(t_s, 4))
        fe_p.append(round(p_v, 5))
        fe_pt.append(round(p_t, 5))
        fe_q.append(round(q_v, 5))
        fe_w.append(round(w_v, 5))
        fe_temp.append(round(92.8 + 0.01 * i, 4))
        fe_valve.append(valve_on)
        fe_sys.append(16 if is_ext else 0)
    fe_expected = extract_reward_features_22d(
        elapsed_s=fe_elapsed,
        pressure_bar=fe_p,
        beverage_flow_gs=fe_q,
        weight_g=fe_w,
        dose_g=18.0,
        pressure_target_bar=fe_pt,
        temperature_c=fe_temp,
        valve_open=[bool(v) for v in fe_valve],
        system_info=fe_sys,
        roast_level_code=2.0,
    )
    feature_extraction_case = {
        "dose_g": 18.0,
        "roast_level_code": 2.0,
        "elapsed_s": fe_elapsed,
        "pressure_bar": fe_p,
        "pressure_target_bar": fe_pt,
        "beverage_flow_gs": fe_q,
        "weight_g": fe_w,
        "temperature_c": fe_temp,
        "valve_open": fe_valve,
        "system_info": fe_sys,
        "expected_features_22d": [float(v) for v in fe_expected.values],
    }

    # Build multi-tick closed-loop golden trace for both Open Adaptive (warm, 2-pair DeepSets) and Equipped SOUP (cold).
    scenarios: list[dict[str, Any]] = []
    for name, sp, hist, hist_pairs_j, hist_prior_j, dose, y_hint, roast in (
        ("open_adaptive_warm_soup", BrewStylePrior.open_adaptive(), hist_soup, hist_soup_pairs_json, hist_soup_prior_json, 18.0, 58.0, 2.0),
        ("equipped_soup_cold", BrewStylePrior.soup(), BeanPreferenceHistory.empty(), [], [], 17.0, 54.4, 1.0),
    ):
        b_ctx = actor_f32.build_runtime_bean_context(
            h3_f32,
            hist,
            dose_in_g=dose,
            target_yield_hint_g=y_hint,
            roast_level_code=roast,
            style_prior=sp if actor_f32.dual_limit else None,
        )
        h_state = actor_f32.initial_hidden()
        prev_p = 1.0
        prev_q = 4.0
        prev_y = y_hint
        prev_mode = PUMP_TARGET_MODE_FLOW if sp.primary_pump_mode == PUMP_TARGET_MODE_FLOW else PUMP_TARGET_MODE_PRESSURE
        ticks: list[dict[str, Any]] = []
        for idx in range(5):
            elapsed_s = idx * 0.25
            p_cur = min(sp.max_pressure_bar, 0.4 + 0.35 * idx)
            qp_cur = 2.0 + 0.4 * idx
            qb_cur = 0.0 if idx < 2 else 0.8 * (idx - 1)
            w_cur = 0.0 if idx < 2 else 0.25 * qb_cur * (idx - 1)
            wp_cur = 10.0 + 0.7 * idx
            obs = build_live_policy_obs(
                pressure_bar=p_cur,
                pump_flow_ml_s=qp_cur,
                beverage_flow_g_s=qb_cur,
                weight_g=w_cur,
                water_pumped_ml=wp_cur,
                temperature_c=sp.default_temperature_c,
                elapsed_s=elapsed_s,
                prev_pressure_target_bar=prev_p,
                prev_yield_stop_g=prev_y,
                target_yield_hint_g=y_hint,
                bean_context=b_ctx,
                prev_flow_target_ml_s=prev_q if actor_f32.dual_limit else None,
                prev_pump_mode=prev_mode,
            )
            raw_act, h_state = actor_f32.step_raw_numpy(obs, h_state)
            if actor_f32.dual_limit:
                cmd = actor_f32.safety_config.decode_safe_dual_action(
                    raw_act,
                    previous_pressure_bar=prev_p,
                    previous_flow_ml_s=prev_q,
                    target_yield_hint_g=y_hint,
                    style_prior=sp,
                    dt_s=0.25,
                )
            else:
                cmd = actor_f32.safety_config.decode_safe_action(
                    raw_act,
                    previous_pressure_bar=prev_p,
                    target_yield_hint_g=y_hint,
                    dt_s=0.25,
                )
            ticks.append(
                {
                    "tick": idx,
                    "telemetry": {
                        "pressure_bar": float(p_cur),
                        "pump_flow_ml_s": float(qp_cur),
                        "beverage_flow_g_s": float(qb_cur),
                        "weight_g": float(w_cur),
                        "water_pumped_ml": float(wp_cur),
                        "temperature_c": float(sp.default_temperature_c),
                        "elapsed_s": float(elapsed_s),
                        "prev_pressure_target_bar": float(prev_p),
                        "prev_flow_target_ml_s": float(prev_q),
                        "prev_yield_stop_g": float(prev_y),
                        "prev_pump_mode": int(prev_mode),
                    },
                    "obs": [float(v) for v in obs],
                    "expected_raw_action": [float(v) for v in raw_act],
                    "expected_command": {
                        "pump_target_mode": int(cmd.pump_target_mode),
                        "pressure_target_bar": float(cmd.pressure_target_bar),
                        "flow_target_ml_s": float(cmd.flow_target_ml_s),
                        "yield_stop_g": float(cmd.yield_stop_g),
                    },
                }
            )
            prev_p = cmd.pressure_target_bar
            prev_q = cmd.flow_target_ml_s
            prev_y = cmd.yield_stop_g
            prev_mode = cmd.pump_target_mode
        scenarios.append(
            {
                "name": name,
                "style_prior": sp.to_dict(),
                "history_pairs": hist_pairs_j,
                "prior_shot_features": hist_prior_j,
                "dose_in_g": dose,
                "target_yield_hint_g": y_hint,
                "roast_level_code": roast,
                "bean_context_vector": [float(v) for v in b_ctx.vector],
                "ticks": ticks,
            }
        )

    out: dict[str, Any] = {
        "format": "espresso_rl_esp32_golden_v1",
        "actor_bin_bytes": len(actor_bytes),
        "actor_bin_crc32": zlib.crc32(actor_bytes[HEADER_SIZE : HEADER_SIZE + HEADER_STRUCT.unpack_from(actor_bytes, 0)[3]]) & 0xFFFFFFFF,
        "h3_bin_bytes": len(h3_bytes),
        "h3_bin_crc32": zlib.crc32(h3_bytes[HEADER_SIZE : HEADER_SIZE + HEADER_STRUCT.unpack_from(h3_bytes, 0)[3]]) & 0xFFFFFFFF,
        "ed25519_public_key_hex": pub_hex,
        "actor_meta": {
            "obs_dim": actor_f32.obs_dim,
            "h3_emb_dim": actor_f32.h3_emb_dim,
            "rnn_hidden_dim": actor_f32.rnn_hidden_dim,
            "mlp_hidden_dim": actor_f32.mlp_hidden_dim,
            "action_dim": actor_f32.action_dim,
            "live_obs_dim": actor_f32.live_obs_dim,
            "skip_bean_context": actor_f32.skip_bean_context,
            "dual_limit": actor_f32.dual_limit,
            "quantize": quantize,
            "history_encoding_mode": actor_f32.history_encoding_mode,
            "history_set_hidden_dim": actor_f32.history_set_hidden_dim,
            "history_set_out_dim": actor_f32.history_set_out_dim,
        },
        "h3_meta": {
            "feature_dim": REWARD_FEATURE_DIM,
            "hidden_dim": h3_f32.hidden_dim,
            "emb_dim": h3_f32.emb_dim,
            "use_local_override": h3_f32.use_local_override,
            "prior_strength": h3_f32.prior_strength,
            "local_prior_decay": h3_f32.local_prior_decay,
            "kernel_weight": h3_f32.kernel_weight,
            "temperature": h3_f32.temperature,
        },
        "feature_extraction_case": feature_extraction_case,
        "h3_cases": h3_cases,
        "actor_scenarios": scenarios,
    }
    if include_binary_b64:
        out["actor_bin_b64"] = base64.b64encode(actor_bytes).decode("ascii")
        out["h3_bin_b64"] = base64.b64encode(h3_bytes).decode("ascii")
    return out


def _make_synthetic_shot_telemetry(
    *,
    n_ticks: int,
    dt_s: float,
    dose_g: float,
    peak_p: float,
    tail_p: float,
    flow_gs: float,
    temp_c: float,
    preinf_ticks: int,
    roast_level_code: float,
    include_artifacts: bool = False,
) -> dict[str, Any]:
    elapsed: list[float] = []
    pressure: list[float] = []
    pump_flow: list[float] = []
    flow: list[float] = []
    weight: list[float] = []
    temp: list[float] = []
    valve: list[int] = []
    sys_info: list[int] = []
    w_acc = 0.0
    total = n_ticks + (4 if include_artifacts else 0)
    for i in range(total):
        t_s = dt_s * i
        is_ext = include_artifacts and i >= n_ticks + 2
        is_cup_drop = include_artifacts and i == n_ticks + 1
        valve_on = 1 if i < n_ticks else 0
        if not valve_on:
            p_v = 0.0
            q_v = 0.0
            qp_v = 0.0
        elif i < preinf_ticks:
            p_v = min(2.0, peak_p * 0.4) * (i + 1) / max(1, preinf_ticks)
            q_v = 0.0 if i < preinf_ticks - 2 else 0.25 * flow_gs
            qp_v = max(q_v + 0.15, 2.2 - 0.1 * i)
        else:
            frac = float(i - preinf_ticks) / max(1.0, float(n_ticks - preinf_ticks - 1))
            p_v = max(0.2, peak_p + (tail_p - peak_p) * frac - 0.12 * math.sin(0.3 * i))
            q_v = max(0.05, flow_gs * (0.85 + 0.30 * frac))
            qp_v = max(q_v, q_v * 1.08 + 0.08)
        if not is_cup_drop and not is_ext:
            w_acc += dt_s * q_v
            w_v = w_acc
        elif is_cup_drop:
            w_v = max(0.0, w_acc - 5.0)
        else:
            w_v = w_acc
        elapsed.append(round(t_s, 4))
        pressure.append(round(p_v, 5))
        pump_flow.append(round(qp_v, 5))
        flow.append(round(q_v, 5))
        weight.append(round(w_v, 5))
        temp.append(round(temp_c + 0.008 * i, 4))
        valve.append(valve_on)
        sys_info.append(16 if is_ext else 0)
    return {
        "dose_g": float(dose_g),
        "roast_level_code": float(roast_level_code),
        "elapsed_s": elapsed,
        "pressure_bar": pressure,
        "pump_flow_ml_s": pump_flow,
        "beverage_flow_gs": flow,
        "weight_g": weight,
        "temperature_c": temp,
        "valve_open": valve,
        "system_info": sys_info,
    }


def build_esp32_sequence_golden_parity_fixture(
    actor: NeubayActorArtifact,
    seq_reward: SequencePreferenceRewardArtifact,
    *,
    signing_seed: bytes | None = None,
    include_binary_b64: bool = False,
    quantize: str = ACTOR_QUANT_INT8_PER_CHANNEL,
) -> dict[str, Any]:
    """Generate deterministic Python-vs-C++17 parity vectors for `ACT1(A3) + A3E1` (`pio test -e native`)."""
    if actor.history_encoder_type != HISTORY_ENCODER_SEQUENCE_A3:
        raise ValueError(
            f"build_esp32_sequence_golden_parity_fixture requires actor.history_encoder_type="
            f"{HISTORY_ENCODER_SEQUENCE_A3!r}, got {actor.history_encoder_type!r}"
        )
    if actor.h3_emb_dim != seq_reward.emb_dim:
        raise ValueError(f"actor h3_emb_dim ({actor.h3_emb_dim}) != A3 emb_dim ({seq_reward.emb_dim})")

    actor_bytes = encode_actor_bin(actor, signing_seed=signing_seed, quantize=quantize)
    a3_bytes = encode_sequence_reward_bin(seq_reward, signing_seed=signing_seed)
    pub_bytes = public_key_from_seed(signing_seed) if signing_seed is not None else None
    pub_hex = pub_bytes.hex() if pub_bytes is not None else None

    # Decode right back through binary path so golden expectations match float32 / dequantized binary weights bit-for-bit.
    actor_f32 = decode_actor_bin(actor_bytes, public_key=pub_bytes, require_signature=(signing_seed is not None))
    a3_f32 = decode_sequence_reward_bin(a3_bytes, public_key=pub_bytes, require_signature=(signing_seed is not None))

    # Build 3 contrasting synthetic trajectories (SOUP, Turbo, Classic 9-bar) with jittered timestamps and artifacts on the first.
    soup_raw = _make_synthetic_shot_telemetry(
        n_ticks=88,
        dt_s=0.275,
        dose_g=18.0,
        peak_p=1.9,
        tail_p=1.1,
        flow_gs=2.65,
        temp_c=88.0,
        preinf_ticks=12,
        roast_level_code=2.0,
        include_artifacts=True,
    )
    turbo_raw = _make_synthetic_shot_telemetry(
        n_ticks=76,
        dt_s=0.25,
        dose_g=18.0,
        peak_p=5.8,
        tail_p=4.6,
        flow_gs=2.45,
        temp_c=91.5,
        preinf_ticks=10,
        roast_level_code=2.0,
    )
    classic_raw = _make_synthetic_shot_telemetry(
        n_ticks=116,
        dt_s=0.25,
        dose_g=18.0,
        peak_p=9.0,
        tail_p=7.2,
        flow_gs=1.35,
        temp_c=93.0,
        preinf_ticks=16,
        roast_level_code=3.0,
    )

    fv = int(a3_f32.feature_version)

    def _obs_from_raw(raw: Mapping[str, Any]) -> SequenceShotObservation:
        return extract_sequence_reward_observation(
            elapsed_s=raw["elapsed_s"],
            pressure_bar=raw["pressure_bar"],
            beverage_flow_gs=raw["beverage_flow_gs"],
            weight_g=raw["weight_g"],
            temperature_c=raw["temperature_c"],
            valve_open=[bool(v) for v in raw["valve_open"]],
            system_info=raw["system_info"],
            dose_g=float(raw["dose_g"]),
            roast_level_code=float(raw["roast_level_code"]),
            pump_flow_ml_s=raw["pump_flow_ml_s"] if fv == 2 else None,
            feature_version=fv,
        )

    obs_soup = _obs_from_raw(soup_raw)
    obs_turbo = _obs_from_raw(turbo_raw)
    obs_classic = _obs_from_raw(classic_raw)

    soup_rc, soup_rt, soup_base, _ = a3_f32.encode_trajectory(obs_soup)
    turbo_rc, turbo_rt, turbo_base, _ = a3_f32.encode_trajectory(obs_turbo)
    classic_rc, classic_rt, classic_base, _ = a3_f32.encode_trajectory(obs_classic)

    soup_phys = extract_shot_physical_summary_8d_from_sequence(obs_soup)
    turbo_phys = extract_shot_physical_summary_8d_from_sequence(obs_turbo)
    classic_phys = extract_shot_physical_summary_8d_from_sequence(obs_classic)

    trajectory_extraction_case = {
        **soup_raw,
        "expected_step_count": int(obs_soup.step_count),
        "expected_term": [float(v) for v in obs_soup.term],
        "expected_phys_8d": [float(v) for v in soup_phys],
        "expected_r_curve": float(soup_rc),
        "expected_r_term": float(soup_rt),
        "expected_base_emb": [float(v) for v in soup_base],
    }

    shot_catalog = {
        "soup": {
            "telemetry": soup_raw,
            "base_emb": [float(v) for v in soup_base],
            "phys_8d": [float(v) for v in soup_phys],
            "r_curve": float(soup_rc),
            "r_term": float(soup_rt),
        },
        "turbo": {
            "telemetry": turbo_raw,
            "base_emb": [float(v) for v in turbo_base],
            "phys_8d": [float(v) for v in turbo_phys],
            "r_curve": float(turbo_rc),
            "r_term": float(turbo_rt),
        },
        "classic": {
            "telemetry": classic_raw,
            "base_emb": [float(v) for v in classic_base],
            "phys_8d": [float(v) for v in classic_phys],
            "r_curve": float(classic_rc),
            "r_term": float(classic_rt),
        },
    }

    hist_soup = SequencePreferenceHistory(
        comparisons=(
            SequenceHistoricalPreferenceObservation(obs_soup, obs_classic, confidence=1.2),
            SequenceHistoricalPreferenceObservation(obs_turbo, obs_classic, confidence=0.85),
        ),
        prior_shot_observations=(obs_soup, obs_turbo, obs_classic),
    )
    hist_soup_pairs_json = [
        {"winner": "soup", "loser": "classic", "confidence": 1.2},
        {"winner": "turbo", "loser": "classic", "confidence": 0.85},
    ]
    hist_soup_prior_json = ["soup", "turbo", "classic"]

    a3_cases = [
        {
            "name": "cold_soup",
            "query": "soup",
            "history_pairs": [],
            "prior_shots": [],
            "expected_score": float(a3_f32.score(obs_soup, SequencePreferenceHistory.empty())),
        },
        {
            "name": "warm_soup_given_soup_history",
            "query": "soup",
            "history_pairs": hist_soup_pairs_json,
            "prior_shots": hist_soup_prior_json,
            "expected_score": float(a3_f32.score(obs_soup, hist_soup)),
        },
        {
            "name": "warm_classic_given_soup_history",
            "query": "classic",
            "history_pairs": hist_soup_pairs_json,
            "prior_shots": hist_soup_prior_json,
            "expected_score": float(a3_f32.score(obs_classic, hist_soup)),
        },
    ]

    scenarios: list[dict[str, Any]] = []
    for name, sp, hist, hist_pairs_j, hist_prior_j, dose, y_hint, roast in (
        ("open_adaptive_warm_soup", BrewStylePrior.open_adaptive(), hist_soup, hist_soup_pairs_json, hist_soup_prior_json, 18.0, 58.0, 2.0),
        ("equipped_soup_cold", BrewStylePrior.soup(), SequencePreferenceHistory.empty(), [], [], 17.0, 54.4, 1.0),
        (
            "forced_pressure_only_cold",
            apply_control_mode_override(BrewStylePrior.open_adaptive(), STYLE_MODE_PRESSURE),
            SequencePreferenceHistory.empty(),
            [],
            [],
            18.0,
            36.0,
            3.0,
        ),
        (
            "forced_flow_only_cold",
            apply_control_mode_override(BrewStylePrior.open_adaptive(), STYLE_MODE_FLOW),
            SequencePreferenceHistory.empty(),
            [],
            [],
            18.0,
            40.0,
            2.0,
        ),
    ):
        b_ctx = actor_f32.build_runtime_bean_context_sequence(
            a3_f32,
            hist,
            dose_in_g=dose,
            target_yield_hint_g=y_hint,
            roast_level_code=roast,
            style_prior=sp if actor_f32.dual_limit else None,
        )
        h_state = actor_f32.initial_hidden()
        prev_p, prev_q, prev_mode = resolve_initial_live_targets(
            is_adaptive_profile=True,
            style_prior=sp,
            safety_config=actor_f32.safety_config,
            base_pump_mode=PUMP_TARGET_MODE_PRESSURE,
            base_pressure_target_bar=0.0,
            base_flow_target_ml_s=0.0,
        )
        prev_y = y_hint
        ticks: list[dict[str, Any]] = []
        for idx in range(5):
            elapsed_s = idx * 0.25
            p_cur = min(sp.max_pressure_bar, 0.4 + 0.35 * idx)
            qp_cur = 2.0 + 0.4 * idx
            qb_cur = 0.0 if idx < 2 else 0.8 * (idx - 1)
            w_cur = 0.0 if idx < 2 else 0.25 * qb_cur * (idx - 1)
            wp_cur = 10.0 + 0.7 * idx
            obs = build_live_policy_obs(
                pressure_bar=p_cur,
                pump_flow_ml_s=qp_cur,
                beverage_flow_g_s=qb_cur,
                weight_g=w_cur,
                water_pumped_ml=wp_cur,
                temperature_c=sp.default_temperature_c,
                elapsed_s=elapsed_s,
                prev_pressure_target_bar=prev_p,
                prev_yield_stop_g=prev_y,
                target_yield_hint_g=y_hint,
                bean_context=b_ctx,
                prev_flow_target_ml_s=prev_q if actor_f32.dual_limit else None,
                prev_pump_mode=prev_mode,
            )
            raw_act, h_state = actor_f32.step_raw_numpy(obs, h_state)
            cmd = actor_f32.safety_config.decode_safe_dual_action(
                raw_act,
                previous_pressure_bar=prev_p,
                previous_flow_ml_s=prev_q,
                target_yield_hint_g=y_hint,
                style_prior=sp,
                dt_s=0.25,
            )
            ticks.append(
                {
                    "tick": idx,
                    "telemetry": {
                        "pressure_bar": float(p_cur),
                        "pump_flow_ml_s": float(qp_cur),
                        "beverage_flow_g_s": float(qb_cur),
                        "weight_g": float(w_cur),
                        "water_pumped_ml": float(wp_cur),
                        "temperature_c": float(sp.default_temperature_c),
                        "elapsed_s": float(elapsed_s),
                        "prev_pressure_target_bar": float(prev_p),
                        "prev_flow_target_ml_s": float(prev_q),
                        "prev_yield_stop_g": float(prev_y),
                        "prev_pump_mode": int(prev_mode),
                    },
                    "obs": [float(v) for v in obs],
                    "expected_raw_action": [float(v) for v in raw_act],
                    "expected_command": {
                        "pump_target_mode": int(cmd.pump_target_mode),
                        "pressure_target_bar": float(cmd.pressure_target_bar),
                        "flow_target_ml_s": float(cmd.flow_target_ml_s),
                        "yield_stop_g": float(cmd.yield_stop_g),
                    },
                }
            )
            prev_p = cmd.pressure_target_bar
            prev_q = cmd.flow_target_ml_s
            prev_y = cmd.yield_stop_g
            prev_mode = cmd.pump_target_mode
        scenarios.append(
            {
                "name": name,
                "style_prior": sp.to_dict(),
                "history_pairs": hist_pairs_j,
                "prior_shots": hist_prior_j,
                "dose_in_g": dose,
                "target_yield_hint_g": y_hint,
                "roast_level_code": roast,
                "bean_context_vector": [float(v) for v in b_ctx.vector],
                "ticks": ticks,
            }
        )

    out: dict[str, Any] = {
        "format": "espresso_rl_esp32_a3_golden_v1",
        "actor_bin_bytes": len(actor_bytes),
        "actor_bin_crc32": zlib.crc32(actor_bytes[HEADER_SIZE : HEADER_SIZE + HEADER_STRUCT.unpack_from(actor_bytes, 0)[3]]) & 0xFFFFFFFF,
        "a3_bin_bytes": len(a3_bytes),
        "a3_bin_crc32": zlib.crc32(a3_bytes[HEADER_SIZE : HEADER_SIZE + HEADER_STRUCT.unpack_from(a3_bytes, 0)[3]]) & 0xFFFFFFFF,
        "ed25519_public_key_hex": pub_hex,
        "actor_meta": {
            "obs_dim": actor_f32.obs_dim,
            "h3_emb_dim": actor_f32.h3_emb_dim,
            "rnn_hidden_dim": actor_f32.rnn_hidden_dim,
            "mlp_hidden_dim": actor_f32.mlp_hidden_dim,
            "action_dim": actor_f32.action_dim,
            "live_obs_dim": actor_f32.live_obs_dim,
            "skip_bean_context": actor_f32.skip_bean_context,
            "dual_limit": actor_f32.dual_limit,
            "quantize": quantize,
            "history_encoding_mode": actor_f32.history_encoding_mode,
            "history_encoder_type": actor_f32.history_encoder_type,
            "history_set_hidden_dim": actor_f32.history_set_hidden_dim,
            "history_set_out_dim": actor_f32.history_set_out_dim,
        },
        "a3_meta": {
            "in_dim": int(a3_f32.in_dim),
            "term_dim": int(a3_f32.term_dim),
            "encoder_type": str(a3_f32.encoder_type),
            "feature_version": int(a3_f32.feature_version),
            "tcn_kernel_size": int(a3_f32.tcn_kernel_size),
            "tcn_dilation2": int(a3_f32.tcn_dilation2),
            "step_hidden_dim": a3_f32.step_hidden_dim,
            "emb_dim": a3_f32.emb_dim,
            "phi_hidden_dim": a3_f32.phi_hidden_dim,
            "max_history_pairs": a3_f32.max_history_pairs,
            "log_lengthscale": a3_f32.log_lengthscale,
            "kernel_weight": a3_f32.kernel_weight,
            "temperature": a3_f32.temperature,
            "prior_strength": a3_f32.prior_strength,
            "local_prior_decay": a3_f32.local_prior_decay,
        },
        "trajectory_extraction_case": trajectory_extraction_case,
        "shots": shot_catalog,
        "a3_cases": a3_cases,
        "actor_scenarios": scenarios,
    }
    if include_binary_b64:
        out["actor_bin_b64"] = base64.b64encode(actor_bytes).decode("ascii")
        out["a3_bin_b64"] = base64.b64encode(a3_bytes).decode("ascii")
    return out


# ---------------------------------------------------------------------------
# FVS1 Binary Codec (`fv.bin`: Stackelberg Follower Value Surface V^{pi*})
# ---------------------------------------------------------------------------


def encode_follower_value_bin(
    artifact: FollowerValueSurfaceArtifact,
    *,
    signing_seed: bytes | None = None,
) -> bytes:
    """Serialize `FollowerValueSurfaceArtifact` into zero-trust little-endian `FVS1` binary (~20.5 KiB)."""
    d = int(artifact.input_dim)
    h = int(artifact.hidden_dim)
    hd = int(artifact.history_dim)
    if d != FOLLOWER_VALUE_BASE_FEAT_DIM + hd:
        raise ValueError(f"FVS1 input_dim mismatch: {d} != {FOLLOWER_VALUE_BASE_FEAT_DIM} + {hd}")
    if not (8 <= h <= 256) or not (0 <= hd <= 64):
        raise ValueError(f"FVS1 dims out of bounds: hidden={h}, history={hd}")

    chunks = [
        FV_META_STRUCT.pack(d, h, hd),
        _pack_f32(artifact.fc1_weight, (h, d), "fc1_weight"),
        _pack_f32(artifact.fc1_bias, (h,), "fc1_bias"),
        _pack_f32(artifact.ln1_weight, (h,), "ln1_weight"),
        _pack_f32(artifact.ln1_bias, (h,), "ln1_bias"),
        _pack_f32(artifact.fc2_weight, (h, h), "fc2_weight"),
        _pack_f32(artifact.fc2_bias, (h,), "fc2_bias"),
        _pack_f32(artifact.ln2_weight, (h,), "ln2_weight"),
        _pack_f32(artifact.ln2_bias, (h,), "ln2_bias"),
        _pack_f32(artifact.head_weight, (4, h), "head_weight"),
        _pack_f32(artifact.head_bias, (4,), "head_bias"),
    ]
    payload = b"".join(chunks)
    if HEADER_SIZE + len(payload) + ED25519_SIGNATURE_BYTES > MAX_FV_BIN_BYTES:
        raise ValueError("FVS1 binary exceeds ESP32 size budget")
    return _wrap_envelope(magic=FV_BIN_MAGIC, flags=0, payload=payload, signing_seed=signing_seed)


def decode_follower_value_bin(
    raw: bytes | bytearray | memoryview,
    *,
    public_key: bytes | None = None,
    require_signature: bool = False,
) -> FollowerValueSurfaceArtifact:
    """Parse and verify an `FVS1` binary artifact into a validated `FollowerValueSurfaceArtifact`."""
    flags, payload = _unwrap_envelope(
        raw,
        expected_magic=FV_BIN_MAGIC,
        max_bytes=MAX_FV_BIN_BYTES,
        public_key=public_key,
        require_signature=require_signature,
    )
    if flags & ~FLAG_SIGNED:
        raise ValueError(f"unsupported FVS1 flags: 0x{flags:x}")
    if len(payload) < FV_META_STRUCT.size:
        raise ValueError("FVS1 payload shorter than metadata header")
    d, h, hd = FV_META_STRUCT.unpack_from(payload, 0)
    if int(d) != FOLLOWER_VALUE_BASE_FEAT_DIM + int(hd):
        raise ValueError(f"FVS1 input_dim mismatch: {d} vs history_dim {hd}")
    if not (8 <= int(h) <= 256) or not (0 <= int(hd) <= 64):
        raise ValueError(f"FVS1 dims out of bounds: ({d}, {h}, {hd})")

    offset = FV_META_STRUCT.size
    fc1_w, offset = _unpack_f32(payload, offset, (int(h), int(d)), "fc1_weight")
    fc1_b, offset = _unpack_f32(payload, offset, (int(h),), "fc1_bias")
    ln1_w, offset = _unpack_f32(payload, offset, (int(h),), "ln1_weight")
    ln1_b, offset = _unpack_f32(payload, offset, (int(h),), "ln1_bias")
    fc2_w, offset = _unpack_f32(payload, offset, (int(h), int(h)), "fc2_weight")
    fc2_b, offset = _unpack_f32(payload, offset, (int(h),), "fc2_bias")
    ln2_w, offset = _unpack_f32(payload, offset, (int(h),), "ln2_weight")
    ln2_b, offset = _unpack_f32(payload, offset, (int(h),), "ln2_bias")
    head_w, offset = _unpack_f32(payload, offset, (4, int(h)), "head_weight")
    head_b, offset = _unpack_f32(payload, offset, (4,), "head_bias")
    if offset != len(payload):
        raise ValueError("FVS1 payload has trailing unread bytes")

    return FollowerValueSurfaceArtifact(
        input_dim=int(d),
        hidden_dim=int(h),
        history_dim=int(hd),
        fc1_weight=fc1_w,
        fc1_bias=fc1_b,
        ln1_weight=ln1_w,
        ln1_bias=ln1_b,
        fc2_weight=fc2_w,
        fc2_bias=fc2_b,
        ln2_weight=ln2_w,
        ln2_bias=ln2_b,
        head_weight=head_w,
        head_bias=head_b,
        metadata={"decoded_from": "FVS1"},
    )


def build_esp32_stackelberg_outer_golden_fixture(
    follower_value: FollowerValueSurfaceArtifact,
    *,
    signing_seed: bytes | None = None,
) -> dict[str, Any]:
    """Generate deterministic Python-vs-C++ bit-parity vectors for `FVS1`, Kalman filter, and Candidate A BO."""
    fv_bytes = encode_follower_value_bin(follower_value, signing_seed=signing_seed)
    fv_f32 = decode_follower_value_bin(
        fv_bytes,
        public_key=(public_key_from_seed(signing_seed) if signing_seed is not None else None),
        require_signature=(signing_seed is not None),
    )

    # 1. FVS1 point + 5-point Gauss-Hermite expectation checks across canonical styles.
    fv_cases = []
    for name, style, lg, std_lg, dose in (
        ("classic_nominal", BrewStylePrior.classic_9bar(), -0.40, 0.22, 18.0),
        ("soup_coarse", BrewStylePrior.soup(), 1.15, 0.30, 17.5),
        ("open_adaptive_choked", BrewStylePrior.open_adaptive(), -1.10, 0.18, 19.0),
    ):
        pt = fv_f32.predict(log_g0=lg, dose_g=dose, style_prior=style)
        gh = fv_f32.expected_value_under_gaussian_log_g0(
            mean_log_g0=lg, std_log_g0=std_lg, dose_g=dose, style_prior=style
        )
        fv_cases.append(
            {
                "name": name,
                "style_prior": style.to_dict(),
                "log_g0": lg,
                "std_log_g0": std_lg,
                "dose_g": dose,
                "point": {
                    "expected_reward": pt.expected_reward,
                    "reward_std": pt.reward_std,
                    "timeout_prob": pt.timeout_prob,
                    "expected_duration_s": pt.expected_duration_s,
                },
                "gauss_hermite": {
                    "expected_reward": gh.expected_reward,
                    "reward_std": gh.reward_std,
                    "timeout_prob": gh.timeout_prob,
                    "expected_duration_s": gh.expected_duration_s,
                },
            }
        )

    # 2. Candidate A end-to-end 2D BO parity scenarios (Shot 1 probe, multi-shot + prep outlier + aging drift).
    t0 = 1_700_000_000.0
    scenarios = []
    # Scenario A: Shot 1 choked on SOUP -> should jump coarser immediately!
    pts_a = [
        StackelbergShotPoint(0.0, 18.0, 54.0, t0, True, -0.30),
    ]
    cfg_a = StackelbergStepConfig(
        grind_min=-12.0,
        grind_max=12.0,
        grind_resolution=0.5,
        dose_min_g=16.0,
        dose_max_g=20.0,
        dose_resolution_g=0.1,
        step_direction=GrinderStepDirection.HIGHER_IS_COARSER,
        max_grind_step_uncalibrated=4.0,
        max_grind_step_calibrated=8.0,
    )
    res_a = run_stackelberg_2d_bo_step(
        points=pts_a,
        comparisons=(),
        anchor_index=0,
        config=cfg_a,
        style_prior=BrewStylePrior.soup(),
        follower_value=fv_f32,
        grinder_prior=GrinderHydraulicsPrior(),
        kalman_config=KalmanHydraulicsConfig(reference_dose_g=18.0),
        query_timestamp_s=t0 + 60.0,
    )
    scenarios.append(
        {
            "name": "soup_shot1_choked_probe",
            "style_prior": BrewStylePrior.soup().to_dict(),
            "higher_is_coarser": True,
            "anchor_index": 0,
            "query_timestamp_s": t0 + 60.0,
            "config": {
                "grind_min": cfg_a.grind_min,
                "grind_max": cfg_a.grind_max,
                "grind_resolution": cfg_a.grind_resolution,
                "dose_min_g": cfg_a.dose_min_g,
                "dose_max_g": cfg_a.dose_max_g,
                "dose_resolution_g": cfg_a.dose_resolution_g,
                "max_grind_step_uncalibrated": cfg_a.max_grind_step_uncalibrated,
                "max_grind_step_calibrated": cfg_a.max_grind_step_calibrated,
            },
            "points": [
                {
                    "grind_step": p.grind_step,
                    "dose_g": p.dose_g,
                    "target_yield_g": p.target_yield_g,
                    "timestamp_s": p.timestamp_s,
                    "has_observed_log_g0": p.has_observed_log_g0,
                    "observed_log_g0": p.observed_log_g0,
                }
                for p in pts_a
            ],
            "comparisons": [],
            "expected": {
                "next_grind_step": res_a.next_grind_step,
                "next_dose_g": res_a.next_dose_g,
                "next_target_yield_g": res_a.next_target_yield_g,
                "kalman_theta0": res_a.kalman_theta0,
                "kalman_beta_g": res_a.kalman_beta_g,
                "kalman_beta_d": res_a.kalman_beta_d,
                "predicted_log_g0": res_a.predicted_log_g0,
                "prior_mean": res_a.prior_mean,
                "residual_mean": res_a.residual_mean,
                "prep_outlier_count": res_a.prep_outlier_count,
            },
        }
    )

    # Scenario B: Classic 9-bar multi-shot with local user taste override + channeling outlier + 3-day aging!
    pts_b = [
        StackelbergShotPoint(0.0, 18.0, 36.0, t0, True, -0.55),
        StackelbergShotPoint(-3.0, 18.0, 36.0, t0 + 600.0, True, -0.15),       # coarser (higher_is_finer!)
        StackelbergShotPoint(-3.0, 18.0, 36.0, t0 + 1200.0, True, 0.72),       # sudden +0.87 channeling outlier!
        StackelbergShotPoint(-4.5, 18.5, 36.0, t0 + 3.0 * 86400.0, True, 0.15),  # 3 days later + coarser!
    ]
    comps_b = [
        StackelbergComparison(1, 0, PreferenceLabel.NEW_BETTER),
        StackelbergComparison(2, 1, PreferenceLabel.ANCHOR_BETTER),
        StackelbergComparison(3, 1, PreferenceLabel.NEW_BETTER),
    ]
    cfg_b = StackelbergStepConfig(
        grind_min=-12.0,
        grind_max=12.0,
        grind_resolution=0.25,
        dose_min_g=16.5,
        dose_max_g=19.5,
        dose_resolution_g=0.1,
        step_direction=GrinderStepDirection.HIGHER_IS_FINER,
        max_grind_step_uncalibrated=4.0,
        max_grind_step_calibrated=8.0,
    )
    res_b = run_stackelberg_2d_bo_step(
        points=pts_b,
        comparisons=comps_b,
        anchor_index=3,
        config=cfg_b,
        style_prior=BrewStylePrior.classic_9bar(),
        follower_value=fv_f32,
        grinder_prior=GrinderHydraulicsPrior(),
        kalman_config=KalmanHydraulicsConfig(reference_dose_g=18.0),
        query_timestamp_s=t0 + 3.0 * 86400.0 + 300.0,
    )
    scenarios.append(
        {
            "name": "classic_multishot_outlier_aging_override",
            "style_prior": BrewStylePrior.classic_9bar().to_dict(),
            "higher_is_coarser": False,
            "anchor_index": 3,
            "query_timestamp_s": t0 + 3.0 * 86400.0 + 300.0,
            "config": {
                "grind_min": cfg_b.grind_min,
                "grind_max": cfg_b.grind_max,
                "grind_resolution": cfg_b.grind_resolution,
                "dose_min_g": cfg_b.dose_min_g,
                "dose_max_g": cfg_b.dose_max_g,
                "dose_resolution_g": cfg_b.dose_resolution_g,
                "max_grind_step_uncalibrated": cfg_b.max_grind_step_uncalibrated,
                "max_grind_step_calibrated": cfg_b.max_grind_step_calibrated,
            },
            "points": [
                {
                    "grind_step": p.grind_step,
                    "dose_g": p.dose_g,
                    "target_yield_g": p.target_yield_g,
                    "timestamp_s": p.timestamp_s,
                    "has_observed_log_g0": p.has_observed_log_g0,
                    "observed_log_g0": p.observed_log_g0,
                }
                for p in pts_b
            ],
            "comparisons": [
                {"new_idx": c.new_idx, "anchor_idx": c.anchor_idx, "label": c.label.value}
                for c in comps_b
            ],
            "expected": {
                "next_grind_step": res_b.next_grind_step,
                "next_dose_g": res_b.next_dose_g,
                "next_target_yield_g": res_b.next_target_yield_g,
                "kalman_theta0": res_b.kalman_theta0,
                "kalman_beta_g": res_b.kalman_beta_g,
                "kalman_beta_d": res_b.kalman_beta_d,
                "predicted_log_g0": res_b.predicted_log_g0,
                "prior_mean": res_b.prior_mean,
                "residual_mean": res_b.residual_mean,
                "prep_outlier_count": res_b.prep_outlier_count,
            },
        }
    )

    return {
        "format": "esp32_stackelberg_outer_golden_v1",
        "fv_bin_bytes": len(fv_bytes),
        "fv_meta": {
            "input_dim": fv_f32.input_dim,
            "hidden_dim": fv_f32.hidden_dim,
            "history_dim": fv_f32.history_dim,
        },
        "fv_cases": fv_cases,
        "scenarios": scenarios,
    }

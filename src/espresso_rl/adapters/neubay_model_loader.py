"""Zero-trust loader for NEUBAY Actor + H3 / A3 Sequence Preference Encoder artifacts (Adapter Layer).

Supports both compact binary (`ACT1` paired with `A3E1` or `H3R1`) and pickle-free JSON
artifacts, enforcing strict Actor↔Encoder type & embedding-dimension parity and falling
back atomically from optional user override paths to the verified models bundled inside
`espresso_rl/models/rl/`.
"""
from __future__ import annotations

import json
import logging
import struct
from dataclasses import dataclass
from pathlib import Path

from espresso_rl.domain.esp32_binary_codec import (
    A3_BIN_MAGIC,
    FV_BIN_MAGIC,
    H3_BIN_MAGIC,
    decode_actor_bin,
    decode_follower_value_bin,
    decode_h3_bin,
    decode_sequence_reward_bin,
)
from espresso_rl.domain.stackelberg_follower_value import FollowerValueSurfaceArtifact
from espresso_rl.domain.neubay_policy import (
    HISTORY_ENCODER_H3_V2,
    HISTORY_ENCODER_SEQUENCE_A3,
    NeubayActorArtifact,
)
from espresso_rl.domain.preference_reward import PreferenceRewardArtifact
from espresso_rl.domain.sequence_preference_reward import (
    SEQ_REWARD_ENSEMBLE_FORMAT,
    SEQ_REWARD_FORMAT,
    SEQ_REWARD_SUPPORTED_FORMATS,
    SequencePreferenceRewardArtifact,
    SequencePreferenceRewardEnsembleArtifact,
)

logger = logging.getLogger(__name__)

_BUNDLED_MODELS_DIR = Path(__file__).resolve().parent.parent / "models" / "rl"
BUNDLED_ACTOR_PATH = _BUNDLED_MODELS_DIR / "actor.bin"
BUNDLED_H3_PATH = _BUNDLED_MODELS_DIR / "h3.bin"
BUNDLED_FV_PATH = _BUNDLED_MODELS_DIR / "fv.bin"
MAX_MODEL_FILE_BYTES = 16 * 1024 * 1024  # 16 MiB defensive cap for JSON/bin files


@dataclass(frozen=True)
class LoadedNeubayModels:
    actor: NeubayActorArtifact
    h3: PreferenceRewardArtifact | None
    actor_bytes: int
    h3_bytes: int
    actor_source: str
    h3_source: str
    seq_encoder: SequencePreferenceRewardArtifact | None = None
    follower_value: FollowerValueSurfaceArtifact | None = None
    fv_bytes: int = 0
    fv_source: str = ""

    @property
    def encoder_emb_dim(self) -> int:
        if self.seq_encoder is not None:
            return self.seq_encoder.emb_dim
        if self.h3 is not None:
            return self.h3.emb_dim
        return 0


def _load_actor_file(path: Path) -> tuple[NeubayActorArtifact, int]:
    raw = path.read_bytes()
    if len(raw) == 0 or len(raw) > MAX_MODEL_FILE_BYTES:
        raise ValueError(f"actor model file size out of bounds: {len(raw)} bytes")
    if path.suffix.lower() == ".json":
        data = json.loads(raw.decode("utf-8"))
        return NeubayActorArtifact.from_dict(data), len(raw)
    return decode_actor_bin(raw), len(raw)


def _load_encoder_file(
    path: Path,
) -> tuple[PreferenceRewardArtifact | None, SequencePreferenceRewardArtifact | None, int]:
    raw = path.read_bytes()
    if len(raw) == 0 or len(raw) > MAX_MODEL_FILE_BYTES:
        raise ValueError(f"encoder model file size out of bounds: {len(raw)} bytes")
    if path.suffix.lower() == ".json":
        data = json.loads(raw.decode("utf-8"))
        fmt = data.get("format")
        if fmt == SEQ_REWARD_ENSEMBLE_FORMAT:
            return None, SequencePreferenceRewardEnsembleArtifact.from_dict(data).representative_member, len(raw)
        if fmt in SEQ_REWARD_SUPPORTED_FORMATS:
            return None, SequencePreferenceRewardArtifact.from_dict(data), len(raw)
        return PreferenceRewardArtifact.from_dict(data), None, len(raw)
    if len(raw) < 4:
        raise ValueError("encoder binary too short for magic header")
    (magic,) = struct.unpack_from("<I", raw, 0)
    if magic == A3_BIN_MAGIC:
        return None, decode_sequence_reward_bin(raw), len(raw)
    if magic == H3_BIN_MAGIC:
        return decode_h3_bin(raw), None, len(raw)
    raise ValueError(f"unsupported encoder binary magic: 0x{magic:08x}")


def _try_load_verified_pair(
    *,
    actor_label: str,
    actor_path: Path,
    encoder_label: str,
    encoder_path: Path,
) -> LoadedNeubayModels | None:
    if not actor_path.is_file():
        if actor_label == "override":
            logger.warning("Configured Live Assist actor override not found: %s", actor_path)
        return None
    if not encoder_path.is_file():
        if encoder_label == "override":
            logger.warning("Configured Live Assist encoder override not found: %s", encoder_path)
        return None

    try:
        actor, actor_bytes = _load_actor_file(actor_path)
    except Exception as exc:
        logger.warning("Rejected %s actor model %s: %s", actor_label, actor_path, exc)
        return None

    if not actor.dual_limit:
        logger.warning("Rejected %s actor %s: dual_limit=True is required for 4 Hz live control", actor_label, actor_path)
        return None

    try:
        h3_art, seq_art, enc_bytes = _load_encoder_file(encoder_path)
    except Exception as exc:
        logger.warning("Rejected %s encoder model %s: %s", encoder_label, encoder_path, exc)
        return None

    if actor.history_encoder_type == HISTORY_ENCODER_SEQUENCE_A3:
        if seq_art is None:
            logger.warning(
                "Rejected Live Assist pair: actor (%s) requires A3E1 sequence encoder, but %s is H3R1",
                actor_path.name,
                encoder_path.name,
            )
            return None
        if actor.h3_emb_dim != seq_art.emb_dim:
            logger.warning(
                "Rejected Live Assist pair: actor h3_emb_dim=%d != A3 emb_dim=%d",
                actor.h3_emb_dim,
                seq_art.emb_dim,
            )
            return None
        enc_kind = "A3E1"
        enc_emb = seq_art.emb_dim
    elif actor.history_encoder_type == HISTORY_ENCODER_H3_V2:
        if h3_art is None:
            logger.warning(
                "Rejected Live Assist pair: actor (%s) requires H3R1 encoder, but %s is A3E1",
                actor_path.name,
                encoder_path.name,
            )
            return None
        if actor.h3_emb_dim != h3_art.emb_dim:
            logger.warning(
                "Rejected Live Assist pair: actor h3_emb_dim=%d != H3 emb_dim=%d",
                actor.h3_emb_dim,
                h3_art.emb_dim,
            )
            return None
        enc_kind = "H3R1"
        enc_emb = h3_art.emb_dim
    else:
        logger.warning("Rejected Live Assist actor: unsupported history_encoder_type=%r", actor.history_encoder_type)
        return None

    actor_source = f"{actor_label}:{actor_path.name}"
    h3_source = f"{encoder_label}:{encoder_path.name}"
    logger.info(
        "Loaded verified Live Assist models: actor=%s (%.1f KB, mode=%s, enc=%s) encoder=%s (%.1f KB, %s, emb=%d)",
        actor_source,
        actor_bytes / 1024.0,
        actor.history_encoding_mode,
        actor.history_encoder_type,
        h3_source,
        enc_bytes / 1024.0,
        enc_kind,
        enc_emb,
    )
    return LoadedNeubayModels(
        actor=actor,
        h3=h3_art,
        seq_encoder=seq_art,
        actor_bytes=actor_bytes,
        h3_bytes=enc_bytes,
        actor_source=actor_source,
        h3_source=h3_source,
    )


def _load_follower_value_file(path: Path) -> tuple[FollowerValueSurfaceArtifact, int]:
    raw = path.read_bytes()
    if len(raw) == 0 or len(raw) > MAX_MODEL_FILE_BYTES:
        raise ValueError(f"follower value file size out of bounds: {len(raw)} bytes")
    if path.suffix.lower() == ".json":
        return FollowerValueSurfaceArtifact.from_dict(json.loads(raw.decode("utf-8"))), len(raw)
    if len(raw) < 4:
        raise ValueError("follower value binary too short for magic header")
    (magic,) = struct.unpack_from("<I", raw, 0)
    if magic != FV_BIN_MAGIC:
        raise ValueError(f"unsupported follower value binary magic: 0x{magic:08x}")
    return decode_follower_value_bin(raw), len(raw)


def load_verified_follower_value(
    *,
    fv_override_path: Path | str | None = None,
    bundled_fv_path: Path = BUNDLED_FV_PATH,
) -> tuple[FollowerValueSurfaceArtifact | None, int, str]:
    """Load and verify optional `FVS1` / JSON Follower Value Surface `V^{pi*}` with zero-trust fallback."""
    candidates: list[tuple[str, Path]] = []
    if fv_override_path is not None and str(fv_override_path).strip():
        candidates.append(("override", Path(fv_override_path)))
    candidates.append(("bundled", bundled_fv_path))
    for label, path in candidates:
        if not path.is_file():
            continue
        try:
            art, n_bytes = _load_follower_value_file(path)
            source = f"{label}:{path.name}"
            logger.info("Loaded verified Stackelberg follower value surface: %s (%.1f KB)", source, n_bytes / 1024.0)
            return art, n_bytes, source
        except Exception as exc:
            logger.warning("Rejected %s follower value artifact %s: %s", label, path, exc)
    return None, 0, ""


def load_verified_neubay_models(
    *,
    actor_override_path: Path | str | None = None,
    h3_override_path: Path | str | None = None,
    fv_override_path: Path | str | None = None,
    bundled_actor_path: Path = BUNDLED_ACTOR_PATH,
    bundled_h3_path: Path = BUNDLED_H3_PATH,
    bundled_fv_path: Path = BUNDLED_FV_PATH,
) -> LoadedNeubayModels | None:
    """Load and verify a compatible `(NeubayActorArtifact, A3E1 | H3R1)` pair + optional `FVS1` atomically.

    If explicit override paths are provided and form a valid matching pair (with each other
    or with the remaining bundled slot), that pair is returned; otherwise falls back
    atomically to `(bundled_actor_path, bundled_h3_path)`. Returns `None` if neither pair
    passes zero-trust verification so the runtime cleanly falls back to 2D Stackelberg BO.
    """
    has_actor_ov = actor_override_path is not None and bool(str(actor_override_path).strip())
    has_h3_ov = h3_override_path is not None and bool(str(h3_override_path).strip())

    candidate_pairs: list[tuple[str, Path, str, Path]] = []
    if has_actor_ov or has_h3_ov:
        candidate_pairs.append(
            (
                "override" if has_actor_ov else "bundled",
                Path(actor_override_path) if has_actor_ov else bundled_actor_path,
                "override" if has_h3_ov else "bundled",
                Path(h3_override_path) if has_h3_ov else bundled_h3_path,
            )
        )
    candidate_pairs.append(("bundled", bundled_actor_path, "bundled", bundled_h3_path))

    fv_art, fv_bytes, fv_source = load_verified_follower_value(
        fv_override_path=fv_override_path,
        bundled_fv_path=bundled_fv_path,
    )

    for a_lbl, a_path, e_lbl, e_path in candidate_pairs:
        loaded = _try_load_verified_pair(
            actor_label=a_lbl,
            actor_path=a_path,
            encoder_label=e_lbl,
            encoder_path=e_path,
        )
        if loaded is not None:
            return LoadedNeubayModels(
                actor=loaded.actor,
                h3=loaded.h3,
                seq_encoder=loaded.seq_encoder,
                actor_bytes=loaded.actor_bytes,
                h3_bytes=loaded.h3_bytes,
                actor_source=loaded.actor_source,
                h3_source=loaded.h3_source,
                follower_value=fv_art,
                fv_bytes=fv_bytes,
                fv_source=fv_source,
            )

    logger.warning("Live Assist models unavailable; 2D Stackelberg BO fallback active")
    return None

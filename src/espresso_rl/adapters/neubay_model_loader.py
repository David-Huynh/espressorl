"""Zero-trust loader for NEUBAY Actor + H3 Preference Encoder artifacts (Adapter Layer).

Supports both compact binary (`ACT1` / `H3R1`) and pickle-free JSON artifacts,
falling back from optional explicit user override paths to the verified models
bundled inside `espresso_rl/models/rl/`.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from espresso_rl.domain.esp32_binary_codec import decode_actor_bin, decode_h3_bin
from espresso_rl.domain.neubay_policy import NeubayActorArtifact
from espresso_rl.domain.preference_reward import PreferenceRewardArtifact

logger = logging.getLogger(__name__)

_BUNDLED_MODELS_DIR = Path(__file__).resolve().parent.parent / "models" / "rl"
BUNDLED_ACTOR_PATH = _BUNDLED_MODELS_DIR / "actor.bin"
BUNDLED_H3_PATH = _BUNDLED_MODELS_DIR / "h3.bin"
MAX_MODEL_FILE_BYTES = 16 * 1024 * 1024  # 16 MiB defensive cap for JSON/bin files


@dataclass(frozen=True)
class LoadedNeubayModels:
    actor: NeubayActorArtifact
    h3: PreferenceRewardArtifact
    actor_bytes: int
    h3_bytes: int
    actor_source: str
    h3_source: str


def _load_actor_file(path: Path) -> tuple[NeubayActorArtifact, int]:
    raw = path.read_bytes()
    if len(raw) == 0 or len(raw) > MAX_MODEL_FILE_BYTES:
        raise ValueError(f"actor model file size out of bounds: {len(raw)} bytes")
    if path.suffix.lower() == ".json":
        data = json.loads(raw.decode("utf-8"))
        return NeubayActorArtifact.from_dict(data), len(raw)
    return decode_actor_bin(raw), len(raw)


def _load_h3_file(path: Path) -> tuple[PreferenceRewardArtifact, int]:
    raw = path.read_bytes()
    if len(raw) == 0 or len(raw) > MAX_MODEL_FILE_BYTES:
        raise ValueError(f"h3 model file size out of bounds: {len(raw)} bytes")
    if path.suffix.lower() == ".json":
        data = json.loads(raw.decode("utf-8"))
        return PreferenceRewardArtifact.from_dict(data), len(raw)
    return decode_h3_bin(raw), len(raw)


def load_verified_neubay_models(
    *,
    actor_override_path: Path | str | None = None,
    h3_override_path: Path | str | None = None,
    bundled_actor_path: Path = BUNDLED_ACTOR_PATH,
    bundled_h3_path: Path = BUNDLED_H3_PATH,
) -> LoadedNeubayModels | None:
    """Load and verify a compatible `(NeubayActorArtifact, PreferenceRewardArtifact)` pair.

    Returns `None` if no valid compatible pair can be verified so the runtime cleanly
    falls back to 3D static-profile CPBO.
    """
    actor_candidates: list[tuple[str, Path]] = []
    if actor_override_path is not None and str(actor_override_path).strip():
        actor_candidates.append(("override", Path(actor_override_path)))
    actor_candidates.append(("bundled", bundled_actor_path))

    h3_candidates: list[tuple[str, Path]] = []
    if h3_override_path is not None and str(h3_override_path).strip():
        h3_candidates.append(("override", Path(h3_override_path)))
    h3_candidates.append(("bundled", bundled_h3_path))

    actor: NeubayActorArtifact | None = None
    actor_bytes = 0
    actor_source = ""
    for label, path in actor_candidates:
        if not path.is_file():
            if label == "override":
                logger.warning("Configured Live Assist actor override not found: %s", path)
            continue
        try:
            actor, actor_bytes = _load_actor_file(path)
            actor_source = f"{label}:{path.name}"
            break
        except Exception as exc:
            logger.warning("Rejected %s actor model %s: %s", label, path, exc)

    h3: PreferenceRewardArtifact | None = None
    h3_bytes = 0
    h3_source = ""
    for label, path in h3_candidates:
        if not path.is_file():
            if label == "override":
                logger.warning("Configured Live Assist H3 override not found: %s", path)
            continue
        try:
            h3, h3_bytes = _load_h3_file(path)
            h3_source = f"{label}:{path.name}"
            break
        except Exception as exc:
            logger.warning("Rejected %s H3 model %s: %s", label, path, exc)

    if actor is None or h3 is None:
        logger.warning("Live Assist models unavailable; 3D static-profile BO fallback active")
        return None

    if not actor.dual_limit:
        logger.warning("Rejected Live Assist actor: dual_limit=True is required for 4 Hz live control")
        return None

    if actor.h3_emb_dim != h3.emb_dim:
        logger.warning(
            "Rejected Live Assist pair: actor h3_emb_dim=%d != h3 emb_dim=%d",
            actor.h3_emb_dim,
            h3.emb_dim,
        )
        return None

    logger.info(
        "Loaded verified Live Assist models: actor=%s (%.1f KB, mode=%s) h3=%s (%.1f KB, emb=%d)",
        actor_source,
        actor_bytes / 1024.0,
        actor.history_encoding_mode,
        h3_source,
        h3_bytes / 1024.0,
        h3.emb_dim,
    )
    return LoadedNeubayModels(
        actor=actor,
        h3=h3,
        actor_bytes=actor_bytes,
        h3_bytes=h3_bytes,
        actor_source=actor_source,
        h3_source=h3_source,
    )

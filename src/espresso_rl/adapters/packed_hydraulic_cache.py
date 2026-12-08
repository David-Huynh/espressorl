from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from espresso_rl.domain.hydraulic_world_model import (
    DoseSource,
    HydraulicTrainingEpisode,
    WeightSource,
)
from espresso_rl.domain.models import (
    FIXED_CADENCE_SAMPLE_INTERVAL_MS,
    PROFILE_DTYPE,
    FixedCadenceShotSequence,
)
from espresso_rl.ports.hydraulic_world_model import HydraulicEpisodeSource

PACKED_CACHE_FORMAT = "espresso_rl_hydraulic_cache_v1"
PACKED_CACHE_SCHEMA_VERSION = 1

_WEIGHT_SOURCES = (
    WeightSource.SCALE,
    WeightSource.ESTIMATED,
    WeightSource.TERMINAL_ONLY,
    WeightSource.NONE,
)
_WEIGHT_SOURCE_TO_CODE = {ws: idx for idx, ws in enumerate(_WEIGHT_SOURCES)}

_DOSE_SOURCES = (
    DoseSource.STRUCTURED,
    DoseSource.INFERRED,
    DoseSource.UNKNOWN,
)
_DOSE_SOURCE_TO_CODE = {ds: idx for idx, ds in enumerate(_DOSE_SOURCES)}


@dataclass(frozen=True)
class PackedCacheBuildSummary:
    """Summary of a packed ragged hydraulic episode cache build."""

    cache_path: Path
    manifest_path: Path
    episode_count: int
    duplicates_dropped: int
    scale_episode_count: int
    total_steps: int
    npz_bytes: int
    npz_sha256: str
    source_counts: dict[str, int]


def manifest_path_for(cache_path: Path) -> Path:
    path = Path(cache_path)
    if path.suffix.lower() == ".npz":
        return path.with_suffix(".manifest.json")
    return Path(f"{path}.manifest.json")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _encode_vocab(values: Sequence[str]) -> tuple[list[str], np.ndarray]:
    vocab: list[str] = []
    index: dict[str, int] = {}
    out = np.empty(len(values), dtype=np.int32)
    for i, val in enumerate(values):
        code = index.get(val)
        if code is None:
            code = len(vocab)
            index[val] = code
            vocab.append(val)
        out[i] = code
    return vocab, out


def _dedupe_episodes(
    episodes: Sequence[HydraulicTrainingEpisode],
) -> tuple[list[HydraulicTrainingEpisode], int]:
    """Deterministically deduplicate by episode_id, keeping highest trust_weight."""
    by_id: dict[str, HydraulicTrainingEpisode] = {}
    dropped = 0
    for ep in episodes:
        existing = by_id.get(ep.episode_id)
        if existing is None:
            by_id[ep.episode_id] = ep
        else:
            dropped += 1
            if ep.trust_weight > existing.trust_weight:
                by_id[ep.episode_id] = ep
    ordered = [by_id[ep_id] for ep_id in sorted(by_id.keys())]
    return ordered, dropped


def build_packed_hydraulic_cache(
    episodes: Sequence[HydraulicTrainingEpisode],
    out_path: Path,
    *,
    compress: bool = False,
) -> PackedCacheBuildSummary:
    """Write validated canonical hydraulic episodes to a pickle-free ragged binary `.npz` + manifest.

    Uses contiguous `(sum_T, 9)` float32 and `(sum_T, 3)` uint8 arrays indexed by `offsets[N+1]`
    for O(1) zero-copy slicing and instant ML training startup, paired with a SHA-256 manifest.
    """
    if not episodes:
        raise ValueError("cannot build packed hydraulic cache from empty episode sequence")

    deduped, dropped = _dedupe_episodes(episodes)
    n = len(deduped)

    cache_path = Path(out_path)
    if cache_path.suffix.lower() != ".npz":
        cache_path = cache_path.with_suffix(".npz")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    m_path = manifest_path_for(cache_path)

    lengths = np.asarray([ep.step_count for ep in deduped], dtype=np.int64)
    offsets = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    total_steps = int(offsets[-1])

    float_channels = np.empty((total_steps, 9), dtype=np.float32)
    byte_channels = np.empty((total_steps, 3), dtype=np.uint8)

    has_est_flow = np.zeros(n, dtype=np.uint8)
    est_lengths = np.zeros(n, dtype=np.int64)
    for i, ep in enumerate(deduped):
        if ep.estimated_beverage_flow_g_s is not None:
            has_est_flow[i] = 1
            est_lengths[i] = ep.step_count
    est_offsets = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(est_lengths, out=est_offsets[1:])
    est_flow_values = np.empty(int(est_offsets[-1]), dtype=np.float32)

    weight_source_code = np.empty(n, dtype=np.uint8)
    dose_source_code = np.empty(n, dtype=np.uint8)
    dose_observed = np.empty(n, dtype=np.uint8)
    dose_in_g = np.full(n, np.nan, dtype=np.float64)
    terminal_yield_observed = np.empty(n, dtype=np.uint8)
    terminal_yield_g = np.full(n, np.nan, dtype=np.float64)
    grind_observed = np.empty(n, dtype=np.uint8)
    relative_grind_steps = np.full(n, np.nan, dtype=np.float64)
    trust_weight = np.empty(n, dtype=np.float64)

    episode_ids: list[str] = []
    source_adapters: list[str] = []
    group_keys: list[str] = []
    shot_end_states: list[str] = []
    source_counts: dict[str, int] = {}
    scale_count = 0

    for i, ep in enumerate(deduped):
        s0 = int(offsets[i])
        s1 = int(offsets[i + 1])
        seq = ep.sequence
        float_channels[s0:s1, 0] = seq.pressure_bar
        float_channels[s0:s1, 1] = seq.pressure_target_bar
        float_channels[s0:s1, 2] = seq.pump_flow_ml_s
        float_channels[s0:s1, 3] = seq.pump_flow_target_ml_s
        float_channels[s0:s1, 4] = seq.beverage_flow_g_s
        float_channels[s0:s1, 5] = seq.weight_g
        float_channels[s0:s1, 6] = seq.temperature_c
        float_channels[s0:s1, 7] = seq.temperature_target_c
        float_channels[s0:s1, 8] = ep.water_pumped_ml

        byte_channels[s0:s1, 0] = seq.pump_target_mode
        byte_channels[s0:s1, 1] = seq.valve_open
        byte_channels[s0:s1, 2] = ep.scale_observed_mask

        if ep.estimated_beverage_flow_g_s is not None:
            e0 = int(est_offsets[i])
            e1 = int(est_offsets[i + 1])
            est_flow_values[e0:e1] = ep.estimated_beverage_flow_g_s

        weight_source_code[i] = _WEIGHT_SOURCE_TO_CODE[ep.weight_source]
        dose_source_code[i] = _DOSE_SOURCE_TO_CODE[ep.dose_source]
        dose_observed[i] = 1 if ep.dose_observed else 0
        if ep.dose_in_g is not None:
            dose_in_g[i] = float(ep.dose_in_g)
        terminal_yield_observed[i] = 1 if ep.terminal_yield_observed else 0
        if ep.terminal_yield_g is not None:
            terminal_yield_g[i] = float(ep.terminal_yield_g)
        grind_observed[i] = 1 if ep.grind_observed else 0
        if ep.relative_grind_steps is not None:
            relative_grind_steps[i] = float(ep.relative_grind_steps)
        trust_weight[i] = float(ep.trust_weight)

        episode_ids.append(ep.episode_id)
        source_adapters.append(ep.source_adapter)
        group_keys.append(ep.context_group_key)
        shot_end_states.append(ep.shot_end_state)
        source_counts[ep.source_adapter] = source_counts.get(ep.source_adapter, 0) + 1
        if ep.has_scale_telemetry:
            scale_count += 1

    adapter_vocab, adapter_idx = _encode_vocab(source_adapters)
    group_vocab, group_idx = _encode_vocab(group_keys)
    end_state_vocab, end_state_idx = _encode_vocab(shot_end_states)

    save_fn = np.savez_compressed if compress else np.savez
    save_fn(
        cache_path,
        offsets=offsets,
        float_channels=float_channels,
        byte_channels=byte_channels,
        has_est_flow=has_est_flow,
        est_offsets=est_offsets,
        est_flow_values=est_flow_values,
        weight_source_code=weight_source_code,
        dose_source_code=dose_source_code,
        dose_observed=dose_observed,
        dose_in_g=dose_in_g,
        terminal_yield_observed=terminal_yield_observed,
        terminal_yield_g=terminal_yield_g,
        grind_observed=grind_observed,
        relative_grind_steps=relative_grind_steps,
        trust_weight=trust_weight,
        source_adapter_idx=adapter_idx,
        group_key_idx=group_idx,
        shot_end_state_idx=end_state_idx,
    )

    npz_sha256 = _sha256_file(cache_path)
    npz_bytes = int(cache_path.stat().st_size)

    manifest: dict[str, Any] = {
        "format": PACKED_CACHE_FORMAT,
        "schema_version": PACKED_CACHE_SCHEMA_VERSION,
        "sample_interval_ms": FIXED_CADENCE_SAMPLE_INTERVAL_MS,
        "npz_filename": cache_path.name,
        "npz_bytes": npz_bytes,
        "npz_sha256": npz_sha256,
        "compressed": bool(compress),
        "episode_count": n,
        "duplicates_dropped": dropped,
        "scale_episode_count": scale_count,
        "total_steps": total_steps,
        "source_counts": source_counts,
        "source_adapter_vocab": adapter_vocab,
        "group_key_vocab": group_vocab,
        "shot_end_state_vocab": end_state_vocab,
        "episode_ids": episode_ids,
    }
    m_path.write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")

    return PackedCacheBuildSummary(
        cache_path=cache_path,
        manifest_path=m_path,
        episode_count=n,
        duplicates_dropped=dropped,
        scale_episode_count=scale_count,
        total_steps=total_steps,
        npz_bytes=npz_bytes,
        npz_sha256=npz_sha256,
        source_counts=source_counts,
    )


class PackedHydraulicCacheSource:
    """Zero-trust `HydraulicEpisodeSource` adapter reading a packed ragged `.npz` + manifest cache."""

    def __init__(
        self,
        cache_path: Path,
        *,
        verify_checksum: bool = True,
        trust_weight_override: float | None = None,
    ) -> None:
        self._cache_path = Path(cache_path)
        self._manifest_path = manifest_path_for(self._cache_path)
        self._verify_checksum = verify_checksum
        if trust_weight_override is not None:
            tw = float(trust_weight_override)
            if not math.isfinite(tw) or not (0.0 < tw <= 1.0):
                raise ValueError("trust_weight_override must be in (0.0, 1.0]")
            self._trust_weight_override: float | None = tw
        else:
            self._trust_weight_override = None

    def list_episodes(self) -> list[HydraulicTrainingEpisode]:
        if not self._cache_path.is_file():
            raise FileNotFoundError(f"packed hydraulic cache not found: {self._cache_path}")
        if not self._manifest_path.is_file():
            raise FileNotFoundError(f"packed hydraulic cache manifest not found: {self._manifest_path}")

        manifest = json.loads(self._manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("packed cache manifest must be a JSON object")
        if manifest.get("format") != PACKED_CACHE_FORMAT:
            raise ValueError(f"unsupported packed cache format: {manifest.get('format')!r}")
        if int(manifest.get("schema_version", -1)) != PACKED_CACHE_SCHEMA_VERSION:
            raise ValueError(f"unsupported packed cache schema_version: {manifest.get('schema_version')!r}")
        if int(manifest.get("sample_interval_ms", -1)) != FIXED_CADENCE_SAMPLE_INTERVAL_MS:
            raise ValueError("packed cache sample_interval_ms mismatch")

        expected_sha = str(manifest.get("npz_sha256") or "")
        if len(expected_sha) != 64:
            raise ValueError("packed cache manifest missing valid npz_sha256")
        if self._verify_checksum:
            actual_sha = _sha256_file(self._cache_path)
            if actual_sha != expected_sha:
                raise ValueError("packed hydraulic cache SHA-256 checksum mismatch (file corrupted or tampered)")

        n = int(manifest.get("episode_count", -1))
        total_steps = int(manifest.get("total_steps", -1))
        episode_ids = manifest.get("episode_ids")
        adapter_vocab = manifest.get("source_adapter_vocab")
        group_vocab = manifest.get("group_key_vocab")
        end_state_vocab = manifest.get("shot_end_state_vocab")
        if (
            n <= 0
            or total_steps < 2 * n
            or not isinstance(episode_ids, list)
            or len(episode_ids) != n
            or not isinstance(adapter_vocab, list)
            or not isinstance(group_vocab, list)
            or not isinstance(end_state_vocab, list)
        ):
            raise ValueError("packed cache manifest metadata is incomplete or inconsistent")

        with np.load(self._cache_path, allow_pickle=False) as data:
            required = {
                "offsets",
                "float_channels",
                "byte_channels",
                "has_est_flow",
                "est_offsets",
                "est_flow_values",
                "weight_source_code",
                "dose_source_code",
                "dose_observed",
                "dose_in_g",
                "terminal_yield_observed",
                "terminal_yield_g",
                "grind_observed",
                "relative_grind_steps",
                "trust_weight",
                "source_adapter_idx",
                "group_key_idx",
                "shot_end_state_idx",
            }
            missing = required - set(data.files)
            if missing:
                raise ValueError(f"packed cache missing required arrays: {sorted(missing)}")

            offsets = np.asarray(data["offsets"], dtype=np.int64)
            float_ch = np.asarray(data["float_channels"], dtype=PROFILE_DTYPE)
            byte_ch = np.asarray(data["byte_channels"], dtype=np.uint8)
            has_est = np.asarray(data["has_est_flow"], dtype=np.uint8)
            est_offsets = np.asarray(data["est_offsets"], dtype=np.int64)
            est_vals = np.asarray(data["est_flow_values"], dtype=PROFILE_DTYPE)
            ws_codes = np.asarray(data["weight_source_code"], dtype=np.uint8)
            ds_codes = np.asarray(data["dose_source_code"], dtype=np.uint8)
            dose_obs = np.asarray(data["dose_observed"], dtype=np.uint8)
            dose_vals = np.asarray(data["dose_in_g"], dtype=np.float64)
            ty_obs = np.asarray(data["terminal_yield_observed"], dtype=np.uint8)
            ty_vals = np.asarray(data["terminal_yield_g"], dtype=np.float64)
            grind_obs = np.asarray(data["grind_observed"], dtype=np.uint8)
            grind_vals = np.asarray(data["relative_grind_steps"], dtype=np.float64)
            trust_vals = np.asarray(data["trust_weight"], dtype=np.float64)
            adapter_idx = np.asarray(data["source_adapter_idx"], dtype=np.int32)
            group_idx = np.asarray(data["group_key_idx"], dtype=np.int32)
            end_state_idx = np.asarray(data["shot_end_state_idx"], dtype=np.int32)

        if offsets.shape != (n + 1,) or int(offsets[0]) != 0 or int(offsets[-1]) != total_steps:
            raise ValueError("packed cache offsets mismatch manifest episode_count/total_steps")
        if np.any(np.diff(offsets) < 2):
            raise ValueError("packed cache contains episode shorter than 2 steps")
        if float_ch.shape != (total_steps, 9) or byte_ch.shape != (total_steps, 3):
            raise ValueError("packed cache channel array shape mismatch")
        if not np.all(np.isfinite(float_ch)):
            raise ValueError("packed cache contains non-finite float telemetry")
        if est_offsets.shape != (n + 1,) or int(est_offsets[0]) != 0 or int(est_offsets[-1]) != len(est_vals):
            raise ValueError("packed cache estimated flow offsets mismatch")
        if len(est_vals) > 0 and not np.all(np.isfinite(est_vals)):
            raise ValueError("packed cache contains non-finite estimated flow values")
        if np.any(ws_codes >= len(_WEIGHT_SOURCES)) or np.any(ds_codes >= len(_DOSE_SOURCES)):
            raise ValueError("packed cache contains invalid enum codes")
        if (
            np.any(adapter_idx < 0)
            or np.any(adapter_idx >= len(adapter_vocab))
            or np.any(group_idx < 0)
            or np.any(group_idx >= len(group_vocab))
            or np.any(end_state_idx < 0)
            or np.any(end_state_idx >= len(end_state_vocab))
        ):
            raise ValueError("packed cache vocabulary index out of bounds")

        episodes: list[HydraulicTrainingEpisode] = []
        for i in range(n):
            s0 = int(offsets[i])
            s1 = int(offsets[i + 1])
            f_slice = float_ch[s0:s1]
            b_slice = byte_ch[s0:s1]

            seq = FixedCadenceShotSequence(
                sample_interval_ms=FIXED_CADENCE_SAMPLE_INTERVAL_MS,
                pressure_bar=f_slice[:, 0],
                pressure_target_bar=f_slice[:, 1],
                pump_flow_ml_s=f_slice[:, 2],
                pump_flow_target_ml_s=f_slice[:, 3],
                beverage_flow_g_s=f_slice[:, 4],
                weight_g=f_slice[:, 5],
                temperature_c=f_slice[:, 6],
                temperature_target_c=f_slice[:, 7],
                pump_target_mode=b_slice[:, 0],
                valve_open=b_slice[:, 1],
            )
            est_arr: np.ndarray | None = None
            if int(has_est[i]) == 1:
                est_arr = est_vals[int(est_offsets[i]) : int(est_offsets[i + 1])]

            d_val = float(dose_vals[i])
            ty_val = float(ty_vals[i])
            g_val = float(grind_vals[i])
            tw = self._trust_weight_override if self._trust_weight_override is not None else float(trust_vals[i])

            episodes.append(
                HydraulicTrainingEpisode(
                    episode_id=str(episode_ids[i]),
                    source_adapter=str(adapter_vocab[int(adapter_idx[i])]),
                    sequence=seq,
                    water_pumped_ml=f_slice[:, 8],
                    scale_observed_mask=b_slice[:, 2],
                    weight_source=_WEIGHT_SOURCES[int(ws_codes[i])],
                    estimated_beverage_flow_g_s=est_arr,
                    dose_in_g=None if math.isnan(d_val) else d_val,
                    dose_observed=bool(int(dose_obs[i]) == 1),
                    dose_source=_DOSE_SOURCES[int(ds_codes[i])],
                    terminal_yield_g=None if math.isnan(ty_val) else ty_val,
                    terminal_yield_observed=bool(int(ty_obs[i]) == 1),
                    shot_end_state=str(end_state_vocab[int(end_state_idx[i])]),
                    relative_grind_steps=None if math.isnan(g_val) else g_val,
                    grind_observed=bool(int(grind_obs[i]) == 1),
                    trust_weight=tw,
                    context_group_key=str(group_vocab[int(group_idx[i])]),
                )
            )
        return episodes


# Static protocol conformance check helper for tests.
def _as_source(src: PackedHydraulicCacheSource) -> HydraulicEpisodeSource:
    return src

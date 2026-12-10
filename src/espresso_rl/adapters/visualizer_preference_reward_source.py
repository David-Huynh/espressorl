from __future__ import annotations

import hashlib
import json
import logging
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from espresso_rl.adapters.visualizer_shot_export import parse_visualizer_export_payload
from espresso_rl.domain.per_user_jnd import (
    PerUserJndConfig,
    PerUserJndResult,
    RatedShotObservation,
    derive_per_user_jnd_pairs,
)
from espresso_rl.domain.preference_reward import (
    REWARD_FEATURE_DIM,
    BeanPreferencePair,
    PreferenceRewardArtifact,
    PreferenceRewardEvalMetrics,
    RatedPreferenceShot,
    RewardShotFeatures,
    extract_reward_features_22d,
    parse_roast_level_code,
)
from espresso_rl.ports.preference_reward import (
    PreferenceRewardSource,
    PreferenceRewardStore,
)

logger = logging.getLogger(__name__)


def _parse_timestamp_seconds(payload: Mapping[str, Any]) -> int:
    clock = payload.get("clock")
    if isinstance(clock, (int, float)) and not isinstance(clock, bool) and math.isfinite(clock) and clock > 0:
        return int(clock)
    start_time = payload.get("start_time")
    if isinstance(start_time, str) and start_time.strip():
        text = start_time.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            return max(0, int(datetime.fromisoformat(text).timestamp()))
        except ValueError:
            return 0
    return 0


def _extract_user_id(payload: Mapping[str, Any]) -> str:
    for key in ("user_id", "user_guid", "user_name"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return f"vis_{val.strip()}"
    return ""


def _extract_bean_key(payload: Mapping[str, Any]) -> str:
    brand = str(payload.get("bean_brand") or "").strip().lower()
    bean_type = str(payload.get("bean_type") or "").strip().lower()
    if not brand and not bean_type:
        return ""
    return f"{brand}|{bean_type}"


def _extract_rating(payload: Mapping[str, Any]) -> float | None:
    raw = payload.get("espresso_enjoyment")
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val) or not (0.0 < val <= 100.0):
        return None
    return val

PACKED_PREF_CACHE_FORMAT = "espresso_rl_rated_preference_cache_v1"
PACKED_PREF_CACHE_SCHEMA_VERSION = 1
PACKED_PREF_CACHE_SUPPORTED_SCHEMA_VERSIONS = (1, 2)

_LABEL_STR_TO_INT = {
    "new_better": 1,
    "anchor_better": -1,
    "tie": 0,
}


def pref_manifest_path_for(cache_path: Path) -> Path:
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
    idx_map: dict[str, int] = {}
    out = np.empty(len(values), dtype=np.int32)
    for i, val in enumerate(values):
        code = idx_map.get(val)
        if code is None:
            code = len(vocab)
            idx_map[val] = code
            vocab.append(val)
        out[i] = code
    return vocab, out


class VisualizerPreferenceRewardSource:
    """Adapter implementing `PreferenceRewardSource` over Visualizer rated shot JSON/JSONL files."""

    def __init__(
        self,
        paths: Sequence[Path],
        *,
        jnd_config: PerUserJndConfig | None = None,
        espresso_only: bool = True,
    ) -> None:
        self._paths = [Path(p) for p in paths]
        self._jnd_config = jnd_config or PerUserJndConfig()
        self._espresso_only = espresso_only
        self._loaded: bool = False
        self._shots: list[RatedPreferenceShot] = []
        self._pairs: list[BeanPreferencePair] = []
        self.last_jnd_result: PerUserJndResult | None = None
        self.total_files_scanned: int = 0
        self.rejected_count: int = 0

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        self._shots = []
        self._pairs = []
        self.total_files_scanned = 0
        self.rejected_count = 0

        files: list[Path] = []
        for path in self._paths:
            if path.is_dir():
                files.extend(sorted(path.rglob("*.json")))
                files.extend(sorted(path.rglob("*.jsonl")))
            elif path.is_file():
                files.append(path)

        observations: list[RatedShotObservation] = []
        shots_by_id: dict[str, RatedPreferenceShot] = {}
        obs_by_id: dict[str, RatedShotObservation] = {}

        for file_path in files:
            raw_items: list[Any] = []
            if file_path.suffix.lower() == ".jsonl":
                try:
                    lines = file_path.read_text(encoding="utf-8").splitlines()
                except OSError:
                    self.rejected_count += 1
                    continue
                for line in lines:
                    text = line.strip()
                    if not text:
                        continue
                    try:
                        raw_items.append(json.loads(text))
                    except json.JSONDecodeError:
                        self.rejected_count += 1
            else:
                try:
                    parsed = json.loads(file_path.read_text(encoding="utf-8"))
                    raw_items = parsed if isinstance(parsed, list) else [parsed]
                except (OSError, json.JSONDecodeError):
                    self.rejected_count += 1
                    continue

            for item in raw_items:
                self.total_files_scanned += 1
                if not isinstance(item, Mapping):
                    self.rejected_count += 1
                    continue
                rating = _extract_rating(item)
                user_id = _extract_user_id(item)
                bean_key = _extract_bean_key(item)
                if rating is None or not user_id or not bean_key:
                    self.rejected_count += 1
                    continue

                try:
                    ep = parse_visualizer_export_payload(
                        item,
                        trust_weight=self._jnd_config.base_trust_weight,
                        espresso_only=self._espresso_only,
                    )
                except ValueError as exc:
                    self.rejected_count += 1
                    logger.debug("Skipping Visualizer rated shot in %s: %s", file_path, exc)
                    continue

                if not ep.has_scale_telemetry or not ep.dose_observed or ep.dose_in_g is None:
                    self.rejected_count += 1
                    continue
                if ep.episode_id in shots_by_id:
                    continue

                seq = ep.sequence
                elapsed_s = np.arange(seq.step_count, dtype=np.float64) * ep.dt_s
                roast_code = parse_roast_level_code(item.get("roast_level"))
                try:
                    feat22 = extract_reward_features_22d(
                        elapsed_s=elapsed_s,
                        pressure_bar=seq.pressure_bar,
                        pressure_target_bar=seq.pressure_target_bar,
                        beverage_flow_gs=seq.beverage_flow_g_s,
                        weight_g=seq.weight_g,
                        temperature_c=seq.temperature_c,
                        valve_open=seq.valve_open,
                        dose_g=ep.dose_in_g,
                        beverage_out_g=ep.terminal_yield_g,
                        shot_time_s=float(elapsed_s[-1]),
                        roast_level_code=roast_code,
                    )
                except ValueError:
                    self.rejected_count += 1
                    continue

                ts = _parse_timestamp_seconds(item)
                profile_title = str(item.get("profile_title") or "unknown").strip() or "unknown"
                shots_by_id[ep.episode_id] = RatedPreferenceShot(
                    shot_id=ep.episode_id,
                    user_id=user_id,
                    bean_session_key=bean_key,
                    timestamp=ts,
                    features=feat22,
                    trust_weight=self._jnd_config.base_trust_weight,
                    excluded=False,
                )
                obs = RatedShotObservation(
                    shot_id=ep.episode_id,
                    user_id=user_id,
                    bean_key=bean_key,
                    profile_key=profile_title,
                    timestamp=ts,
                    rating=rating,
                )
                observations.append(obs)
                obs_by_id[ep.episode_id] = obs

        jnd_res = derive_per_user_jnd_pairs(observations, self._jnd_config)
        self.last_jnd_result = jnd_res
        self._shots = [shots_by_id[sid] for sid in sorted(shots_by_id.keys())]
        self._pairs = [
            BeanPreferencePair(
                pair_id=p.comparison_id,
                user_id=p.user_id,
                bean_session_key=p.bean_key,
                new_shot_id=p.new_shot_id,
                anchor_shot_id=p.anchor_shot_id,
                label=_LABEL_STR_TO_INT[p.label],
                z_margin=p.z_score,
                timestamp=obs_by_id[p.new_shot_id].timestamp,
                trust_weight=p.trust_weight,
            )
            for p in jnd_res.pairs
            if p.new_shot_id in obs_by_id and p.anchor_shot_id in obs_by_id
        ]

    def load_rated_shots(self) -> list[RatedPreferenceShot]:
        self._ensure_loaded()
        return list(self._shots)

    def load_preference_pairs(self) -> list[BeanPreferencePair]:
        self._ensure_loaded()
        return list(self._pairs)


@dataclass(frozen=True)
class PackedPreferenceCacheSummary:
    cache_path: Path
    manifest_path: Path
    shot_count: int
    pair_count: int
    decisive_pair_count: int
    user_count: int
    npz_bytes: int
    npz_sha256: str


def build_packed_preference_cache(
    shots: Sequence[RatedPreferenceShot],
    pairs: Sequence[BeanPreferencePair],
    out_path: Path,
) -> PackedPreferenceCacheSummary:
    """Serialize validated 22D rated shots & pairs into a pickle-free SHA-256 `.npz` cache."""
    if not shots or not pairs:
        raise ValueError("shots and pairs must both be non-empty")

    by_id: dict[str, RatedPreferenceShot] = {}
    for s in shots:
        if s.excluded:
            continue
        existing = by_id.get(s.shot_id)
        if existing is None or s.trust_weight > existing.trust_weight:
            by_id[s.shot_id] = s
    ordered_ids = sorted(by_id.keys())
    id_to_idx = {sid: i for i, sid in enumerate(ordered_ids)}
    ordered_shots = [by_id[sid] for sid in ordered_ids]

    dedup_pairs: dict[str, BeanPreferencePair] = {}
    for p in pairs:
        if p.new_shot_id not in id_to_idx or p.anchor_shot_id not in id_to_idx:
            continue
        ep = dedup_pairs.get(p.pair_id)
        if ep is None or p.trust_weight > ep.trust_weight:
            dedup_pairs[p.pair_id] = p
    ordered_pairs = [dedup_pairs[pid] for pid in sorted(dedup_pairs.keys())]
    if not ordered_pairs:
        raise ValueError("no valid preference pairs reference available shots")

    cache_path = Path(out_path)
    if cache_path.suffix.lower() != ".npz":
        cache_path = cache_path.with_suffix(".npz")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    m_path = pref_manifest_path_for(cache_path)

    features = np.stack([s.features.as_array() for s in ordered_shots], axis=0).astype(np.float32)
    shot_ts = np.asarray([s.timestamp for s in ordered_shots], dtype=np.int64)
    shot_trust = np.asarray([s.trust_weight for s in ordered_shots], dtype=np.float64)

    user_vocab, shot_user_idx = _encode_vocab([s.user_id for s in ordered_shots])
    user_map = {u: i for i, u in enumerate(user_vocab)}
    for p in ordered_pairs:
        if p.user_id not in user_map:
            user_map[p.user_id] = len(user_vocab)
            user_vocab.append(p.user_id)

    bean_vocab, shot_bean_idx = _encode_vocab([s.bean_session_key for s in ordered_shots])
    bean_map = {b: i for i, b in enumerate(bean_vocab)}
    for p in ordered_pairs:
        if p.bean_session_key not in bean_map:
            bean_map[p.bean_session_key] = len(bean_vocab)
            bean_vocab.append(p.bean_session_key)

    pair_new_idx = np.asarray([id_to_idx[p.new_shot_id] for p in ordered_pairs], dtype=np.int32)
    pair_anc_idx = np.asarray([id_to_idx[p.anchor_shot_id] for p in ordered_pairs], dtype=np.int32)
    pair_label = np.asarray([p.label for p in ordered_pairs], dtype=np.int8)
    pair_z = np.asarray([p.z_margin for p in ordered_pairs], dtype=np.float64)
    pair_ts = np.asarray([p.timestamp for p in ordered_pairs], dtype=np.int64)
    pair_trust = np.asarray([p.trust_weight for p in ordered_pairs], dtype=np.float64)
    pair_user_idx = np.asarray([user_map[p.user_id] for p in ordered_pairs], dtype=np.int32)
    pair_bean_idx = np.asarray([bean_map[p.bean_session_key] for p in ordered_pairs], dtype=np.int32)
    has_grind_meta = any(
        p.grind_observed or p.grind_changed or abs(p.delta_u_grind) > 0.0 or abs(p.delta_dose_g) > 0.0
        for p in ordered_pairs
    )
    schema_ver = 2 if has_grind_meta else PACKED_PREF_CACHE_SCHEMA_VERSION
    npz_payload: dict[str, np.ndarray] = {
        "features": features,
        "shot_ts": shot_ts,
        "shot_trust": shot_trust,
        "shot_user_idx": shot_user_idx,
        "shot_bean_idx": shot_bean_idx,
        "pair_new_idx": pair_new_idx,
        "pair_anc_idx": pair_anc_idx,
        "pair_label": pair_label,
        "pair_z": pair_z,
        "pair_ts": pair_ts,
        "pair_trust": pair_trust,
        "pair_user_idx": pair_user_idx,
        "pair_bean_idx": pair_bean_idx,
    }
    if has_grind_meta:
        npz_payload["pair_grind_obs"] = np.asarray([1 if p.grind_observed else 0 for p in ordered_pairs], dtype=np.uint8)
        npz_payload["pair_grind_changed"] = np.asarray(
            [1 if p.grind_changed else 0 for p in ordered_pairs], dtype=np.uint8
        )
        npz_payload["pair_delta_u_grind"] = np.asarray([p.delta_u_grind for p in ordered_pairs], dtype=np.float32)
        npz_payload["pair_delta_dose_g"] = np.asarray([p.delta_dose_g for p in ordered_pairs], dtype=np.float32)

    np.savez(cache_path, **npz_payload)

    sha = _sha256_file(cache_path)
    npz_bytes = int(cache_path.stat().st_size)
    decisive_count = int(np.sum(pair_label != 0))
    manifest: dict[str, Any] = {
        "format": PACKED_PREF_CACHE_FORMAT,
        "schema_version": schema_ver,
        "feature_dim": REWARD_FEATURE_DIM,
        "npz_filename": cache_path.name,
        "npz_bytes": npz_bytes,
        "npz_sha256": sha,
        "shot_count": len(ordered_shots),
        "pair_count": len(ordered_pairs),
        "decisive_pair_count": decisive_count,
        "user_vocab": user_vocab,
        "bean_vocab": bean_vocab,
        "shot_ids": ordered_ids,
        "pair_ids": [p.pair_id for p in ordered_pairs],
    }
    m_path.write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")

    return PackedPreferenceCacheSummary(
        cache_path=cache_path,
        manifest_path=m_path,
        shot_count=len(ordered_shots),
        pair_count=len(ordered_pairs),
        decisive_pair_count=decisive_count,
        user_count=len(set(p.user_id for p in ordered_pairs)),
        npz_bytes=npz_bytes,
        npz_sha256=sha,
    )


class PackedPreferenceRewardSource:
    """Zero-trust `PreferenceRewardSource` reading a packed SHA-256 `.npz` rated corpus cache."""

    def __init__(self, cache_path: Path, *, verify_checksum: bool = True) -> None:
        self._cache_path = Path(cache_path)
        self._manifest_path = pref_manifest_path_for(self._cache_path)
        self._verify_checksum = verify_checksum
        self._loaded = False
        self._shots: list[RatedPreferenceShot] = []
        self._pairs: list[BeanPreferencePair] = []

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        if not self._cache_path.is_file():
            raise FileNotFoundError(f"packed preference cache not found: {self._cache_path}")
        if not self._manifest_path.is_file():
            raise FileNotFoundError(f"packed preference manifest not found: {self._manifest_path}")

        manifest = json.loads(self._manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("packed preference manifest must be a JSON object")
        if manifest.get("format") != PACKED_PREF_CACHE_FORMAT:
            raise ValueError(f"unsupported packed preference cache format: {manifest.get('format')!r}")
        schema_version = int(manifest.get("schema_version", -1))
        if schema_version not in PACKED_PREF_CACHE_SUPPORTED_SCHEMA_VERSIONS:
            raise ValueError("packed preference cache schema_version mismatch")
        if int(manifest.get("feature_dim", -1)) != REWARD_FEATURE_DIM:
            raise ValueError("packed preference cache feature_dim mismatch")

        expected_sha = str(manifest.get("npz_sha256") or "")
        if len(expected_sha) != 64:
            raise ValueError("packed preference manifest missing valid npz_sha256")
        if self._verify_checksum and _sha256_file(self._cache_path) != expected_sha:
            raise ValueError("packed preference cache SHA-256 checksum mismatch (corrupted or tampered)")

        n_s = int(manifest.get("shot_count", -1))
        n_p = int(manifest.get("pair_count", -1))
        shot_ids = manifest.get("shot_ids")
        pair_ids = manifest.get("pair_ids")
        user_vocab = manifest.get("user_vocab")
        bean_vocab = manifest.get("bean_vocab")
        if (
            n_s <= 0
            or n_p <= 0
            or not isinstance(shot_ids, list)
            or len(shot_ids) != n_s
            or not isinstance(pair_ids, list)
            or len(pair_ids) != n_p
            or not isinstance(user_vocab, list)
            or not isinstance(bean_vocab, list)
        ):
            raise ValueError("packed preference manifest metadata is inconsistent")

        with np.load(self._cache_path, allow_pickle=False) as data:
            features = np.asarray(data["features"], dtype=np.float32)
            shot_ts = np.asarray(data["shot_ts"], dtype=np.int64)
            shot_trust = np.asarray(data["shot_trust"], dtype=np.float64)
            shot_user_idx = np.asarray(data["shot_user_idx"], dtype=np.int32)
            shot_bean_idx = np.asarray(data["shot_bean_idx"], dtype=np.int32)
            pair_new_idx = np.asarray(data["pair_new_idx"], dtype=np.int32)
            pair_anc_idx = np.asarray(data["pair_anc_idx"], dtype=np.int32)
            pair_label = np.asarray(data["pair_label"], dtype=np.int8)
            pair_z = np.asarray(data["pair_z"], dtype=np.float64)
            pair_ts = np.asarray(data["pair_ts"], dtype=np.int64)
            pair_trust = np.asarray(data["pair_trust"], dtype=np.float64)
            pair_user_idx = np.asarray(data["pair_user_idx"], dtype=np.int32)
            pair_bean_idx = np.asarray(data["pair_bean_idx"], dtype=np.int32)
            if "pair_grind_obs" in data.files:
                pair_grind_obs = np.asarray(data["pair_grind_obs"], dtype=np.uint8)
                pair_grind_changed = np.asarray(data["pair_grind_changed"], dtype=np.uint8)
                pair_delta_u_grind = np.asarray(data["pair_delta_u_grind"], dtype=np.float32)
                pair_delta_dose_g = np.asarray(data["pair_delta_dose_g"], dtype=np.float32)
            else:
                pair_grind_obs = np.zeros(n_p, dtype=np.uint8)
                pair_grind_changed = np.zeros(n_p, dtype=np.uint8)
                pair_delta_u_grind = np.zeros(n_p, dtype=np.float32)
                pair_delta_dose_g = np.zeros(n_p, dtype=np.float32)

        if features.shape != (n_s, REWARD_FEATURE_DIM) or not np.all(np.isfinite(features)):
            raise ValueError("packed preference cache features shape/finiteness invalid")
        if len(pair_new_idx) != n_p or np.any(pair_new_idx < 0) or np.any(pair_new_idx >= n_s):
            raise ValueError("packed preference cache pair_new_idx out of bounds")
        if len(pair_anc_idx) != n_p or np.any(pair_anc_idx < 0) or np.any(pair_anc_idx >= n_s):
            raise ValueError("packed preference cache pair_anc_idx out of bounds")
        if (
            len(pair_grind_obs) != n_p
            or len(pair_grind_changed) != n_p
            or len(pair_delta_u_grind) != n_p
            or len(pair_delta_dose_g) != n_p
        ):
            raise ValueError("packed preference cache grind metadata length mismatch")
        pair_delta_u_grind = np.where(np.isfinite(pair_delta_u_grind), pair_delta_u_grind, 0.0)
        pair_delta_dose_g = np.where(np.isfinite(pair_delta_dose_g), pair_delta_dose_g, 0.0)

        self._shots = [
            RatedPreferenceShot(
                shot_id=str(shot_ids[i]),
                user_id=str(user_vocab[int(shot_user_idx[i])]),
                bean_session_key=str(bean_vocab[int(shot_bean_idx[i])]),
                timestamp=int(shot_ts[i]),
                features=RewardShotFeatures(tuple(float(v) for v in features[i])),
                trust_weight=float(shot_trust[i]),
                excluded=False,
            )
            for i in range(n_s)
        ]
        self._pairs = [
            BeanPreferencePair(
                pair_id=str(pair_ids[i]),
                user_id=str(user_vocab[int(pair_user_idx[i])]),
                bean_session_key=str(bean_vocab[int(pair_bean_idx[i])]),
                new_shot_id=str(shot_ids[int(pair_new_idx[i])]),
                anchor_shot_id=str(shot_ids[int(pair_anc_idx[i])]),
                label=int(pair_label[i]),
                z_margin=float(pair_z[i]),
                timestamp=int(pair_ts[i]),
                trust_weight=float(pair_trust[i]),
                grind_observed=bool(pair_grind_obs[i]),
                grind_changed=bool(pair_grind_changed[i]),
                delta_u_grind=float(pair_delta_u_grind[i]),
                delta_dose_g=float(pair_delta_dose_g[i]),
            )
            for i in range(n_p)
        ]
        self._loaded = True

    def load_rated_shots(self) -> list[RatedPreferenceShot]:
        self._ensure_loaded()
        return list(self._shots)

    def load_preference_pairs(self) -> list[BeanPreferencePair]:
        self._ensure_loaded()
        return list(self._pairs)


class FilePreferenceRewardStore:
    """Adapter persisting pickle-free H3 preference reward artifacts and metrics as JSON."""

    def __init__(self, artifact_path: Path) -> None:
        self._artifact_path = Path(artifact_path)

    def save_artifact(
        self,
        artifact: PreferenceRewardArtifact,
        metrics: PreferenceRewardEvalMetrics,
    ) -> None:
        self._artifact_path.parent.mkdir(parents=True, exist_ok=True)
        self._artifact_path.write_text(
            json.dumps(artifact.to_dict(), indent=2),
            encoding="utf-8",
        )
        metrics_path = self._artifact_path.with_suffix(".metrics.json")
        metrics_path.write_text(
            json.dumps(metrics.to_dict(), indent=2),
            encoding="utf-8",
        )

    def load_artifact(self) -> PreferenceRewardArtifact | None:
        if not self._artifact_path.is_file():
            return None
        data = json.loads(self._artifact_path.read_text(encoding="utf-8"))
        return PreferenceRewardArtifact.from_dict(data)


def _check_protocols(
    src1: VisualizerPreferenceRewardSource,
    src2: PackedPreferenceRewardSource,
    store: FilePreferenceRewardStore,
) -> tuple[PreferenceRewardSource, PreferenceRewardSource, PreferenceRewardStore]:
    return src1, src2, store

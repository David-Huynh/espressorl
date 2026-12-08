"""Imagined Baseline Preview & Deadman-Fallback Profile Service (Hexagonal Application Layer).

Runs a fast deterministic CPU closed-loop rollout of the NEUBAY Actor across the off-board
Hydraulic World Model ensemble anchored to the bean's updated `H_bean` preference history and
equipped `BrewStylePrior`, then compresses the median predicted curve + `p10/p90` band into
a clean 4-6 phase `ImaginedBrewPreview` for `[RL] Adaptive Espresso` (`id = espressorl_adaptive`).

Also provides a pure-NumPy, zero-World-Model cold fallback preview builder for on-board-only setups.
"""
from __future__ import annotations

import numpy as np

from espresso_rl.domain.hydraulic_world_model import DoseSource, HydraulicTrainingEpisode, WeightSource
from espresso_rl.domain.models import FIXED_CADENCE_SAMPLE_INTERVAL_MS, FixedCadenceShotSequence
from espresso_rl.domain.neubay_policy import (
    ADAPTIVE_SYSTEM_PROFILE_ID,
    ADAPTIVE_SYSTEM_PROFILE_LABEL,
    HISTORY_ENCODING_DEEPSETS,
    STYLE_MODE_FLOW,
    BrewStylePrior,
    ImaginedBrewPreview,
    ImaginedPreviewPhase,
    NeubayActorArtifact,
    build_bean_taste_context,
    extract_history_pair_tensors,
    nominal_yield_for_dose,
    uses_history_set_encoder,
)
from espresso_rl.domain.preference_reward import BeanPreferenceHistory, PreferenceRewardArtifact
from espresso_rl.domain.profile import PUMP_TARGET_MODE_FLOW, PUMP_TARGET_MODE_PRESSURE
from espresso_rl.ports.neubay_policy import PreviewProfilePublisher


def build_cold_fallback_preview(
    *,
    style_prior: BrewStylePrior,
    dose_in_g: float = 18.0,
    target_yield_hint_g: float | None = None,
    temperature_c: float | None = None,
    profile_id: str = ADAPTIVE_SYSTEM_PROFILE_ID,
    label: str = ADAPTIVE_SYSTEM_PROFILE_LABEL,
) -> ImaginedBrewPreview:
    """Build a smooth deterministic cold fallback preview curve with zero World Model / PyTorch."""
    temp = float(temperature_c if temperature_c is not None else style_prior.default_temperature_c)
    expected_y = float(
        target_yield_hint_g
        if target_yield_hint_g is not None
        else style_prior.suggested_yield_g(dose_in_g, min_yield_g=15.0, max_yield_g=85.0)
    )
    is_flow = style_prior.primary_pump_mode == STYLE_MODE_FLOW
    if is_flow:
        q_soak = float(np.clip(2.5, style_prior.min_flow_ml_s, style_prior.max_flow_ml_s))
        q_brew = float(np.clip(min(5.2, 0.75 * style_prior.max_flow_ml_s), style_prior.min_flow_ml_s, style_prior.max_flow_ml_s))
        p_cap = float(np.clip(style_prior.max_pressure_bar, 0.5, 10.5))
        phases = (
            ImaginedPreviewPhase("Headspace Fill", "preinfusion", 3.0, PUMP_TARGET_MODE_FLOW, min(p_cap, 1.5), q_soak, temp),
            ImaginedPreviewPhase("Gentle Soak", "preinfusion", 3.0, PUMP_TARGET_MODE_FLOW, min(p_cap, 2.0), q_soak, temp),
            ImaginedPreviewPhase("Flow Brew", "brew", 14.0, PUMP_TARGET_MODE_FLOW, p_cap, q_brew, temp),
            ImaginedPreviewPhase("Finish", "brew", 15.0, PUMP_TARGET_MODE_FLOW, p_cap, q_brew, temp, stop_weight_g=expected_y),
        )
        dur = 24.0
        p50 = (0.8, 1.2, min(p_cap, 1.8), min(p_cap, 1.5))
    else:
        p_peak = float(np.clip(min(8.5, 0.85 * style_prior.max_pressure_bar), style_prior.min_pressure_bar, style_prior.max_pressure_bar))
        p_pre = float(np.clip(2.5, style_prior.min_pressure_bar, p_peak))
        p_dec = float(np.clip(0.75 * p_peak, style_prior.min_pressure_bar, p_peak))
        q_cap = float(np.clip(style_prior.max_flow_ml_s, 0.4, 8.0))
        phases = (
            ImaginedPreviewPhase("Pre-Wet", "preinfusion", 4.0, PUMP_TARGET_MODE_PRESSURE, p_pre, q_cap, temp),
            ImaginedPreviewPhase("Ramp", "brew", 6.0, PUMP_TARGET_MODE_PRESSURE, p_peak, q_cap, temp),
            ImaginedPreviewPhase("Hold", "brew", 10.0, PUMP_TARGET_MODE_PRESSURE, p_peak, q_cap, temp),
            ImaginedPreviewPhase("Decline", "brew", 20.0, PUMP_TARGET_MODE_PRESSURE, p_dec, q_cap, temp, stop_weight_g=expected_y),
        )
        dur = 30.0
        p50 = (p_pre, p_peak, p_peak, p_dec)
    return ImaginedBrewPreview(
        profile_id=profile_id,
        label=label,
        description="Predicted / Fallback Curve — Live RL adapts in real time.",
        temperature_c=temp,
        expected_yield_g=expected_y,
        expected_duration_s=dur,
        phases=phases,
        style_prior=style_prior,
        pressure_p10_bar=tuple(max(0.2, v - 0.8) for v in p50),
        pressure_p50_bar=p50,
        pressure_p90_bar=tuple(min(10.5, v + 0.8) for v in p50),
        ensemble_size_used=0,
    )


def _compress_trajectories_to_phases(
    *,
    p_curves: np.ndarray,      # (K, T)
    q_curves: np.ndarray,      # (K, T)
    mode_curves: np.ndarray,   # (K, T) float (1=flow, 0=pressure)
    lengths: np.ndarray,       # (K,) int step counts
    yields: np.ndarray,        # (K,) float final weights
    dt_s: float,
    temperature_c: float,
    style_prior: BrewStylePrior,
    min_yield_g: float,
    max_yield_g: float,
    phase_count: int = 5,
) -> tuple[tuple[ImaginedPreviewPhase, ...], float, float, tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    med_steps = int(max(8, round(float(np.median(lengths)))))
    max_t = p_curves.shape[1]
    med_steps = min(med_steps, max_t)

    p_slice = p_curves[:, :med_steps]
    q_slice = q_curves[:, :med_steps]
    m_slice = mode_curves[:, :med_steps]

    p10_all = np.percentile(p_slice, 10, axis=0)
    p50_all = np.percentile(p_slice, 50, axis=0)
    p90_all = np.percentile(p_slice, 90, axis=0)
    q50_all = np.percentile(q_slice, 50, axis=0)
    m_mean = np.mean(m_slice, axis=0)

    expected_yield = float(np.clip(float(np.median(yields)), min_yield_g, max_yield_g))
    expected_dur = float(med_steps * dt_s)

    n_ph = max(4, min(6, int(phase_count)))
    # Reserve first ~3.0 s (12 ticks) for preinfusion; split remaining brew duration evenly.
    pre_steps = min(max(4, int(round(3.0 / dt_s))), max(4, med_steps // 4))
    edges = [0, pre_steps]
    rem = med_steps - pre_steps
    n_brew = n_ph - 1
    for j in range(1, n_brew):
        edges.append(pre_steps + int(round(rem * j / n_brew)))
    edges.append(med_steps)

    phases: list[ImaginedPreviewPhase] = []
    brew_names = ("Ramp", "Extract", "Mid-Brew", "Decline", "Finish")
    for idx in range(len(edges) - 1):
        s_i, e_i = edges[idx], max(edges[idx] + 1, edges[idx + 1])
        seg_dur = max(1.0, (e_i - s_i) * dt_s)
        seg_p = float(np.clip(float(np.median(p50_all[s_i:e_i])), style_prior.min_pressure_bar, style_prior.max_pressure_bar))
        seg_q = float(np.clip(float(np.median(q50_all[s_i:e_i])), style_prior.min_flow_ml_s, style_prior.max_flow_ml_s))
        is_flow = (
            style_prior.primary_pump_mode == STYLE_MODE_FLOW
            or (style_prior.primary_pump_mode != PUMP_TARGET_MODE_PRESSURE and float(np.mean(m_mean[s_i:e_i])) >= 0.5)
        )
        mode_i = PUMP_TARGET_MODE_FLOW if is_flow else PUMP_TARGET_MODE_PRESSURE
        is_last = idx == len(edges) - 2
        if idx == 0:
            name, kind = "Pre-Infusion", "preinfusion"
        else:
            name = "Finish" if is_last else brew_names[min(idx - 1, len(brew_names) - 1)]
            kind = "brew"
        # Give the final phase generous fallback timeout headroom so deadman rides to stop_weight_g cleanly.
        dur_out = max(seg_dur + 8.0, 12.0) if is_last else seg_dur
        phases.append(
            ImaginedPreviewPhase(
                name=name,
                phase_kind=kind,
                duration_s=dur_out,
                pump_target_mode=mode_i,
                pressure_target_bar=seg_p,
                flow_target_ml_s=seg_q,
                temperature_c=temperature_c,
                stop_weight_g=expected_yield if is_last else None,
            )
        )

    # Downsample uncertainty band cleanly to 24 UI points.
    band_idx = np.linspace(0, med_steps - 1, num=min(24, med_steps), dtype=np.int64)
    return (
        tuple(phases),
        expected_yield,
        expected_dur,
        tuple(float(p10_all[i]) for i in band_idx),
        tuple(float(p50_all[i]) for i in band_idx),
        tuple(float(p90_all[i]) for i in band_idx),
    )


class ImaginedProfileService:
    """Application service generating post-shot predicted / deadman-fallback profiles across K world models."""

    def __init__(
        self,
        *,
        actor: NeubayActorArtifact,
        reward_artifact: PreferenceRewardArtifact,
        world_model: object | None = None,
        publisher: PreviewProfilePublisher | None = None,
        preview_ensemble_members: int = 16,
    ) -> None:
        self._actor = actor
        self._reward = reward_artifact
        self._world_model = world_model
        self._publisher = publisher
        self._preview_k = max(1, int(preview_ensemble_members))

    def imagine_preview(
        self,
        *,
        machine_id: str | None = None,
        history: BeanPreferenceHistory | None = None,
        style_prior: BrewStylePrior | None = None,
        dose_in_g: float = 18.0,
        target_yield_hint_g: float | None = None,
        temperature_c: float | None = None,
        roast_level_code: float = 0.0,
        seed_episode: HydraulicTrainingEpisode | None = None,
        publish: bool = False,
    ) -> ImaginedBrewPreview:
        sp = style_prior if style_prior is not None else BrewStylePrior.open_adaptive()
        hist = history if history is not None else BeanPreferenceHistory.empty()
        temp = float(temperature_c if temperature_c is not None else sp.default_temperature_c)
        safety = self._actor.safety_config
        if target_yield_hint_g is not None:
            y_hint = float(np.clip(target_yield_hint_g, safety.min_yield_stop_g, safety.max_yield_stop_g))
        elif self._actor.dual_limit:
            y_hint = sp.suggested_yield_g(dose_in_g, min_yield_g=safety.min_yield_stop_g, max_yield_g=safety.max_yield_stop_g)
        else:
            y_hint = nominal_yield_for_dose(dose_in_g, min_yield_g=safety.min_yield_stop_g, max_yield_g=safety.max_yield_stop_g)

        if self._world_model is None:
            preview = build_cold_fallback_preview(
                style_prior=sp,
                dose_in_g=dose_in_g,
                target_yield_hint_g=y_hint,
                temperature_c=temp,
            )
            if publish and self._publisher is not None and machine_id:
                self._publisher.publish_preview(machine_id, preview)
            return preview

        # Lazy import of PyTorch-backed optimizer utilities so cold fallback stays zero-PyTorch.
        import torch
        from espresso_rl.optimizers.hydraulic_world_model_trainer import VectorizedHydraulicGRUEnsemble
        from espresso_rl.optimizers.model_auditor import actor_from_artifact
        from espresso_rl.optimizers.neubay_actor_critic import (
            NeubayClosedLoopSimulator,
            PolicyShotContext,
        )

        if not isinstance(self._world_model, VectorizedHydraulicGRUEnsemble):
            raise TypeError("world_model must be a VectorizedHydraulicGRUEnsemble")

        dev = torch.device("cpu")
        actor_mod = actor_from_artifact(self._actor, device=dev)
        sim = NeubayClosedLoopSimulator(
            world_model=self._world_model,
            reward_artifact=self._reward,
            safety_config=safety,
            device=dev,
        )

        h_mode = self._actor.history_encoding_mode
        b_ctx = build_bean_taste_context(
            self._reward,
            hist,
            dose_in_g=dose_in_g,
            target_yield_hint_g=y_hint,
            roast_level_code=roast_level_code,
            style_prior=sp if self._actor.dual_limit else None,
            history_encoding_mode=h_mode,
        )
        hf = hlc = hm = None
        if uses_history_set_encoder(h_mode):
            hf, hlc, hm = extract_history_pair_tensors(self._reward, hist, history_encoding_mode=h_mode)
        ep = seed_episode if seed_episode is not None else self._synthetic_start_episode(dose_in_g, temp, y_hint, sp)
        ctx = PolicyShotContext(
            episode_id="preview_ctx",
            user_id="local",
            episode=ep,
            history=hist,
            roast_level_code=roast_level_code,
            target_yield_hint_g=y_hint,
            bean_context=b_ctx,
            human_h3_reward=0.0,
            style_prior=sp if self._actor.dual_limit else None,
            hist_pair_feats=hf,
            hist_pair_log_conf=hlc,
            hist_pair_mask=hm,
        )

        k_total = self._world_model.ensemble_size
        k_use = min(self._preview_k, k_total)
        member_idxs = np.linspace(0, k_total - 1, num=k_use, dtype=np.int64).tolist()
        batch = sim.rollout_batch(
            actor_mod,
            [ctx] * k_use,
            rng=np.random.default_rng(17),
            deterministic=True,
            seed_prefix_prob=1.0 if seed_episode is not None else 0.0,
            max_seed_prefix_steps=12 if seed_episode is not None else 0,
            fixed_member_indices=member_idxs,
        )

        max_len = max(ep_r.obs.shape[0] for ep_r in batch.episodes)
        p_curves = np.zeros((k_use, max_len), dtype=np.float32)
        q_curves = np.zeros((k_use, max_len), dtype=np.float32)
        m_curves = np.zeros((k_use, max_len), dtype=np.float32)
        lengths = np.zeros((k_use,), dtype=np.int64)
        p_lo, p_hi = safety.effective_pressure_corridor(sp if self._actor.dual_limit else None)
        q_lo, q_hi = safety.effective_flow_corridor(sp if self._actor.dual_limit else None)

        for i, ep_r in enumerate(batch.episodes):
            t_l = ep_r.obs.shape[0]
            lengths[i] = t_l
            p_arr = p_lo + 0.5 * (ep_r.act[:, 0] + 1.0) * (p_hi - p_lo)
            p_curves[i, :t_l] = p_arr
            p_curves[i, t_l:] = p_arr[-1]
            if self._actor.dual_limit and ep_r.act.shape[1] >= 4:
                q_arr = q_lo + 0.5 * (ep_r.act[:, 1] + 1.0) * (q_hi - q_lo)
                m_arr = (ep_r.act[:, 3] > 0.0).astype(np.float32)
            else:
                q_arr = np.full(t_l, safety.default_flow_limit_ml_s, dtype=np.float32)
                m_arr = np.zeros(t_l, dtype=np.float32)
            q_curves[i, :t_l] = q_arr
            q_curves[i, t_l:] = q_arr[-1]
            m_curves[i, :t_l] = m_arr
            m_curves[i, t_l:] = m_arr[-1]

        phases, exp_y, exp_dur, p10, p50, p90 = _compress_trajectories_to_phases(
            p_curves=p_curves,
            q_curves=q_curves,
            mode_curves=m_curves,
            lengths=lengths,
            yields=batch.final_yields_g,
            dt_s=0.25,
            temperature_c=temp,
            style_prior=sp,
            min_yield_g=safety.min_yield_stop_g,
            max_yield_g=safety.max_yield_stop_g,
        )
        preview = ImaginedBrewPreview(
            profile_id=ADAPTIVE_SYSTEM_PROFILE_ID,
            label=ADAPTIVE_SYSTEM_PROFILE_LABEL,
            description="Predicted / Fallback Curve — Live RL adapts in real time.",
            temperature_c=temp,
            expected_yield_g=exp_y,
            expected_duration_s=exp_dur,
            phases=phases,
            style_prior=sp,
            pressure_p10_bar=p10,
            pressure_p50_bar=p50,
            pressure_p90_bar=p90,
            ensemble_size_used=k_use,
        )
        if publish and self._publisher is not None and machine_id:
            self._publisher.publish_preview(machine_id, preview)
        return preview

    @staticmethod
    def _synthetic_start_episode(
        dose_in_g: float,
        temperature_c: float,
        target_yield_g: float,
        style_prior: BrewStylePrior,
    ) -> HydraulicTrainingEpisode:
        n = 16
        mode_val = PUMP_TARGET_MODE_FLOW if style_prior.primary_pump_mode == STYLE_MODE_FLOW else PUMP_TARGET_MODE_PRESSURE
        seq = FixedCadenceShotSequence(
            sample_interval_ms=FIXED_CADENCE_SAMPLE_INTERVAL_MS,
            pressure_bar=np.zeros(n, dtype=np.float32),
            pressure_target_bar=np.full(n, style_prior.min_pressure_bar, dtype=np.float32),
            pump_flow_ml_s=np.zeros(n, dtype=np.float32),
            pump_flow_target_ml_s=np.full(n, 0.5 * (style_prior.min_flow_ml_s + style_prior.max_flow_ml_s), dtype=np.float32),
            beverage_flow_g_s=np.zeros(n, dtype=np.float32),
            weight_g=np.zeros(n, dtype=np.float32),
            temperature_c=np.full(n, temperature_c, dtype=np.float32),
            temperature_target_c=np.full(n, temperature_c, dtype=np.float32),
            pump_target_mode=np.full(n, mode_val, dtype=np.uint8),
            valve_open=np.ones(n, dtype=np.uint8),
        )
        return HydraulicTrainingEpisode(
            episode_id="synthetic_preview_seed",
            source_adapter="preview",
            sequence=seq,
            water_pumped_ml=np.zeros(n, dtype=np.float32),
            scale_observed_mask=np.zeros(n, dtype=np.uint8),
            weight_source=WeightSource.NONE,
            dose_in_g=dose_in_g,
            dose_observed=True,
            dose_source=DoseSource.STRUCTURED,
            terminal_yield_g=target_yield_g,
            terminal_yield_observed=True,
            trust_weight=1.0,
            context_group_key="preview",
        )

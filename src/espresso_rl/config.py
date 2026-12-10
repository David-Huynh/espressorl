import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

from espresso_rl.domain.optimization import DEFAULT_OPTIMIZER_MODE, normalize_optimizer_mode
from espresso_rl.optimizers.cpbo_config import (
    CPBOConfig,
    application_cpbo_config,
    cpbo_config_from_dict,
)

_OPTIONS_PATH = Path("/data/options.json")
_DATA_DIR = Path("/data/espresso_rl")


@dataclass
class Config:
    mqtt_host: str
    mqtt_port: int = 1883
    mqtt_user: str = ""
    mqtt_password: str = ""
    # Grinder geometry Ã¢â‚¬â€ user registers once
    microns_per_step: float = 10.0  # ÃŽÂ¼m per click/step
    install_id: str = "local_install"
    machine_id: str = "gaggimate:local"
    bean_context_id: str | None = None
    grinder_context_id: str | None = None
    # Initial state Ã¢â‚¬â€ user sets these before first run
    initial_relative_grind_steps_from_reference: float | None = None
    initial_relative_grind_um_from_reference: float = 0.0
    initial_dose_g: float = 18.0
    initial_target_yield_g: float = 36.0
    optimizer_mode: str = DEFAULT_OPTIMIZER_MODE
    cpbo: CPBOConfig = field(default_factory=application_cpbo_config)
    build_git_sha: str = ""
    local_dashboard_enabled: bool = False
    local_dashboard_host: str = "0.0.0.0"
    local_dashboard_port: int = 8081
    local_dashboard_token: str = ""
    live_assist_actor_path: str = ""
    live_assist_h3_path: str = ""
    live_assist_lease_duration_ms: int = 750
    data_dir: Path = field(default_factory=lambda: _DATA_DIR)

    def __post_init__(self) -> None:
        self.optimizer_mode = normalize_optimizer_mode(self.optimizer_mode)

    def now(self) -> int:
        return int(time.time())

    @classmethod
    def load(cls) -> "Config":
        if _OPTIONS_PATH.exists():
            opts: dict = json.loads(_OPTIONS_PATH.read_text())
        else:
            # Local dev fallback: accept env vars or plain defaults
            opts = {}

        data_dir = _DATA_DIR
        data_dir.mkdir(parents=True, exist_ok=True)

        microns_per_step = float(opts.get("microns_per_step", 10.0))
        initial_relative_grind_um_from_reference = float(opts.get("initial_relative_grind_um_from_reference", 0.0))
        raw_steps = _optional_number(opts.get("initial_relative_grind_steps_from_reference"))
        if raw_steps is None:
            initial_relative_grind_steps_from_reference = initial_relative_grind_um_from_reference / microns_per_step if initial_relative_grind_um_from_reference else 0.0
        else:
            initial_relative_grind_steps_from_reference = raw_steps
        if initial_relative_grind_um_from_reference == 0.0 and initial_relative_grind_steps_from_reference:
            initial_relative_grind_um_from_reference = initial_relative_grind_steps_from_reference * microns_per_step

        return cls(
            mqtt_host=opts.get("mqtt_host", os.getenv("MQTT_HOST", "localhost")),
            mqtt_port=int(opts.get("mqtt_port", 1883)),
            mqtt_user=opts.get("mqtt_user", os.getenv("MQTT_USER", "")),
            mqtt_password=opts.get("mqtt_password", os.getenv("MQTT_PASSWORD", "")),
            microns_per_step=microns_per_step,
            install_id=opts.get("install_id", os.getenv("ESPRESSORL_INSTALL_ID", "local_install")),
            machine_id=opts.get("machine_id", "gaggimate:local"),
            bean_context_id=_optional_string(opts.get("bean_context_id")),
            grinder_context_id=_optional_string(
                opts.get("grinder_context_id", os.getenv("ESPRESSORL_GRINDER_CONTEXT_ID"))
            ),
            initial_relative_grind_steps_from_reference=initial_relative_grind_steps_from_reference,
            initial_relative_grind_um_from_reference=initial_relative_grind_um_from_reference,
            initial_dose_g=float(opts.get("initial_dose_g", 18.0)),
            initial_target_yield_g=float(opts.get("initial_target_yield_g", 36.0)),
            optimizer_mode=normalize_optimizer_mode(
                opts.get(
                    "optimizer_mode",
                    os.getenv("ESPRESSORL_OPTIMIZER_MODE", DEFAULT_OPTIMIZER_MODE),
                )
            ),
            cpbo=cpbo_config_from_dict(opts.get("cpbo")),
            build_git_sha=_option_string_or_env(opts, "build_git_sha", "ESPRESSORL_BUILD_GIT_SHA"),
            local_dashboard_enabled=bool(
                opts.get(
                    "local_dashboard_enabled",
                    os.getenv("ESPRESSORL_LOCAL_DASHBOARD_ENABLED", "").lower()
                    in {"1", "true", "yes"},
                )
            ),
            local_dashboard_host=opts.get(
                "local_dashboard_host",
                os.getenv("ESPRESSORL_LOCAL_DASHBOARD_HOST", "0.0.0.0"),
            ),
            local_dashboard_port=int(
                opts.get("local_dashboard_port", os.getenv("ESPRESSORL_LOCAL_DASHBOARD_PORT", 8081))
            ),
            local_dashboard_token=_option_string_or_env(
                opts,
                "local_dashboard_token",
                "ESPRESSORL_LOCAL_DASHBOARD_TOKEN",
            ),
            live_assist_actor_path=_option_string_or_env(
                opts,
                "live_assist_actor_path",
                "ESPRESSORL_ACTOR_MODEL_PATH",
            ),
            live_assist_h3_path=_option_string_or_env(
                opts,
                "live_assist_h3_path",
                "ESPRESSORL_H3_MODEL_PATH",
            ),
            live_assist_lease_duration_ms=int(
                opts.get(
                    "live_assist_lease_duration_ms",
                    os.getenv("ESPRESSORL_LIVE_ASSIST_LEASE_MS", 750),
                )
            ),
            data_dir=data_dir,
        )


def _optional_string(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _option_string_or_env(
    opts: dict,
    option_name: str,
    env_name: str,
    default: str = "",
) -> str:
    option_value = _optional_string(opts.get(option_name))
    if option_value is not None:
        return option_value
    return os.getenv(env_name, default)


def _optional_number(value: object) -> float | None:
    if value is None:
        return None
    if value == "":
        return None
    return float(value)

from __future__ import annotations


OPTIMIZER_MODE_CPBO = "cpbo"
DEFAULT_OPTIMIZER_MODE = OPTIMIZER_MODE_CPBO
VALID_OPTIMIZER_MODES = frozenset({OPTIMIZER_MODE_CPBO})
OPTIMIZER_MODE_ALIASES = {
    "preferential_bo": OPTIMIZER_MODE_CPBO,
    "consecutive_preferential_bo": OPTIMIZER_MODE_CPBO,
    # One-way configuration migration from the removed scalar BO modes.
    "bayesian_optimization": OPTIMIZER_MODE_CPBO,
    "bo": OPTIMIZER_MODE_CPBO,
}


def normalize_optimizer_mode(value: object) -> str:
    mode = str(value or DEFAULT_OPTIMIZER_MODE).strip().lower()
    mode = OPTIMIZER_MODE_ALIASES.get(mode, mode)
    if mode not in VALID_OPTIMIZER_MODES:
        raise ValueError("optimizer_mode must be 'cpbo'")
    return mode


CONTROL_MODE_ADAPTIVE = "adaptive"
CONTROL_MODE_PRESSURE_ONLY = "pressure_only"
CONTROL_MODE_FLOW_ONLY = "flow_only"
VALID_CONTROL_MODE_OVERRIDES: tuple[str, ...] = (
    CONTROL_MODE_ADAPTIVE,
    CONTROL_MODE_PRESSURE_ONLY,
    CONTROL_MODE_FLOW_ONLY,
)
_CONTROL_MODE_STR_TO_INT: dict[str, int] = {
    CONTROL_MODE_ADAPTIVE: 0,
    CONTROL_MODE_PRESSURE_ONLY: 1,
    CONTROL_MODE_FLOW_ONLY: 2,
}
_CONTROL_MODE_INT_TO_STR: dict[int, str] = {
    0: CONTROL_MODE_ADAPTIVE,
    1: CONTROL_MODE_PRESSURE_ONLY,
    2: CONTROL_MODE_FLOW_ONLY,
}


def normalize_control_mode_override(mode: str | int | None) -> int:
    """Zero-trust normalize a Live Assist pump control mode override to {0=Adaptive, 1=Pressure, 2=Flow}."""
    if mode is None:
        return 0
    if isinstance(mode, bool):
        raise ValueError("control_mode_override cannot be boolean")
    if isinstance(mode, int):
        if mode in _CONTROL_MODE_INT_TO_STR:
            return int(mode)
        raise ValueError(f"unsupported control_mode_override int: {mode!r}")
    if isinstance(mode, str):
        parsed = mode.strip().lower()
        if parsed in _CONTROL_MODE_STR_TO_INT:
            return _CONTROL_MODE_STR_TO_INT[parsed]
        raise ValueError(
            f"unsupported control_mode_override {mode!r}; expected one of {VALID_CONTROL_MODE_OVERRIDES}"
        )
    raise ValueError(f"unsupported control_mode_override type: {type(mode).__name__}")


def control_mode_override_name(mode: str | int | None) -> str:
    """Return canonical string key ('adaptive', 'pressure_only', or 'flow_only') for a control mode override."""
    return _CONTROL_MODE_INT_TO_STR[normalize_control_mode_override(mode)]

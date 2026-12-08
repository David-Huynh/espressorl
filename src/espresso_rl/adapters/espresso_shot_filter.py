"""Espresso eligibility checks for community shot exports."""

import re

_NON_ESPRESSO_PROFILE = re.compile(
    r"\b("
    r"flush|backflush|clean|cleaning|descale|descaling|purge|warmup|warm-up|rinse|steam|"
    r"tea|teaspresso|tisane|matcha|chai|"
    r"v60|pourover|pour-over|pour\s+over|aeropress|chemex|kalita|dripper|vifpp|"
    r"filter\s*[23](?:\.\d+)?|filter\s+brew|filter\s+coffee"
    r")\b",
    re.IGNORECASE,
)


def is_non_espresso_profile(profile_name: str) -> bool:
    return _NON_ESPRESSO_PROFILE.search(profile_name.replace("_", " ")) is not None


def is_open_air_drip(peak_pressure_bar: float, duration_s: float) -> bool:
    return peak_pressure_bar < 0.5 and duration_s > 60.0

from __future__ import annotations

from typing import Protocol

from espresso_rl.domain.models import Recommendation, ShotRecord


class ShotRepository(Protocol):
    def upsert(self, shot: ShotRecord) -> None:
        ...

    def get(self, shot_id: str) -> ShotRecord | None:
        ...

    def list_recent(
        self,
        install_id: str,
        machine_id: str,
        bean_context_id: str | None = None,
        limit: int = 200,
        grinder_context_id: str | None = None,
    ) -> list[ShotRecord]:
        ...

    def list_machine_shots(
        self,
        install_id: str,
        machine_id: str,
        limit: int = 500,
    ) -> list[ShotRecord]:
        ...


class RecommendationRepository(Protocol):
    def upsert(self, recommendation: Recommendation) -> None:
        ...

    def get(self, recommendation_id: str) -> Recommendation | None:
        ...

    def get_current(
        self,
        install_id: str,
        machine_id: str,
        bean_context_id: str | None,
        now: int,
        grinder_context_id: str | None = None,
        profile_id: str | None = None,
        raw_profile_hash: str | None = None,
        taste_goal_fingerprint: str | None = None,
    ) -> Recommendation | None:
        ...

    def get_latest(
        self,
        install_id: str,
        machine_id: str,
        bean_context_id: str | None,
        grinder_context_id: str | None = None,
        profile_id: str | None = None,
        raw_profile_hash: str | None = None,
        taste_goal_fingerprint: str | None = None,
    ) -> Recommendation | None:
        ...

    def supersede_active(
        self,
        install_id: str,
        machine_id: str,
        bean_context_id: str | None,
        now: int,
        except_recommendation_id: str | None = None,
        grinder_context_id: str | None = None,
        profile_id: str | None = None,
        raw_profile_hash: str | None = None,
        taste_goal_fingerprint: str | None = None,
    ) -> None:
        ...


class LocalDataRepository(Protocol):
    def list_machine_shots(
        self,
        install_id: str,
        machine_id: str,
        limit: int = 500,
    ) -> list[ShotRecord]:
        ...

    def delete_shot(
        self,
        install_id: str,
        machine_id: str,
        shot_id: str,
        *,
        dry_run: bool = False,
    ) -> dict[str, int]:
        ...

    def exclude_shot_from_optimization(
        self,
        install_id: str,
        machine_id: str,
        shot_id: str,
        *,
        now: int,
        dry_run: bool = False,
    ) -> dict[str, int]:
        ...

    def purge_useless_shots(
        self,
        install_id: str,
        machine_id: str,
        bean_context_id: str | None = None,
        *,
        limit: int = 100,
        dry_run: bool = False,
        grinder_context_id: str | None = None,
    ) -> dict[str, int]:
        ...

    def reset_optimizer_context(
        self,
        install_id: str,
        machine_id: str,
        bean_context_id: str,
        *,
        now: int,
        dry_run: bool = False,
        grinder_context_id: str | None = None,
    ) -> dict[str, int]:
        ...

    def reset_all(
        self,
        install_id: str,
        machine_id: str,
        *,
        dry_run: bool = False,
    ) -> dict[str, int]:
        ...

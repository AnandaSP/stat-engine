"""Explicit randomness for sampling and resampling procedures."""

from __future__ import annotations

import random

from stat_engine.core.errors import ValidationError


def resolve_generator(
    *,
    generator: random.Random | None,
    seed: int | None,
) -> tuple[random.Random, bool, int | None]:
    """Return a generator, whether the draw is seeded, and the seed if known.

    ``generator`` and ``seed`` cannot both be supplied.
    """
    if generator is not None and seed is not None:
        raise ValidationError(
            "pass either generator or seed, not both",
            field="seed",
        )
    if generator is not None:
        if not isinstance(generator, random.Random):
            raise ValidationError(
                "generator must be a random.Random",
                field="generator",
            )
        return generator, True, None
    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValidationError("seed must be an integer", field="seed")
        return random.Random(seed), True, seed
    return random.Random(), False, None


def require_sample_size(value: object, *, field: str = "sample_size") -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError(f"{field} must be an integer", field=field)
    if value < 1:
        raise ValidationError(f"{field} must be at least 1", field=field)
    return value

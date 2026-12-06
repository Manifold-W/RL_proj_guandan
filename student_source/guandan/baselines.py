"""Simple baselines for Guandan candidate selection."""

import numpy as np

from .gamecore.rules import classify


def random_baseline(observation, rng=None):
    """Choose uniformly among the legal candidates in an encoded observation."""
    mask = observation["action_mask"]
    if hasattr(mask, "detach"):
        mask = mask.detach().cpu().numpy()
    legal = np.flatnonzero(np.asarray(mask, dtype=bool))
    if not len(legal):
        raise ValueError("No legal candidates in observation")
    if rng is None:
        rng = np.random.default_rng()
    return int(rng.choice(legal))


def _type_cost(claim, level):
    family, power, size = classify(claim, level)
    if family == "rocket":
        return 5, size, power
    if family == "bomb":
        return 4, size, power
    if family == "flush":
        return 2, size, power
    return 0, size, power


def greedy_baseline(view, options):
    """Greedily shed many cards, conserve bombs, and avoid beating a teammate.

    On lead, play the largest available action; ties favor ordinary and weaker
    combinations. When responding to a teammate, pass. When responding to an
    opponent, use the least costly legal reply, preferring ordinary plays to
    flushes and bombs.
    """
    if not options:
        raise ValueError("No legal candidates")
    player = int(view["id"])
    level = view["level"]
    last_player = int(view.get("last_player", -1))
    leading = view.get("last_claim") is None

    if not leading and last_player >= 0 and last_player % 2 == player % 2:
        passes = [i for i, (cards, _) in enumerate(options) if not cards]
        if passes:
            return passes[0]

    if leading:
        # Maximize immediate hand reduction, then retain the strongest control
        # combinations for later turns.
        return min(
            range(len(options)),
            key=lambda i: (
                -len(options[i][0]),
                *_type_cost(options[i][1], level),
                tuple(options[i][0]),
                tuple(options[i][1]),
            ),
        )

    replies = [i for i, (cards, _) in enumerate(options) if cards]
    if not replies:
        return next(i for i, (cards, _) in enumerate(options) if not cards)
    return min(
        replies,
        key=lambda i: (
            *_type_cost(options[i][1], level),
            tuple(options[i][0]),
            tuple(options[i][1]),
        ),
    )

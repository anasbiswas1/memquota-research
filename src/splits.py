"""Development, calibration and test users (plan v1, Section 9): fixed id ranges, written once to
reports/00_split.json and checked against the committed file on every later run."""
from __future__ import annotations

import json

import config


def make_splits() -> dict:
    return {"splits": {name: list(rng) for name, rng in config.SPLIT.items()}, "seed": config.SEED,
            "n_users": config.N_USERS}


def users_in(split: dict, name: str) -> list[int]:
    return list(split["splits"][name])


def check_or_write(path) -> dict:
    split = make_splits()
    if path.exists():
        committed = json.loads(path.read_text())
        assert committed["splits"] == split["splits"], "generated split differs from the committed one"
        return committed
    path.write_text(json.dumps(split, indent=1))
    return split

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GenerateConfig:
    base: str
    n: int
    rotations: list[int]


def load_generate_config(path: Path) -> GenerateConfig:
    data = json.loads(path.read_text(encoding="utf-8"))
    base = str(data["base"])
    n = int(data.get("n", 6))
    rotations = [int(x) for x in data.get("rotations", [])]
    return GenerateConfig(base=base, n=n, rotations=rotations)


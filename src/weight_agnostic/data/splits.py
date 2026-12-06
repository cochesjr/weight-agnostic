"""Standard Informer chronological splits (PLAN D1).

Borders use 30-day months: 12 months train, 4 val, 4 test. A split's row range is
where its *targets* live; inputs of val/test windows may look back into the
previous split. Rows from TEST_END on are unused.
"""

from __future__ import annotations

from dataclasses import dataclass

MONTH_HOURS = 30 * 24
TRAIN_END = 12 * MONTH_HOURS  # 8640
VAL_END = TRAIN_END + 4 * MONTH_HOURS  # 11520
TEST_END = VAL_END + 4 * MONTH_HOURS  # 14400


@dataclass(frozen=True)
class Split:
    name: str
    start: int  # first row (inclusive)
    end: int  # last row (exclusive)

    def __len__(self) -> int:
        return self.end - self.start

    def contains(self, row: int) -> bool:
        return self.start <= row < self.end


SPLITS: dict[str, Split] = {
    "train": Split("train", 0, TRAIN_END),
    "val": Split("val", TRAIN_END, VAL_END),
    "test": Split("test", VAL_END, TEST_END),
}


def get_split(name: str) -> Split:
    try:
        return SPLITS[name]
    except KeyError:
        raise ValueError(f"unknown split {name!r}; expected one of {tuple(SPLITS)}") from None


def splits_overlapping(start: int, end: int) -> list[str]:
    """Names of splits that rows [start, end) touch, with 'unused' for rows past TEST_END."""
    names = [s.name for s in SPLITS.values() if start < s.end and end > s.start]
    if end > TEST_END:
        names.append("unused")
    return names

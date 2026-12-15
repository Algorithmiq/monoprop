# Copyright 2026 Algorithmiq
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Searches for a term an evolved operator does not carry, shared by the membership tests."""

from __future__ import annotations

from itertools import combinations
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Container


def absent_majorana_term(
    carried: Container[tuple[int, ...]], n_modes: int
) -> tuple[int, ...]:
    """Return a Majorana term outside ``carried``; fail the test if there is none.

    Searched by increasing weight, so a term past the cutoff turns up where every lighter one is
    carried.

    Args:
        carried: The terms the evolved operator carries.
        n_modes: The number of fermionic modes, so indices run up to ``2 * n_modes``.

    Returns:
        The first absent term, as a sorted index tuple.
    """
    n_majoranas = 2 * n_modes
    candidates = (
        term
        for weight in range(1, n_majoranas + 1)
        for term in combinations(range(n_majoranas), weight)
    )
    absent = next((term for term in candidates if term not in carried), None)
    if absent is None:
        pytest.fail("no absent Majorana term to probe")
    return absent

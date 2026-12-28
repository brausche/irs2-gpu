"""Tests of irs2.Train. Each runs on the CPU, and also on the GPU when one is available."""

import numpy as np
import pytest

import irs2


def make_masks(n_rows, s=16, r=4, n_blocks=2, joh=(2, 3), nroh=5):
    """
    Synthetic masks for a made-up clocking pattern (not any real instrument's):
    blocks of S/2 science | JOH1 | R reference | JOH2 | S/2 science, NROH per row.
    Returns s_mask, r_mask (recorded samples) and s_tmask, r_tmask (time grid).
    """
    block = np.r_[np.ones(s // 2, bool), np.zeros(r, bool), np.ones(s // 2, bool)]
    s_mask = np.tile(block, n_blocks * n_rows)
    kind = np.r_[np.ones(s // 2), np.zeros(joh[0]), 2 * np.ones(r), np.zeros(joh[1]), np.ones(s // 2)]
    row = np.r_[np.tile(kind, n_blocks), np.zeros(nroh)]
    grid = np.tile(row, n_rows)
    return s_mask, ~s_mask, grid == 1, grid == 2


@pytest.fixture
def setup(xp, rng):
    nz, n_out, ny = 5, 4, 6
    masks = make_masks(ny)
    wout = masks[0].size // ny                     # samples per row of one output
    cube = rng.integers(0, 1000, size=(nz, ny, n_out * wout)).astype(np.uint16)
    return irs2.Train(nz, n_out, *masks), xp.asarray(cube)


def test_train_construct_and_co_add(setup, xp):
    train, cube = setup
    train.co_add(cube)
    assert irs2.get_backend(train.s_mask) is xp    # masks moved to the data's device
    assert irs2.get_backend(train.r_tmask) is xp
    assert train.Λ.backend is xp
    train.co_add(cube)                              # repeated calls work


def test_co_add_rejects_mismatched_masks(xp, rng):
    masks = make_masks(n_rows=3)                    # masks for 3 rows ...
    train = irs2.Train(5, 4, *masks)
    cube = xp.asarray(rng.normal(size=(5, 6, 4 * 40)).astype(np.float32))  # ... data with 6
    with pytest.raises(ValueError):
        train.co_add(cube)


def test_irs2_sums_allocated(setup, xp):
    train, cube = setup
    assert train.N is None                          # nothing until the first co_add
    train.co_add(cube)
    n_freq = train.s_tmask.size // 2 + 1
    assert train.n_freq == n_freq
    for name, shape, dtype in [("N", (4, n_freq), np.float64), ("R", (1, n_freq), np.float64),
                               ("P", (4, n_freq), np.float64), ("X", (4, n_freq), np.complex128),
                               ("Y", (4, n_freq), np.complex128), ("Z", (4, n_freq), np.complex128)]:
        arr = getattr(train, name)
        assert irs2.get_backend(arr) is xp
        assert arr.shape == shape and arr.dtype == dtype
    assert train.α is None and train.β is None and train.f is None


def test_irs2_sums_persist_across_calls(setup, xp):
    train, cube = setup
    train.co_add(cube)
    train.N += 1.0                                  # stand-in for accumulation
    N = train.N
    train.co_add(cube)
    assert train.N is N                             # not re-created on later calls

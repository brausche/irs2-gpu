"""Tests of irs2_gpu.Train. Each runs on the CPU, and also on the GPU when one is available."""

import numpy as np
import pytest

import irs2_gpu as irs2

PIXEL_FREQ = 100e3  # Hz; any positive value works for these tests
F_CUT, F_WIDTH = 10e3, 2e3  # Hz; filter for these tests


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
    return irs2.Train(nz, n_out, PIXEL_FREQ, F_CUT, F_WIDTH, *masks), xp.asarray(cube)


def test_train_construct_and_co_add(setup, xp):
    train, cube = setup
    train.co_add(cube)
    assert irs2.get_backend(train.s_mask) is xp    # masks moved to the data's device
    assert irs2.get_backend(train.r_tmask) is xp
    assert train.Λ.backend is xp
    train.co_add(cube)                              # repeated calls work


def test_co_add_rejects_mismatched_masks(xp, rng):
    masks = make_masks(n_rows=3)                    # masks for 3 rows ...
    train = irs2.Train(5, 4, PIXEL_FREQ, F_CUT, F_WIDTH, *masks)
    cube = xp.asarray(rng.normal(size=(5, 6, 4 * 40)).astype(np.float32))  # ... data with 6
    with pytest.raises(ValueError):
        train.co_add(cube)


def test_irs2_sums_allocated(setup, xp):
    train, cube = setup
    assert train.SS is None                         # nothing until the first co_add
    train.co_add(cube)
    n_freq = train.s_tmask.size // 2 + 1
    assert train.n_freq == n_freq
    for name, shape, dtype in [("SS", (4, n_freq), np.float64), ("AA", (1, n_freq), np.float64),
                               ("RR", (4, n_freq), np.float64), ("SR", (4, n_freq), np.complex128),
                               ("SA", (4, n_freq), np.complex128), ("RA", (4, n_freq), np.complex128)]:
        arr = getattr(train, name)
        assert irs2.get_backend(arr) is xp
        assert arr.shape == shape and arr.dtype == dtype
    assert train.α is None and train.β is None      # computed by solve


def test_irs2_sums_accumulate(setup, xp):
    train, cube = setup
    train.co_add(cube)
    SS, SR = train.SS, train.SR
    SS1, SR1 = irs2.to_cpu(SS).copy(), irs2.to_cpu(SR).copy()
    assert train.n_frames == 5
    train.co_add(cube)                              # same data again ...
    assert train.SS is SS                           # ... added into the same arrays
    assert train.n_frames == 10
    np.testing.assert_allclose(irs2.to_cpu(train.SS), 2 * SS1, rtol=1e-6)
    np.testing.assert_allclose(irs2.to_cpu(train.SR), 2 * SR1, rtol=1e-6, atol=1e-6 * np.abs(SR1).max())


def test_irs2_sums_match_definitions(xp, rng):
    """SS, AA, RR, SR, SA, RA equal Eqs. 5-10 computed directly from the time series."""
    import irs2_gpu.train as tr
    nz, n_out, ny = 3, 4, 6
    masks = make_masks(ny)
    wout = masks[0].size // ny
    cube = xp.asarray(rng.normal(size=(nz, ny, n_out * wout)).astype(np.float32))
    train = irs2.Train(nz, n_out, PIXEL_FREQ, F_CUT, F_WIDTH, *masks)

    # Capture the time series co_add builds, just before they are transformed
    captured = {}
    real_rfft = tr._rfft
    def spy(x, xp_):
        captured.setdefault("series", []).append(irs2.to_cpu(x).astype(np.float64))
        return real_rfft(x, xp_)
    tr._rfft = spy
    try:
        train.co_add(cube)
    finally:
        tr._rfft = real_rfft
    s_ts, r_ts, a_ts = captured["series"]          # Δ_s, Δ_r, Δ_a in call order
    s, r, a = (np.fft.rfft(t, axis=-1) for t in (s_ts, r_ts, a_ts))

    def check(name, expected):
        got = irs2.to_cpu(getattr(train, name))
        np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-4 * np.abs(expected).max())

    check("SS", (s * s.conj()).real.sum(0))   # paper N
    check("AA", (a * a.conj()).real.sum(0))   # paper R
    check("RR", (r * r.conj()).real.sum(0))   # paper P
    check("SR", (s * r.conj()).sum(0))        # paper X
    check("SA", (s * a.conj()).sum(0))        # paper Y
    check("RA", (r * a.conj()).sum(0))        # paper Z


# --- solve --------------------------------------------------------------------

def train_with_sums(xp, rng, α0, β0, n_frames=200, noise=0.0):
    """
    A Train whose sums come from synthetic Fourier data with a known answer:
    s = α0 a + β0 r (+ noise), with a and r random and independent.
    """
    masks = make_masks(n_rows=2)
    train = irs2.Train(3, α0.shape[0], PIXEL_FREQ, F_CUT, F_WIDTH, *masks)
    n_out, n_freq = α0.shape
    train.n_freq = n_freq
    train.freq = np.fft.rfftfreq(2 * (n_freq - 1), d=1 / PIXEL_FREQ)
    shape = (n_frames, n_out, n_freq)
    cplx = lambda *sh: rng.normal(size=sh) + 1j * rng.normal(size=sh)
    a = cplx(n_frames, 1, n_freq)
    r = cplx(*shape)
    s = α0 * a + β0 * r + noise * cplx(*shape)
    train.SS = xp.asarray((s * s.conj()).real.sum(0))
    train.AA = xp.asarray((a * a.conj()).real.sum(0))
    train.RR = xp.asarray((r * r.conj()).real.sum(0))
    train.SR = xp.asarray((s * r.conj()).sum(0))
    train.SA = xp.asarray((s * a.conj()).sum(0))
    train.RA = xp.asarray((r * a.conj()).sum(0))
    train.n_frames = n_frames
    train.f = np.ones(n_freq)                        # no filter, unless a test sets one
    return train


def test_solve_recovers_known_weights(xp, rng):
    n_out, n_freq = 3, 50
    α0 = rng.normal(size=(n_out, n_freq)) + 1j * rng.normal(size=(n_out, n_freq))
    β0 = rng.normal(size=(n_out, n_freq)) + 1j * rng.normal(size=(n_out, n_freq))
    train = train_with_sums(xp, rng, α0, β0)
    α, β = train.solve()                             # f = 1: Eqs. 11-12
    assert α.dtype == np.complex64 and α.shape == (n_out, n_freq)
    assert irs2.get_backend(α) is xp
    np.testing.assert_allclose(irs2.to_cpu(α), α0, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(irs2.to_cpu(β), β0, rtol=1e-4, atol=1e-5)
    assert train.α is α and train.β is β


def test_solve_with_zero_filter_drops_reference_pixels(xp, rng):
    α0 = np.ones((2, 20), complex)
    train = train_with_sums(xp, rng, α0, 0.5 * α0)
    train.f = np.zeros(train.n_freq)
    α, β = train.solve()
    assert not irs2.to_cpu(β).any()
    expected = irs2.to_cpu(train.SA) / irs2.to_cpu(train.AA)
    np.testing.assert_allclose(irs2.to_cpu(α), expected, rtol=1e-5)


def test_solve_matches_eqs_13_14_for_any_filter(xp, rng):
    n_out, n_freq = 2, 30
    α0 = rng.normal(size=(n_out, n_freq)) + 1j * rng.normal(size=(n_out, n_freq))
    train = train_with_sums(xp, rng, α0, 0.3 * α0, noise=0.5)
    f = np.linspace(1, 0, n_freq)
    train.f = f
    α, β = train.solve()
    SS, AA, RR, SR, SA, RA = (irs2.to_cpu(getattr(train, k)) for k in ("SS", "AA", "RR", "SR", "SA", "RA"))
    D = AA - f**2 * np.abs(RA)**2 / RR
    np.testing.assert_allclose(irs2.to_cpu(α), (SA - f**2 * SR * RA / RR) / D, rtol=1e-4)
    np.testing.assert_allclose(irs2.to_cpu(β), f * (SR * AA - SA * RA.conj()) / (RR * D), rtol=1e-4, atol=1e-6)
    np.testing.assert_array_equal(irs2.to_cpu(train.f), f)


def test_solve_zero_power_gives_zero_not_nan(xp, rng):
    α0 = np.ones((2, 10), complex)
    train = train_with_sums(xp, rng, α0, α0)
    train.RR[:, 3] = 0                               # no reference-pixel power here
    α, β = train.solve()
    α, β = irs2.to_cpu(α), irs2.to_cpu(β)
    assert np.isfinite(α).all() and np.isfinite(β).all()
    assert α[:, 3].tolist() == [0, 0] and β[:, 3].tolist() == [0, 0]


def test_solve_checks(xp, rng):
    masks = make_masks(n_rows=2)
    with pytest.raises(RuntimeError):
        irs2.Train(3, 4, PIXEL_FREQ, F_CUT, F_WIDTH, *masks).solve()
    train = train_with_sums(xp, rng, np.ones((2, 10), complex), np.ones((2, 10), complex))
    train.f = np.ones(7)
    with pytest.raises(ValueError):
        train.solve()


def test_filter_built_at_init():
    import rstools
    train = irs2.Train(3, 4, PIXEL_FREQ, F_CUT, F_WIDTH, *make_masks(n_rows=2))
    assert train.f.shape == (train.n_freq,)
    assert (train.f_cut, train.f_width) == (F_CUT, F_WIDTH)
    assert train.f[0] == 0.0                         # zero frequency gets zero weight
    expected = rstools.lowpass_cosine(train.freq, F_CUT, F_WIDTH)
    np.testing.assert_array_equal(train.f[1:], expected[1:])
    assert train.apodize_alpha is False              # off by default, as in the paper


def test_filter_parameters_required():
    with pytest.raises(TypeError):
        irs2.Train(3, 4, PIXEL_FREQ, *make_masks(n_rows=2))   # f_cut, f_width missing


def test_apodize_alpha(xp, rng):
    n_out, n_freq = 2, 30
    α0 = rng.normal(size=(n_out, n_freq)) + 1j * rng.normal(size=(n_out, n_freq))
    f = np.linspace(1, 0, n_freq)
    plain = train_with_sums(xp, rng, α0, 0.3 * α0, noise=0.5)
    plain.f = f
    α_plain, β_plain = plain.solve()
    plain.apodize_alpha = True
    α_apod, β_apod = plain.solve()
    np.testing.assert_allclose(irs2.to_cpu(α_apod), f * irs2.to_cpu(α_plain), rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(irs2.to_cpu(β_apod), irs2.to_cpu(β_plain))   # β unchanged
    assert not irs2.to_cpu(α_apod)[:, -1].any()     # zero where f is zero


def test_co_add_then_solve(setup, xp):
    train, cube = setup
    train.co_add(cube)
    α, β = train.solve()
    assert α.shape == (4, train.n_freq)
    assert not irs2.to_cpu(β)[:, 0].any()           # default filter: no β at zero frequency
    assert irs2.get_backend(train.f) is xp
    assert np.isfinite(irs2.to_cpu(α)).all() and np.isfinite(irs2.to_cpu(β)).all()



# --- frequencies --------------------------------------------------------------

def test_frequency_vector():
    masks = make_masks(n_rows=2)
    train = irs2.Train(3, 4, 200e3, F_CUT, F_WIDTH, *masks)
    n = masks[2].size                                # length of the time grid
    assert train.pixel_freq == 200e3
    assert train.freq.shape == (train.n_freq,) == train.f.shape
    assert train.freq[0] == 0.0
    np.testing.assert_allclose(train.freq[1], 200e3 / n)
    if n % 2 == 0:
        np.testing.assert_allclose(train.freq[-1], 100e3)  # Nyquist


def test_pixel_freq_is_required_and_positive():
    masks = make_masks(n_rows=2)
    with pytest.raises(TypeError):
        irs2.Train(3, 4, *masks)                     # no pixel_freq: one argument short
    with pytest.raises(ValueError):
        irs2.Train(3, 4, 0, F_CUT, F_WIDTH, *masks)



# --- progress -----------------------------------------------------------------

def test_argument_order():
    masks = make_masks(n_rows=2)
    train = irs2.Train(3, 4, 200e3, F_CUT, F_WIDTH, *masks, 15.0)   # pixel_freq after n_out; fill_window last
    assert train.pixel_freq == 200e3 and train.gauss_fill.window == 15.0


def test_co_add_heartbeat(setup, xp, capsys):
    train, cube = setup
    train.co_add(cube)
    out = capsys.readouterr().out
    assert out.startswith("co_add (5 frames):")
    for step in ["line fits", "time series", "outliers", "time grid", "Gauss fill", "FFTs", "sums", "total"]:
        assert step in out
    assert "5 frames summed so far" in out
    assert out.count("\n") == 1                     # one line per call


def test_co_add_quiet(xp, rng, capsys):
    masks = make_masks(n_rows=6)
    train = irs2.Train(5, 4, PIXEL_FREQ, F_CUT, F_WIDTH, *masks, verbose=False)
    cube = xp.asarray(rng.normal(size=(5, 6, 4 * (masks[0].size // 6))).astype(np.float32))
    train.co_add(cube)
    assert capsys.readouterr().out == ""

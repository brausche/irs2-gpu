import time

import numpy as np
import scipy.fft
import rstools as rs

from .time_grid import to_time_grid

class Train:
    """
    Train IRS² on dark data: accumulate the IRS² sums over many frames, from which
    the frequency dependent weights α and β are computed.

    Notation
    --------
    This implementation names the three kinds of data by what they are, rather than
    with the IRS² paper's letters:

    =====  ==========================================  =====
    Code   Meaning                                     Paper
    =====  ==========================================  =====
    s      science (normal) pixels, ``Δ_s``             n
    r      interleaved reference pixels, ``Δ_r``        ρ
    a      reference amplifier (output), ``Δ_a``        r
    =====  ==========================================  =====

    The sums are named by the two quantities they correlate. All are functions of
    frequency, summed over training frames, with * the complex conjugate:

    =====  ===========  ===========  =========
    Code   Contents     Paper        Equation
    =====  ===========  ===========  =========
    SS     Σ s s*       N            Eq. 5
    AA     Σ a a*       R            Eq. 6
    RR     Σ r r*       P            Eq. 7
    SR     Σ s r*       X            Eq. 8
    SA     Σ s a*       Y            Eq. 9
    RA     Σ r a*       Z            Eq. 10
    =====  ===========  ===========  =========

    ``α`` weights the reference amplifier and ``β`` the interleaved reference pixels,
    as in the paper. With the apodizing filter ``f`` (real valued; Eqs. 13-14)::

        D = AA − f² RA·RA* / RR
        α = (SA − f² SR·RA / RR) / D
        β = f (SR·AA − SA·RA*) / (RR·D)

    With ``apodize_alpha=True``, α is also multiplied by ``f``, for systems whose
    reference amplifier is built from the interleaved reference pixels.

    Equation numbers refer to Rauscher, Arendt, Fixsen, et al. 2017, PASP, 129, 105003.

    Notes
    -----
    IRS² algorithm: Rauscher, Arendt, Fixsen, et al. 2017, PASP, 129, 105003. GPU
    implementation by Bernard J. Rauscher, Principal Scientist, Rauscher Scientific
    LLC, assisted by AI (Claude and Gemini).
    """

    def __init__(self, n_sutr, n_out, pixel_freq, f_cut, f_width, s_mask, r_mask,
                 s_tmask, r_tmask, fill_window=20.0, apodize_alpha=False, verbose=True):

        self.nz = n_sutr       # Number of frames sampling up-the-ramp
        self.n_out = n_out     # Number of HxRG outputs.
        self.s_mask = s_mask   # A boolean mask indicating the locations of science pixels
                               #     in time-ordered pixel data. Moved to the data's
                               #     device on the first call to co_add.
        self.r_mask = r_mask   # A boolean mask giving the locations of interleaved
                               #     reference pixels in time-ordered pixel data.
        self.s_tmask = s_tmask # Boolean masks giving the locations of science and
        self.r_tmask = r_tmask #     reference pixels on the uniform time grid of a
                               #     frame, including all clocking overheads.

        # Gaussian fill for the NaNs in the time series. fill_window is the sigma of
        # the Gaussian, in pixel times; it should reach across the longest routine
        # gaps (the science pixels between reference bursts, plus overheads).
        self.gauss_fill = rs.GaussFill(window=fill_window)

        # Instantiate A Legendre object for up-the-ramp
        # line fitting. By default, this is created on the GPU if present.
        self.Λ = rs.Legendre(self.nz+1, 1) # Unweighted first degree line fitting
                                           # Note: There are nz+1 frames clocked
                                           # including the RESET frame, even though
                                           # it is not digitized and saved.

        # IRS² sums, named by the two quantities they correlate (see the class
        # docstring for the mapping to the paper's N, R, P, X, Y, Z). Accumulated
        # over every frame passed to co_add. Each is a function of frequency for each
        # output: shape (n_out, n_freq), where n_freq is the length of the real FFT of
        # one frame's time series on the uniform grid. AA involves only the reference
        # amplifier, which is common to all outputs, so it has shape (1, n_freq) and
        # broadcasts. The arrays are created on the data's device on the first call
        # to co_add (see _allocate_sums). They accumulate in double precision: they
        # are sums over many frames, and solving for α and β takes differences of
        # products of them, which loses accuracy in float32.
        self.n_freq = self.s_tmask.size // 2 + 1  # Real FFT length of one frame

        # Print a progress line from each co_add call (it can take minutes)
        self.verbose = verbose

        # Pixel frequency: the rate at which pixel times tick on the uniform time
        # grid, in Hz (e.g. 100e3 for 100 kHz). Required, with no default, because
        # it depends on how the detector is clocked. It sets the frequency of each
        # element of the sums, weights and filter.
        if not pixel_freq > 0:
            raise ValueError(f"pixel_freq must be positive (Hz), got {pixel_freq}.")
        self.pixel_freq = float(pixel_freq)

        # Frequency of each element along the last axis of the sums, α, β and f, in
        # Hz: 0 up to the Nyquist frequency, pixel_freq / 2. NumPy, for plotting.
        self.freq = np.fft.rfftfreq(self.s_tmask.size, d=1.0 / self.pixel_freq)
        self.n_frames = 0  # Number of frames summed so far
        self.SS = None     # Σ s s*  (paper N, Eq. 5)   real,    (n_out, n_freq)
        self.AA = None     # Σ a a*  (paper R, Eq. 6)   real,    (1, n_freq)
        self.RR = None     # Σ r r*  (paper P, Eq. 7)   real,    (n_out, n_freq)
        self.SR = None     # Σ s r*  (paper X, Eq. 8)   complex, (n_out, n_freq)
        self.SA = None     # Σ s a*  (paper Y, Eq. 9)   complex, (n_out, n_freq)
        self.RA = None     # Σ r a*  (paper Z, Eq. 10)  complex, (n_out, n_freq)

        # IRS² frequency dependent weights, computed from the sums after training:
        # α for the reference amplifier, β for the interleaved reference pixels
        self.α = None # Complex valued, Fourier domain, (n_out, n_freq)
        self.β = None # Complex valued, Fourier domain, (n_out, n_freq)

        # IRS² apodizing filter (Eqs. 13-14): one real value per frequency of the
        # real FFT, used by solve. A raised-cosine low-pass centered on f_cut with a
        # transition band f_width wide (both in Hz, required, with no defaults,
        # because the right values depend on the clocking pattern: keep the filter
        # at zero above the reference pixels' Nyquist frequency). Zero frequency gets
        # zero weight. Replace self.f (keeping the shape) to experiment.
        self.f_cut = float(f_cut)
        self.f_width = float(f_width)
        self.f = rs.lowpass_cosine(self.freq, self.f_cut, self.f_width)
        self.f[0] = 0.0

        # Apply the filter to α too. Off by default, as in the paper, for systems
        # with a real reference output sampled at every pixel time. Turn it on when
        # the reference amplifier is built from the interleaved reference pixels,
        # which then limit its bandwidth just as they limit β's.
        self.apodize_alpha = bool(apodize_alpha)

    def _allocate_sums(self, xp):
        """
        Create the IRS² sums, filled with zeros, on the device of ``xp``. If they
        already exist on another device, move them instead, keeping what has been
        accumulated.
        """
        if self.SS is None:
            shape = (self.n_out, self.n_freq)
            self.SS = xp.zeros(shape, dtype=xp.float64)
            self.AA = xp.zeros((1, self.n_freq), dtype=xp.float64)
            self.RR = xp.zeros(shape, dtype=xp.float64)
            self.SR = xp.zeros(shape, dtype=xp.complex128)
            self.SA = xp.zeros(shape, dtype=xp.complex128)
            self.RA = xp.zeros(shape, dtype=xp.complex128)
        elif rs.get_backend(self.SS) is not xp:
            for name in ("SS", "AA", "RR", "SR", "SA", "RA"):
                setattr(self, name, xp.asarray(rs.to_cpu(getattr(self, name))))

    def co_add(self, data_cube):

        # Are we using GPU or CPU
        xp = rs.get_backend(data_cube)

        # Progress line, printed step by step as co_add runs
        beat = _Heartbeat(xp, self.verbose, f"co_add ({data_cube.shape[0]} frames):")

        # Work in float32 (raw frames are often integers)
        data_cube = xp.asarray(data_cube, dtype=xp.float32)

        # Put the Legendre matrices on the same device as the data. This only
        # moves them on the first call, or if the data change device.
        if self.Λ.backend is not xp:
            self.Λ.match(data_cube)

        # Likewise for the science and reference masks
        if rs.get_backend(self.s_mask) is not xp:
            self.s_mask = xp.asarray(self.s_mask, dtype=bool)
            self.r_mask = xp.asarray(self.r_mask, dtype=bool)
            self.s_tmask = xp.asarray(self.s_tmask, dtype=bool)
            self.r_tmask = xp.asarray(self.r_tmask, dtype=bool)

        # Create the IRS² sums on the data's device (first call only)
        if self.SS is None or rs.get_backend(self.SS) is not xp:
            self._allocate_sums(xp)

        # Number of rows, needed later to find each sample's row neighbors
        ny = data_cube.shape[1]

        # Compute deviations from line fits sampling up-the-ramp. This functionality is
        # built into Λ. It contains a linear modeling matrix that operates directly
        # on the data. 
        Δ = data_cube - xp.einsum('ij,jkl->ikl', self.Λ.M, data_cube)
        beat.tick("line fits")

        # Convert from data cube to timeseries.
        Δ = rs.to_timeseries(Δ, n_out=self.n_out) # Format is (nz, n_out, n_pixels)
        if Δ.shape[-1] != self.s_mask.size:
            raise ValueError(f"Time series length {Δ.shape[-1]} does not match "
                             f"mask length {self.s_mask.size}.")

        # Separate science pixels and reference pixels into ordered sequences, with
        # no gaps. The 1-D masks select along the last (time) axis for every frame
        # and output: Δ_s is (nz, n_out, n_science), Δ_r is (nz, n_out, n_reference).
        Δ_s = Δ[..., self.s_mask]
        Δ_r = Δ[..., self.r_mask]
        beat.tick("time series")

        # Both Δ_s and Δ_r have strong 1/f noise in the last axis. We want to find
        # outliers in data that have had the 1/f filtered out. Then, mark these outliers by
        # setting them equal to NaN in the input arrays. We also want to flag one pixel before
        # and after each outlier and one pixel one row above and one row below each outlier.
        Δ_s[rs.flag_outliers(Δ_s, row_len=Δ_s.shape[-1] // ny)] = xp.nan
        Δ_r[rs.flag_outliers(Δ_r, row_len=Δ_r.shape[-1] // ny)] = xp.nan
        beat.tick("outliers")

        # Turn Δ_s and Δ_r into real time series on the uniform time grid, with NaN
        # in every gap: the other kind of pixel, the clocking overheads, and the
        # flagged outliers. These gaps are filled later by Fourier interpolation.
        Δ_s = to_time_grid(Δ_s, self.s_tmask)  # (nz, n_out, grid length)
        Δ_r = to_time_grid(Δ_r, self.r_tmask)
        beat.tick("time grid")

        # Fill all the NaNs with a Gaussian-weighted average of the nearby valid
        # samples, as a starting point for iterative Fourier interpolation. STUB:
        # for now, 12/28, we will use these fill values to get it working. We will
        # implement Fourier interpolation as an upgrade.
        Δ_s = self.gauss_fill.fill(Δ_s) # Δ_s.shape = (nz, n_out, 688128)
        Δ_r = self.gauss_fill.fill(Δ_r) # Δ_s.shape = (nz, n_out, 688128)
        beat.tick("Gauss fill")

        # IRS² uses the reference amplifier (AKA channel or output) an interleaved reference
        # pixels. If the clocking pattern does not provide the reference output, use
        # an average of the interleaved reference pixels to track common mode.
        Δ_a = xp.mean(Δ_r, axis=1, keepdims=True)

        # In the IRS² paper, we named the normal, science pixels, "n". The interleaved
        # reference pixels were, "ρ". The reference output/amplifier was, "r". This
        # implementation names them by what they are instead (see the class docstring):
        # n ==> s for "science" pixels deviations, Δ_s,
        # ρ ==> r for interleaved "reference" pixels deviations, Δ_r, and
        # r ==> a for reference "amplifier" deviations, Δ_a.
        #
        # Fourier transform every frame of every output along time, all in one batched
        # real FFT per array (complex64 for float32 data). The time series are freed
        # as soon as they are transformed, to keep peak memory down.
        s = _rfft(Δ_s, xp); del Δ_s  # (nz, n_out, n_freq)
        r = _rfft(Δ_r, xp); del Δ_r  # (nz, n_out, n_freq)
        a = _rfft(Δ_a, xp); del Δ_a  # (nz, 1, n_freq)
        beat.tick("FFTs")

        # Accumulate the IRS² sums over the frames (Eqs. 5-10 of the IRS² paper),
        # one frame at a time so the temporary products stay one frame in size.
        # Products are formed in single precision and added into the double
        # precision sums.
        for i in range(s.shape[0]):
            a_conj = a[i].conj()
            self.SS += s[i].real**2 + s[i].imag**2  # Σ s s*  (N, Eq. 5)
            self.AA += a[i].real**2 + a[i].imag**2  # Σ a a*  (R, Eq. 6)
            self.RR += r[i].real**2 + r[i].imag**2  # Σ r r*  (P, Eq. 7)
            self.SR += s[i] * r[i].conj()           # Σ s r*  (X, Eq. 8)
            self.SA += s[i] * a_conj                # Σ s a*  (Y, Eq. 9)
            self.RA += r[i] * a_conj                # Σ r a*  (Z, Eq. 10)
        self.n_frames += s.shape[0]
        beat.tick("sums")
        beat.done(f"{self.n_frames} frames summed so far")

    def solve(self):
        """
        Compute the IRS² frequency dependent weights α and β from the sums.

        Uses Eqs. 13-14 of the IRS² paper, in this implementation's notation (see
        the class docstring), with the apodizing filter ``self.f``::

            D = AA − f² RA·RA* / RR
            α = (SA − f² SR·RA / RR) / D
            β = f (SR·AA − SA·RA*) / (RR·D)

        Call after ``co_add`` has accumulated the training frames. Can be called
        again, for example after changing ``self.f``, and more frames can be added
        with ``co_add`` before solving again.

        Returns
        -------
        α, β : ndarray
            Complex weights for the reference amplifier and the interleaved
            reference pixels, shape ``(n_out, n_freq)``, complex64, on the same
            device as the sums. Also stored as ``self.α`` and ``self.β``.

        Raises
        ------
        RuntimeError
            If no frames have been accumulated yet.
        ValueError
            If ``self.f`` does not have shape ``(n_freq,)``.

        Notes
        -----
        1) ``self.f`` is a real array with one value per frequency of the real FFT,
           built in ``__init__`` from ``f_cut`` and ``f_width`` with
           ``rstools.lowpass_cosine``, and 0 at zero frequency. ``f = 1`` gives
           Eqs. 11-12, the weights without a filter; where ``f = 0``, the
           interleaved reference pixels are not used, so β = 0 and α = SA / AA. It is
           moved to the sums' device when solving.
        2) With ``apodize_alpha=True``, α is then multiplied by ``f`` too, so both
           weights roll off together and the correction is zero wherever ``f`` is.
           Use this when the reference amplifier is built from the interleaved
           reference pixels.
        3) The weights are solved in double precision, then stored as complex64 to
           match the float32 data they will be applied to.
        4) At frequencies with no reference-pixel power (RR = 0) or where the
           denominator D vanishes, the system has no solution; α and β are set to 0
           there rather than to NaN or infinity.
        5) IRS² algorithm: Rauscher, Arendt, Fixsen, et al. 2017, PASP, 129, 105003.
           GPU implementation by Bernard J. Rauscher, Principal Scientist, Rauscher
           Scientific LLC, assisted by AI (Claude and Gemini).
        """
        if self.n_frames == 0:
            raise RuntimeError("No frames accumulated: call co_add before solve.")

        xp = rs.get_backend(self.SS)
        if self.f.shape != (self.n_freq,):
            raise ValueError(f"self.f must have shape ({self.n_freq},), "
                             f"got {self.f.shape}.")
        self.f = xp.asarray(self.f, dtype=xp.float64)  # on the sums' device
        f = self.f
        f2 = f * f

        # Frequencies where the system can be solved
        has_r = self.RR > 0
        RR = xp.where(has_r, self.RR, 1.0)            # avoid dividing by zero
        RA2 = self.RA.real**2 + self.RA.imag**2         # RA·RA*, real
        D = self.AA - f2 * RA2 / RR                      # common denominator, real
        ok = has_r & (D > 1e-12 * self.AA)
        D = xp.where(ok, D, 1.0)

        α = (self.SA - f2 * self.SR * self.RA / RR) / D                    # Eq. 13
        β = f * (self.SR * self.AA - self.SA * self.RA.conj()) / (RR * D)  # Eq. 14

        if self.apodize_alpha:
            α = f * α  # same filter as β: no correction above the cutoff

        self.α = xp.where(ok, α, 0).astype(xp.complex64)
        self.β = xp.where(ok, β, 0).astype(xp.complex64)
        return self.α, self.β


def _rfft(x, xp):
    """
    Real FFT along the last axis, batched over all leading axes. CuPy's FFT on the
    GPU; SciPy's on the CPU, which keeps float32 as complex64 and uses every core.
    """
    if xp is np:
        return scipy.fft.rfft(x, axis=-1, workers=-1)
    return xp.fft.rfft(x, axis=-1)


class _Heartbeat:
    """
    Progress line for long-running steps: prints a label, then each step's name and
    elapsed time as it finishes, all on one line, then the total. On the GPU it
    waits for queued work to finish before timing each step, so the times are
    real; that waiting happens only when enabled.
    """

    def __init__(self, xp, enabled, label):
        self.xp, self.enabled = xp, enabled
        self.t0 = self.t = time.perf_counter()
        if enabled:
            print(label, end="", flush=True)

    def _now(self):
        if self.xp is not np:
            self.xp.cuda.get_current_stream().synchronize()
        return time.perf_counter()

    def tick(self, step):
        if self.enabled:
            now = self._now()
            print(f" {step} {now - self.t:.1f} s,", end="", flush=True)
            self.t = now

    def done(self, note=""):
        if self.enabled:
            total = self._now() - self.t0
            print(f" total {total:.1f} s" + (f"; {note}" if note else ""), flush=True)

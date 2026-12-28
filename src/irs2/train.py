import numpy as np
import scipy.fft
import rstools as rs

from .time_grid import to_time_grid

class Train:

    def __init__(self, n_sutr, n_out, s_mask, r_mask, s_tmask, r_tmask, fill_window=20.0):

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

        # IRS² sums (see pages 7–8 of the IRS² paper), accumulated over every frame
        # passed to co_add. Each is a function of frequency for each output: shape
        # (n_out, n_freq), where n_freq is the length of the real FFT of one frame's
        # time series on the uniform grid. R involves only the reference amplifier,
        # which is common to all outputs, so it has shape (1, n_freq) and broadcasts.
        # The arrays are created on the data's device on the first call to co_add
        # (see _allocate_sums). They accumulate in double precision: they are sums
        # over many frames, and solving for α and β takes differences of products of
        # them, which loses accuracy in float32.
        self.n_freq = self.s_tmask.size // 2 + 1  # Real FFT length of one frame
        self.n_frames = 0  # Number of frames summed so far
        self.N = None      # Real valued, Fourier domain, (n_out, n_freq)
        self.R = None      # Real valued, Fourier domain, (1, n_freq)
        self.P = None      # Real valued, Fourier domain, (n_out, n_freq)
        self.X = None      # Complex valued, Fourier domain, (n_out, n_freq)
        self.Y = None      # Complex valued, Fourier domain, (n_out, n_freq)
        self.Z = None      # Complex valued, Fourier domain, (n_out, n_freq)

        # IRS² frequency dependent weights, computed from the sums after training
        self.α = None # Complex valued, Fourier domain, (n_out, n_freq)
        self.β = None # Complex valued, Fourier domain, (n_out, n_freq)

        # IRS² apodizing filter
        self.f = None # Real valued, Fourier domain, (n_freq,)

    def _allocate_sums(self, xp):
        """
        Create the IRS² sums, filled with zeros, on the device of ``xp``. If they
        already exist on another device, move them instead, keeping what has been
        accumulated.
        """
        if self.N is None:
            shape = (self.n_out, self.n_freq)
            self.N = xp.zeros(shape, dtype=xp.float64)
            self.R = xp.zeros((1, self.n_freq), dtype=xp.float64)
            self.P = xp.zeros(shape, dtype=xp.float64)
            self.X = xp.zeros(shape, dtype=xp.complex128)
            self.Y = xp.zeros(shape, dtype=xp.complex128)
            self.Z = xp.zeros(shape, dtype=xp.complex128)
        elif rs.get_backend(self.N) is not xp:
            for name in ("N", "R", "P", "X", "Y", "Z"):
                setattr(self, name, xp.asarray(rs.to_cpu(getattr(self, name))))

    def co_add(self, data_cube):

        # Are we using GPU or CPU
        xp = rs.get_backend(data_cube)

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
        if self.N is None or rs.get_backend(self.N) is not xp:
            self._allocate_sums(xp)

        # Number of rows, needed later to find each sample's row neighbors
        ny = data_cube.shape[1]

        # Compute deviations from line fits sampling up-the-ramp. This functionality is
        # built into Λ. It contains a linear modeling matrix that operates directly
        # on the data. 
        Δ = data_cube - xp.einsum('ij,jkl->ikl', self.Λ.M, data_cube)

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

        # Both Δ_s and Δ_r have strong 1/f noise in the last axis. We want to find
        # outliers in data that have had the 1/f filtered out. Then, mark these outliers by
        # setting them equal to NaN in the input arrays. We also want to flag one pixel before
        # and after each outlier and one pixel one row above and one row below each outlier.
        Δ_s[rs.flag_outliers(Δ_s, row_len=Δ_s.shape[-1] // ny)] = xp.nan
        Δ_r[rs.flag_outliers(Δ_r, row_len=Δ_r.shape[-1] // ny)] = xp.nan

        # Turn Δ_s and Δ_r into real time series on the uniform time grid, with NaN
        # in every gap: the other kind of pixel, the clocking overheads, and the
        # flagged outliers. These gaps are filled later by Fourier interpolation.
        Δ_s = to_time_grid(Δ_s, self.s_tmask)  # (nz, n_out, grid length)
        Δ_r = to_time_grid(Δ_r, self.r_tmask)

        # Fill all the NaNs with a Gaussian-weighted average of the nearby valid
        # samples, as a starting point for iterative Fourier interpolation. STUB:
        # for now, 12/28, we will use these fill values to get it working. We will
        # implement Fourier interpolation as an upgrade.
        Δ_s = self.gauss_fill.fill(Δ_s) # Δ_s.shape = (nz, n_out, 688128)
        Δ_r = self.gauss_fill.fill(Δ_r) # Δ_s.shape = (nz, n_out, 688128)

        # IRS² uses the reference amplifier (AKA channel or output) an interleaved reference
        # pixels. If the clocking pattern does not provide the reference output, use
        # an average of the interleaved reference pixels to track common mode.
        Δ_a = xp.mean(Δ_r, axis=1, keepdims=True)

        # In the IRS² paper, we named the normal, science pixels, "n". The interleaved
        # reference pixels were, "p". The reference output/amplifier was, "r". For this
        # implementation, we map the names:
        # n ==> Δ_s for "science" pixels deviations,
        # p ==> Δ_r for interleaved "reference" pixels deviations, and
        # r ==> Δ_a for reference "amplifier" deviations.
        #
        # Fourier transform every frame of every output along time, all in one batched
        # real FFT per array (complex64 for float32 data). The originals are freed as
        # soon as they are transformed, to keep peak memory down.
        n = _rfft(Δ_s, xp); del Δ_s  # (nz, n_out, n_freq)
        ρ = _rfft(Δ_r, xp); del Δ_r  # (nz, n_out, n_freq)
        r = _rfft(Δ_a, xp); del Δ_a  # (nz, 1, n_freq)

        # Accumulate the IRS² sums over the frames (Eqs. 5-10 of the IRS² paper),
        # one frame at a time so the temporary products stay one frame in size.
        # Products are formed in single precision and added into the double
        # precision sums.
        #   N = Σ n n*,  R = Σ r r*,  P = Σ ρ ρ*     (real)
        #   X = Σ n ρ*,  Y = Σ n r*,  Z = Σ ρ r*     (complex)
        for i in range(n.shape[0]):
            r_conj = r[i].conj()
            self.N += n[i].real**2 + n[i].imag**2
            self.R += r[i].real**2 + r[i].imag**2
            self.P += ρ[i].real**2 + ρ[i].imag**2
            self.X += n[i] * ρ[i].conj()
            self.Y += n[i] * r_conj
            self.Z += ρ[i] * r_conj
        self.n_frames += n.shape[0]


def _rfft(x, xp):
    """
    Real FFT along the last axis, batched over all leading axes. CuPy's FFT on the
    GPU; SciPy's on the CPU, which keeps float32 as complex64 and uses every core.
    """
    if xp is np:
        return scipy.fft.rfft(x, axis=-1, workers=-1)
    return xp.fft.rfft(x, axis=-1)

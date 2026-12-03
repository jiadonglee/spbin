"""ZGR23 attenuation and a distance-dependent Edenhofer dust prior."""

from functools import lru_cache, partial
from pathlib import Path

import numpy as np
from scipy.special import log_ndtr


@lru_cache(maxsize=1)
def _curve_table():
    table = np.loadtxt(Path(__file__).parent / "models" / "extinction_curve.txt")
    return table[:, 0], np.log(table[:, 0]), np.log(table[:, 1])


def extinction_curve(wavelength_um):
    """Optical depth per ZGR23 E; log interpolation of the published curve.

    Beyond W2, continue the W1--W2 power-law slope to the SPHEREx edge.
    Broadband coefficients are evaluated at their catalogue wavelengths.
    """
    grid, log_wave, log_curve = _curve_table()
    wave = np.asarray(wavelength_um, float) * 1000
    if np.any(~np.isfinite(wave)) or np.any(wave < grid[0] - 1e-4):
        raise ValueError("extinction curve requires wavelengths >= 0.392 micron")
    result = np.interp(np.log(wave), log_wave, log_curve)
    slope = (log_curve[-1] - log_curve[-2]) / (log_wave[-1] - log_wave[-2])
    result = np.where(wave > grid[-1],
                      log_curve[-1] + slope * (np.log(wave) - log_wave[-1]), result)
    return np.exp(result)


def transmission(wavelength_um, extinction):
    """Shared foreground attenuation exp(-E * k_lambda), with E >= 0."""
    if not np.isfinite(extinction) or extinction < 0:
        raise ValueError("extinction must be a finite nonnegative ZGR23 E")
    return np.exp(-extinction * extinction_curve(wavelength_um))


class EdenhoferPrior:
    """Nonnegative Gaussian approximation to integrated map extinction E.

    Reuse one instance across targets. The default loads posterior samples
    from an existing dustmaps installation; no map is downloaded. sigma=
    explicitly replaces the map width, allowing a mean-only query object.
    """

    def __init__(self, query=None, *, sigma=None):
        if sigma is not None and (not np.isfinite(sigma) or sigma <= 0):
            raise ValueError("sigma must be a positive width in ZGR23 E")
        if query is None:
            from dustmaps.edenhofer2023 import Edenhofer2023Query

            query = Edenhofer2023Query(integrated=True, load_samples=sigma is None)
        if not query.integrated:
            raise ValueError("Edenhofer query must use integrated=True")
        if sigma is None and query.n_samples is None:
            raise ValueError("integrated map uncertainty requires load_samples=True or explicit sigma=")
        self.query = query
        self.sigma = sigma

    def moments(self, ra, dec, distance_pc):
        """Mean and width at ICRS degrees and the trial distance in pc."""
        coords = _coordinates(ra, dec, distance_pc)
        mean = float(np.asarray(self.query(coords, mode="mean")).item())
        sigma = self.sigma if self.sigma is not None else float(
            np.asarray(self.query(coords, mode="std")).item())
        return _validated_moments(mean, sigma)

    @staticmethod
    def penalty(extinction, mean, sigma):
        """-2 log p(E|distance), omitting only the constant log(2pi).

        Retain width and E>=0 normalization when the fitted distance moves.
        """
        if not np.isfinite(extinction) or extinction < 0:
            return np.inf
        return ((extinction - mean) / sigma)**2 + 2*np.log(sigma) + 2*log_ndtr(mean / sigma)


def _coordinates(ra, dec, distance_pc):
    import astropy.units as u
    from astropy.coordinates import SkyCoord

    ra, dec, distance_pc = np.broadcast_arrays(ra, dec, distance_pc)
    return SkyCoord(ra=ra * u.deg, dec=dec * u.deg,
                    distance=distance_pc * u.pc, frame="icrs")


def _valid(mean, sigma):
    return np.isfinite(mean) & (mean >= 0) & np.isfinite(sigma) & (sigma > 0)


def _validated_moments(mean, sigma):
    if not _valid(mean, sigma):
        raise ValueError("Edenhofer prior has no support at this position/distance or no positive width")
    return mean, sigma


def _native_edenhofer(prior):
    # Custom priors and subclasses may implement different interpolation or
    # only accept scalar inputs. Keep their original call path.
    if type(prior) is not EdenhoferPrior:
        return False
    if type(prior.query).__module__ != "dustmaps.edenhofer2023":
        return False
    from dustmaps.edenhofer2023 import Edenhofer2023Query

    return type(prior.query) is Edenhofer2023Query


def _reduce_edenhofer(values, fixed_sigma, has_samples):
    if has_samples:
        mean = values.mean(axis=-1)
        sigma = values.std(axis=-1) if fixed_sigma is None else fixed_sigma
    else:
        mean, sigma = values, fixed_sigma
    return mean, np.broadcast_to(sigma, np.shape(mean))


def _edenhofer_values(prior, ra, dec, distances):
    coords = _coordinates(ra, dec, distances)
    has_samples = prior.query.n_samples is not None
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(prior.query(coords, mode="samples" if has_samples else "mean"))


def _dust_moments_batch(prior, ra, dec, distances):
    """Mean/width on pre-existing grids; invalid nodes are marked with NaNs."""
    distances = np.asarray(distances, float)
    if _native_edenhofer(prior):
        mean, width = _reduce_edenhofer(_edenhofer_values(prior, ra, dec, distances),
                                        prior.sigma, prior.query.n_samples is not None)
        valid = _valid(mean, width)
        return np.where(valid, mean, np.nan), np.where(valid, width, np.nan)
    mean, width = np.full(distances.shape, np.nan), np.full(distances.shape, np.nan)
    for i, d in np.ndenumerate(distances):
        try:
            mean[i], width[i] = prior.moments(ra, dec, d)
        except ValueError:
            pass
    return mean, width


def _sightline_moments(prior, ra, dec):
    """Prepare a fast scalar query at one sky position without approximating
    the distance dependence of the posterior mean or width.

    Dustmaps interpolates ln(E) for each posterior sample linearly in
    distance between native radial centers, then exponentiates. Two interior
    evaluations per interval recover that line without sampling the
    potentially unsupported endpoints. Reduce the interpolated samples,
    not interpolated moments, so the distance-dependent width is retained.
    """
    direct = partial(prior.moments, ra, dec)
    if not _native_edenhofer(prior):
        return direct
    radii = prior.query.distances.to_value("pc")
    span = np.diff(radii)
    if len(radii) < 2 or not np.all(np.isfinite(span) & (span > 0)):
        return direct
    a = radii[:-1] + .25 * span
    b = radii[1:] - .25 * span
    raw = _edenhofer_values(prior, ra, dec, np.r_[a, b])
    if raw.shape[0] != 2 * len(span):
        return direct
    with np.errstate(divide="ignore", invalid="ignore"):
        left, right = np.split(np.log(raw), 2)
        slope = (right - left) * 2
    valid = np.isfinite(left) & np.isfinite(slope)
    if valid.ndim > 1:
        valid = valid.all(axis=-1)
    has_samples = prior.query.n_samples is not None

    def moments(distance):
        j = np.searchsorted(radii, distance, side="left") - 1
        if not 0 <= j < len(span) or not valid[j] or distance == radii[j+1]:
            return direct(distance)
        values = np.exp(left[j] + slope[j] * ((distance - a[j]) / span[j]))
        mean, width = _reduce_edenhofer(values, prior.sigma, has_samples)
        return _validated_moments(float(mean), float(width))

    return moments

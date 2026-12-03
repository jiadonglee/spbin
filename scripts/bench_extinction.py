"""Benchmark repeat fits with the actual dustmaps query implementation.

Run with OPENBLAS_NUM_THREADS=1 python scripts/bench_extinction.py.
By default use a deterministic small posterior-sample map in a temporary
directory. --map takes an optional installed Edenhofer posterior FITS file;
--ra/--dec/--parallax/--parallax-error can select a supported sightline.
Report map construction separately from fit time.
"""

import argparse
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from astropy.io import fits
from dustmaps.edenhofer2023 import Edenhofer2023Query

from spbin import SED, EdenhoferPrior, StellarModel, fit
from spbin.extinction import transmission


def make_map(path):
    rng = np.random.default_rng(42)
    edges = np.geomspace(65, 1250, 421)
    centers = np.sqrt(edges[:-1] * edges[1:])
    density = rng.lognormal(-7.5, .4, (12, len(centers), 12 * 8**2)).astype("float32")
    primary = fits.PrimaryHDU(density)
    primary.header.update(NSIDE=8, ORDERING="NESTED")

    def table(name, values):
        return fits.BinTableHDU.from_columns([fits.Column(name=name, format="D", array=values)])

    fits.HDUList([primary, table("radial pixel centers", centers),
                 table("radial pixel boundaries", edges)]).writeto(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", type=Path)
    parser.add_argument("--ra", type=float, default=30.)
    parser.add_argument("--dec", type=float, default=-10.)
    parser.add_argument("--parallax", type=float, default=8.)
    parser.add_argument("--parallax-error", type=float, default=.30)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--free-labels", action="store_true")
    parser.add_argument("--fixed-parallax", action="store_true")
    parser.add_argument("--backend", choices=("numpy", "jax-grid"), default="numpy")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        path = args.map
        if path is None:
            path = Path(tmp) / "samples.fits"
            make_map(path)
        start = perf_counter()
        dust = EdenhoferPrior(Edenhofer2023Query(str(path), integrated=True, load_samples=True))
        load_seconds = perf_counter() - start
        model = StellarModel()
        e, _ = dust.moments(args.ra, args.dec, 1000 / args.parallax)
        obs = model.evaluate(.75, .8, 5., 0.)["flux_10pc"]
        obs = obs * (args.parallax / 100)**2 * transmission(model.wavelength_um, e)
        sed = SED(obs, .02 * obs, np.arange(168) < 64, args.parallax, args.parallax_error,
                  metadata=dict(ra=args.ra, dec=args.dec))
        if args.backend == "jax-grid":
            from spbin._jax.fit import _dust_grid

            call = lambda: _dust_grid(dust, args.ra, args.dec, args.parallax, args.parallax_error,
                                     (max(-3., -args.parallax / args.parallax_error + 1e-6), 3.))
        else:
            call = lambda: fit(sed, model=model, extinction=None, dust_prior=dust,
                               fit_parallax=not args.fixed_parallax,
                               age_gyr=None if args.free_labels else 5.,
                               feh=None if args.free_labels else 0.)
        elapsed = []
        for _ in range(args.repeats):
            start = perf_counter()
            result = call()
            elapsed.append(perf_counter() - start)
        if args.backend == "numpy":
            keys = ("m1", "q", "extinction_e", "parallax_mas", "objective", "converged")
            result = {k: {x: result[k][x] for x in keys} for k in ("single", "binary")}
        else:
            result = dict(mean_sum=float(np.sum(result[1])), width_sum=float(np.sum(result[2])),
                          unsupported=int(np.sum(result[3])))
        print(json.dumps(dict(map_load_s=load_seconds, median_s=median(elapsed),
                              times_s=elapsed, result=result), indent=2))


if __name__ == "__main__":
    main()

"""Free air, Bouguer and complete Bouguer anomalies, and the reduction density.

Conventions (Hinze et al., 2005, Geophysics 70(4), J25 to J32):
* normal gravity: GRS80 Somigliana formula, second order height correction;
* atmospheric correction added to observed gravity;
* Bouguer: spherical cap to 166.735 km (Bullard A + B) or the infinite plate;
* terrain correction (Bullard C) from :mod:`terrain`.
With GNSS ellipsoidal heights the results are the "ellipsoidal" anomalies of
Hinze et al.; with levelled (sea level) heights the classical ones.

Density from the data itself:
* Nettleton (1939): the density for which the complete Bouguer anomaly is
  uncorrelated with station height (closed form: the covariance is linear in
  density).
* Parasnis (1952): least squares slope of the free air anomaly against the
  Bouguer effect per unit density (optionally with a planar regional).
Both assume the geological anomaly is not correlated with topography; where
the topography is itself geological (horsts, basins) they are biased.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .geodesy import atmospheric_correction, height_correction, normal_gravity
from .terrain import bouguer_plate, spherical_cap


@dataclass
class AnomalyInput:
    station: np.ndarray
    lon: np.ndarray
    lat: np.ndarray
    h: np.ndarray                 # station height used in the reduction (m)
    g: np.ndarray                 # observed gravity (mGal)
    x: Optional[np.ndarray] = None
    y: Optional[np.ndarray] = None
    tc_rock_unit: Optional[np.ndarray] = None
    tc_fill_unit: Optional[np.ndarray] = None
    water_density: float = 1.03


@dataclass
class AnomalyResult:
    columns: Dict[str, np.ndarray]
    density: float
    bouguer: str
    notes: List[str] = field(default_factory=list)

    def table(self):
        keys = list(self.columns)
        n = len(next(iter(self.columns.values())))
        return keys, [[self.columns[k][i] for k in keys] for i in range(n)]


def compute_anomalies(inp: AnomalyInput, density: float = 2.67, bouguer: str = "cap",
                      atmosphere: bool = True) -> AnomalyResult:
    """All corrections and anomalies (mGal) per station."""
    gamma0 = normal_gravity(inp.lat)
    dgh = height_correction(inp.lat, inp.h)
    atm = atmospheric_correction(inp.h) if atmosphere else np.zeros_like(inp.h)
    faa = inp.g + atm - (gamma0 + dgh)
    plate = bouguer_plate(inp.h, density)
    cap = spherical_cap(inp.h, density) if bouguer == "cap" else plate
    sba = faa - plate
    cols = {
        "station": np.asarray(inp.station, dtype=object),
        "longitude": inp.lon, "latitude": inp.lat, "height": inp.h,
        "g_observed": inp.g, "normal_gravity": gamma0, "free_air_corr": -dgh, "atmospheric_corr": atm,
        "free_air_anomaly": faa, "bouguer_plate": plate, "simple_bouguer_anomaly": sba,
    }
    if inp.x is not None:
        cols = {"station": cols.pop("station"), "x": inp.x, "y": inp.y, **cols}
    notes = []
    if bouguer == "cap":
        cols["bullard_b"] = -(cap - plate)
        cols["spherical_bouguer_anomaly"] = faa - cap
    if inp.tc_rock_unit is not None:
        fill = inp.tc_fill_unit if inp.tc_fill_unit is not None else 0.0
        tc = density * inp.tc_rock_unit + (density - inp.water_density) * fill
        cols["terrain_corr"] = tc
        cols["complete_bouguer_anomaly"] = faa - cap + tc
    else:
        notes.append("No terrain correction: the complete Bouguer anomaly is not computed.")
    return AnomalyResult(cols, density, bouguer, notes)


@dataclass
class DensityEstimate:
    method: str
    density: float
    sigma: float
    detail: Dict[str, object]


def _bouguer_unit(inp: AnomalyInput, bouguer: str):
    """Bouguer effect minus terrain correction per unit density, and the constant water part."""
    b1 = spherical_cap(inp.h, 1.0) if bouguer == "cap" else bouguer_plate(inp.h, 1.0)
    tc1 = inp.tc_rock_unit if inp.tc_rock_unit is not None else 0.0
    fill1 = inp.tc_fill_unit if inp.tc_fill_unit is not None else np.zeros_like(inp.h)
    X = b1 - tc1 - fill1                       # CBA(rho) = FAA - rho * X - rho_w * fill1
    c0 = inp.water_density * fill1
    return X, c0


def nettleton(inp: AnomalyInput, bouguer: str = "cap", atmosphere: bool = True,
              densities=np.arange(1.80, 3.201, 0.01)) -> DensityEstimate:
    base = compute_anomalies(inp, 1.0, bouguer, atmosphere).columns["free_air_anomaly"]
    X, c0 = _bouguer_unit(inp, bouguer)
    ok = np.isfinite(base) & np.isfinite(X) & np.isfinite(inp.h)
    h, f, X, c0 = inp.h[ok], base[ok], X[ok], c0[ok]
    cov = lambda a, b: np.mean((a - a.mean()) * (b - b.mean()))
    rho = (cov(f, h) + cov(-c0, h)) / cov(X, h)
    curve = []
    for d in densities:
        cba = f - d * X - c0
        curve.append(float(np.corrcoef(cba, h)[0, 1]))
    # sensitivity: bootstrap spread
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(300):
        i = rng.integers(0, len(h), len(h))
        den = cov(X[i], h[i])
        if den != 0:
            boots.append((cov(f[i], h[i]) + cov(-c0[i], h[i])) / den)
    return DensityEstimate("Nettleton", float(rho), float(np.std(boots)) if boots else np.nan,
                           dict(densities=np.asarray(densities), correlation=np.array(curve), n=int(ok.sum())))


def parasnis(inp: AnomalyInput, bouguer: str = "cap", atmosphere: bool = True,
             regional: str = "constant") -> DensityEstimate:
    """FAA - rho_w fill = rho X + regional; regional 'constant' or 'plane' (needs x, y)."""
    faa = compute_anomalies(inp, 1.0, bouguer, atmosphere).columns["free_air_anomaly"]
    X, c0 = _bouguer_unit(inp, bouguer)
    y = faa - c0                     # CBA = FAA - rho X - c0 = regional  ->  FAA - c0 = rho X + regional
    cols = [X, np.ones_like(X)]
    if regional == "plane":
        if inp.x is None or inp.y is None:
            raise ValueError("A planar regional needs station coordinates")
        xs = (inp.x - np.nanmean(inp.x)) / 1000.0
        ys = (inp.y - np.nanmean(inp.y)) / 1000.0
        cols += [xs, ys]
    A = np.column_stack(cols)
    ok = np.all(np.isfinite(A), axis=1) & np.isfinite(y)
    A, yy = A[ok], y[ok]
    coef, *_ = np.linalg.lstsq(A, yy, rcond=None)
    resid = yy - A @ coef
    dof = max(len(yy) - A.shape[1], 1)
    s2 = np.sum(resid ** 2) / dof
    cov = s2 * np.linalg.inv(A.T @ A)
    r2 = 1.0 - np.sum(resid ** 2) / np.sum((yy - yy.mean()) ** 2)
    y_local = yy - A[:, 2:] @ coef[2:] if A.shape[1] > 2 else yy
    return DensityEstimate("Parasnis", float(coef[0]), float(np.sqrt(cov[0, 0])),
                           dict(x=A[:, 0], y=yy, y_local=y_local, intercept=float(coef[1]), r2=float(r2),
                                n=int(ok.sum()),
                                regional=regional, rms=float(np.sqrt(s2))))

"""3D prism forward modelling (one_prism.m, multi_prism.m, gravity_modeling.m,
magnetic_modeling.m).

Vectorised port of the closed-form expressions of Mendonca and Meguid used by
Potensoft (right rectangular prisms, optionally rotated about the vertical
axis, uniform density and magnetisation).

Frame of the formulas: x north, y east, z down.  The public API works in map
coordinates (easting, northing) and converts.

Units
-----
* lengths in km (Potensoft) or m (``length_unit='m'``)
* density contrast in g/cm3 -> gz in mGal
* gravity gradients (gzx, gzy, gzz) in Eotvos (1 E = 0.1 mGal/km; Potensoft's
  numbers were mGal/km)
* magnetisation in A/m -> field components and total-field anomaly in nT
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Iterable, List

import numpy as np

from .grid import Grid

G_SI = 6.674e-11
DEG = np.pi / 180.0


@dataclass
class Prism:
    """A right rectangular prism in map coordinates."""

    east: float          # centre easting
    north: float         # centre northing
    size_east: float     # extent along easting (before rotation)
    size_north: float    # extent along northing (before rotation)
    top: float           # depth to top (positive down)
    bottom: float        # depth to bottom
    density: float = 0.0          # g/cm3 contrast
    magnetization: float = 0.0    # A/m
    mag_inc: float = 90.0         # deg
    mag_dec: float = 0.0          # deg
    rotation: float = 0.0         # deg, clockwise from north, about the centre
    name: str = ""
    color: str = ""

    def validate(self):
        if self.size_east <= 0 or self.size_north <= 0:
            raise ValueError(f"prism {self.name or ''}: sizes must be positive")
        if not self.bottom > self.top:
            raise ValueError(f"prism {self.name or ''}: bottom must be deeper than top")

    def corners(self):
        """Plan-view corner coordinates (east, north) as a closed polygon."""
        hx, hy = self.size_east / 2.0, self.size_north / 2.0
        local = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy], [-hx, -hy]])
        t = self.rotation * DEG
        # clockwise rotation in map view
        rot = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
        pts = local @ rot.T
        return pts[:, 0] + self.east, pts[:, 1] + self.north

    def to_dict(self):
        return asdict(self)


@dataclass
class PrismModel:
    prisms: List[Prism] = field(default_factory=list)
    field_inc: float = 55.0
    field_dec: float = 4.0
    length_unit: str = "km"
    name: str = "model"
    # observation grid
    xmin: float = 0.0
    xmax: float = 10.0
    ymin: float = 0.0
    ymax: float = 10.0
    nx: int = 51
    ny: int = 51
    height: float = 0.0       # observation elevation above z = 0 (positive up)

    def to_dict(self):
        d = asdict(self)
        d["prisms"] = [p.to_dict() for p in self.prisms]
        return d

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        prisms = [Prism(**p) for p in d.pop("prisms", [])]
        return cls(prisms=prisms, **d)


def _prism_fields(xn, ye, zobs, p: Prism, finc, fdec, components):
    """Fields of one prism at observation points (north, east, depth arrays)."""
    fac = DEG
    xc, yc = p.north, p.east
    x1, x2 = xc - p.size_north / 2.0, xc + p.size_north / 2.0
    y1, y2 = yc - p.size_east / 2.0, yc + p.size_east / 2.0
    z1, z2 = p.top, p.bottom
    teta = p.rotation * fac
    sinc, sdec = p.mag_inc * fac, p.mag_dec * fac
    cm1 = np.cos(sinc) * np.cos(sdec - teta)
    cm2 = np.cos(sinc) * np.sin(sdec - teta)
    cm3 = np.sin(sinc)
    fi, fd = finc * fac, fdec * fac
    cf1 = np.cos(fi) * np.cos(fd - teta)
    cf2 = np.cos(fi) * np.sin(fd - teta)
    cf3 = np.sin(fi)
    f1t, f2t, f3t = cm2 * cf3 + cm3 * cf2, cm1 * cf3 + cm3 * cf1, cm1 * cf2 + cm2 * cf1
    f4t, f5t, f6t = cm1 * cf1, cm2 * cf2, cm3 * cf3
    cf1x, cf2x = np.cos(-teta), np.sin(-teta)
    f1x, f2x, f3x, f4x, f5x = cm3 * cf2x, cm3 * cf1x, cm1 * cf2x + cm2 * cf1x, cm1 * cf1x, cm2 * cf2x
    cf1y, cf2y = np.cos(90 * fac - teta), np.sin(90 * fac - teta)
    f1y, f2y, f3y, f4y, f5y = cm3 * cf2y, cm3 * cf1y, cm1 * cf2y + cm2 * cf1y, cm1 * cf1y, cm2 * cf2y
    f1z, f2z, f6z = cm2, cm1, cm3

    ct, st = np.cos(teta), np.sin(teta)
    xb = xc + ct * (xn - xc) + st * (ye - yc)
    yb = yc - st * (xn - xc) + ct * (ye - yc)
    xx = (xb - x1, xb - x2)
    yy = (yb - y1, yb - y2)
    zz = (zobs - z1, zobs - z2)
    sgn = (-1.0, 1.0)
    acc = {k: np.zeros_like(xn, dtype=float) for k in ("tt", "tx", "ty", "tz", "gz", "gzx", "gzy", "gzz")}
    want_mag = any(c in components for c in ("tt", "tx", "ty", "tz"))
    want_grav = any(c in components for c in ("gz", "gzx", "gzy", "gzz"))
    def half_log_ratio(s, q2, r):
        """0.5 ln((r - s)/(r + s)) evaluated without cancellation (q2 = r^2 - s^2 > 0)."""
        out = np.empty_like(s)
        pos = s >= 0
        out[pos] = 0.5 * np.log(q2[pos]) - np.log(r[pos] + s[pos])
        neg = ~pos
        out[neg] = np.log(r[neg] - s[neg]) - 0.5 * np.log(q2[neg])
        return out

    with np.errstate(divide="ignore", invalid="ignore"):
        for k in range(2):
            for j in range(2):
                for i in range(2):
                    X, Y, Z = xx[i], yy[j], zz[k]
                    ijk = sgn[i] * sgn[j] * sgn[k]
                    rr = np.sqrt(X * X + Y * Y + Z * Z)
                    ag1 = half_log_ratio(X, Y * Y + Z * Z, rr)
                    ag2 = half_log_ratio(Y, X * X + Z * Z, rr)
                    # 0.5 ln((r-z)/(r+z)) = ln(r - z) - 0.5 ln(x^2 + y^2); the second term does
                    # not depend on the z corner and cancels in the corner sum, so it is dropped.
                    # This removes the log(0) the MATLAB code hit at nodes above prism corners.
                    ag3 = np.log(rr - Z)
                    ag4 = np.arctan((Y * Z) / (X * rr))
                    ag5 = np.arctan((X * Z) / (Y * rr))
                    ag6 = np.arctan((X * Y) / (Z * rr))
                    # X = 0 or Y = 0 (a node above a prism face): the +-pi/2 jump of these
                    # terms cancels between the two z corners, so 0 is the exact limit.
                    ag4[~np.isfinite(ag4)] = 0.0
                    ag5[~np.isfinite(ag5)] = 0.0
                    if want_mag:
                        acc["tt"] += ijk * (f1t * ag1 + f2t * ag2 + f3t * ag3 + f4t * ag4 + f5t * ag5 + f6t * ag6)
                        acc["tx"] += ijk * (f1x * ag1 + f2x * ag2 + f3x * ag3 + f4x * ag4 + f5x * ag5)
                        acc["ty"] += ijk * (f1y * ag1 + f2y * ag2 + f3y * ag3 + f4y * ag4 + f5y * ag5)
                        acc["tz"] += ijk * (f1z * ag1 + f2z * ag2 + f6z * ag6)
                    if want_grav:
                        acc["gz"] += ijk * (X * ag2 + Y * ag1 + Z * ag6)
                        acc["gzx"] += ijk * (cf1x * ag2 + cf2x * ag1)
                        acc["gzy"] += ijk * (cf1y * ag2 + cf2y * ag1)
                        acc["gzz"] += ijk * ag6
    return acc


COMPONENT_INFO = {
    "tt": ("Total field anomaly", "nT"),
    "tx": ("Magnetic X (north)", "nT"),
    "ty": ("Magnetic Y (east)", "nT"),
    "tz": ("Magnetic Z (down)", "nT"),
    "gz": ("Gravity gz", "mGal"),
    "gzx": ("Gravity gradient gzx", "E"),
    "gzy": ("Gravity gradient gzy", "E"),
    "gzz": ("Gravity gradient gzz", "E"),
}


def prism_fields(easting, northing, height, prisms: Iterable[Prism], field_inc=90.0, field_dec=0.0,
                 components=("gz", "tt"), length_unit="km") -> dict:
    """Compute fields of prisms at observation points.

    ``easting``, ``northing`` arrays (any shape) and observation ``height``
    above z = 0 (positive up).  Returns dict component -> array.
    """
    e = np.asarray(easting, dtype=float)
    n = np.asarray(northing, dtype=float)
    e, n = np.broadcast_arrays(e, n)
    zobs = np.full(e.shape, -float(height))
    total = {c: np.zeros(e.shape) for c in components}
    scale_len = 1.0 if length_unit == "km" else 1e-3
    for p in prisms:
        p.validate()
        if p.top + float(height) <= 0:
            raise ValueError("the observation surface must lie above every prism top "
                             "(top + observation height > 0)")
        acc = _prism_fields(n, e, zobs, p, field_inc, field_dec, components)
        smag = p.magnetization * 100.0                      # A/m -> nT (mu0/4pi * 1e9)
        dns_gz = p.density * 1000.0 * G_SI * 1e5 * 1e3 * scale_len   # g/cc, km -> mGal  (= 6.674 rho)
        dns_gg = p.density * 1000.0 * G_SI * 1e9            # -> Eotvos
        for c in components:
            if c in ("tt", "tx", "ty", "tz"):
                total[c] += acc[c] * smag
            elif c == "gz":
                total[c] += acc[c] * dns_gz
            else:
                total[c] += acc[c] * dns_gg
    return total


def model_grids(model: PrismModel, components=("gz",)) -> dict:
    """Evaluate a :class:`PrismModel` on its observation grid; returns component -> Grid."""
    x = np.linspace(model.xmin, model.xmax, int(model.nx))
    y = np.linspace(model.ymin, model.ymax, int(model.ny))
    E, N = np.meshgrid(x, y)
    res = prism_fields(E, N, model.height, model.prisms, model.field_inc, model.field_dec,
                       components, model.length_unit)
    out = {}
    for c, arr in res.items():
        title, unit = COMPONENT_INFO[c]
        out[c] = Grid(arr, model.xmin, model.xmax, model.ymin, model.ymax,
                      name=f"{model.name}_{c}", units=unit)
    return out

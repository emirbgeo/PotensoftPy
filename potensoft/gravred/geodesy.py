"""Reference ellipsoid, normal gravity and map projections (GRS80).

Normal gravity: Somigliana closed formula with the GRS80 constants (Moritz,
2000, Geodetic Reference System 1980, Journal of Geodesy 74, 128 to 133).
Normal gravity above the ellipsoid: second order series of Heiskanen and
Moritz (1967), the "height correction" used by Hinze et al. (2005).
Transverse Mercator: Krueger series to third order in n (sub millimetre in a
UTM zone), forward and inverse.
"""
from __future__ import annotations

import numpy as np

# GRS80 (Moritz 2000)
A = 6378137.0
F = 1.0 / 298.257222101
B = A * (1.0 - F)
E2 = 0.00669438002290
GAMMA_E = 9.7803267715          # m/s2, normal gravity at the equator
GAMMA_P = 9.8321863685          # m/s2, normal gravity at the pole
M_RATIO = 0.00344978600308      # omega^2 a^2 b / GM
MGAL = 1e5                      # m/s2 -> mGal
G_NEWTON = 6.67430e-11          # CODATA 2018
R_MEAN = 6371000.0              # mean earth radius used for spherical cap and terrain geometry
HAYFORD_RADIUS = 166735.0       # outer radius of Hayford zone O (m)


def normal_gravity(lat_deg) -> np.ndarray:
    """GRS80 normal gravity on the ellipsoid (mGal), Somigliana closed form."""
    phi = np.radians(np.asarray(lat_deg, float))
    c2, s2 = np.cos(phi) ** 2, np.sin(phi) ** 2
    return (A * GAMMA_E * c2 + B * GAMMA_P * s2) / np.sqrt(A * A * c2 + B * B * s2) * MGAL


def height_correction(lat_deg, h) -> np.ndarray:
    """Normal gravity at ellipsoidal height h minus normal gravity on the ellipsoid (mGal, negative upward).

    gamma_h - gamma_0 = -2 gamma_0 / a (1 + f + m - 2 f sin^2 phi) h + 3 gamma_0 h^2 / a^2
    (Heiskanen and Moritz 1967).  The free air correction is minus this value.
    """
    phi = np.radians(np.asarray(lat_deg, float))
    h = np.asarray(h, float)
    g0 = normal_gravity(lat_deg)
    return -2.0 * g0 / A * (1.0 + F + M_RATIO - 2.0 * F * np.sin(phi) ** 2) * h + 3.0 * g0 * h * h / (A * A)


def atmospheric_correction(h) -> np.ndarray:
    """Atmospheric correction (mGal) to ADD to observed gravity, h in metres (Hinze et al. 2005)."""
    h = np.asarray(h, float)
    return 0.874 - 9.9e-5 * h + 3.56e-9 * h * h


# ----------------------------------------------------------------- transverse Mercator
_N = F / (2.0 - F)
_AR = A / (1.0 + _N) * (1.0 + _N ** 2 / 4.0 + _N ** 4 / 64.0)
_ALPHA = (_N / 2 - 2 * _N ** 2 / 3 + 5 * _N ** 3 / 16, 13 * _N ** 2 / 48 - 3 * _N ** 3 / 5, 61 * _N ** 3 / 240)
_BETA = (_N / 2 - 2 * _N ** 2 / 3 + 37 * _N ** 3 / 96, _N ** 2 / 48 + _N ** 3 / 15, 17 * _N ** 3 / 480)
_DELTA = (2 * _N - 2 * _N ** 2 / 3 - 2 * _N ** 3, 7 * _N ** 2 / 3 - 8 * _N ** 3 / 5, 56 * _N ** 3 / 15)


def tm_forward(lon_deg, lat_deg, lon0_deg, k0=0.9996, false_e=500000.0, false_n=0.0):
    """Geographic (GRS80) to transverse Mercator easting, northing (m)."""
    lat = np.radians(np.asarray(lat_deg, float))
    dl = np.radians(np.asarray(lon_deg, float) - lon0_deg)
    c = 2.0 * np.sqrt(_N) / (1.0 + _N)
    t = np.sinh(np.arctanh(np.sin(lat)) - c * np.arctanh(c * np.sin(lat)))
    xi = np.arctan2(t, np.cos(dl))
    eta = np.arctanh(np.sin(dl) / np.sqrt(1.0 + t * t))
    e = eta.copy()
    n = xi.copy()
    for j, a in enumerate(_ALPHA, 1):
        e += a * np.cos(2 * j * xi) * np.sinh(2 * j * eta)
        n += a * np.sin(2 * j * xi) * np.cosh(2 * j * eta)
    return false_e + k0 * _AR * e, false_n + k0 * _AR * n


def tm_inverse(easting, northing, lon0_deg, k0=0.9996, false_e=500000.0, false_n=0.0):
    """Transverse Mercator easting, northing (m) to geographic lon, lat (degrees, GRS80)."""
    xi = (np.asarray(northing, float) - false_n) / (k0 * _AR)
    eta = (np.asarray(easting, float) - false_e) / (k0 * _AR)
    xp, ep = xi.copy(), eta.copy()
    for j, b in enumerate(_BETA, 1):
        xp -= b * np.sin(2 * j * xi) * np.cosh(2 * j * eta)
        ep -= b * np.cos(2 * j * xi) * np.sinh(2 * j * eta)
    chi = np.arcsin(np.sin(xp) / np.cosh(ep))
    lat = chi.copy()
    for j, d in enumerate(_DELTA, 1):
        lat += d * np.sin(2 * j * chi)
    lon = lon0_deg + np.degrees(np.arctan2(np.sinh(ep), np.cos(xp)))
    return lon, np.degrees(lat)


class CRS:
    """Coordinate reference of station or grid coordinates.

    kind: 'geographic' (x = longitude, y = latitude, degrees),
          'utm' (zone 1..60, north True/False), or
          'tm' (central meridian, scale factor, false easting, false northing),
    all on the GRS80 / WGS84 ellipsoid (ITRF, TUREF, WGS84 agree to well under a metre).
    """

    def __init__(self, kind="geographic", zone=36, north=True, lon0=33.0, k0=1.0,
                 false_e=500000.0, false_n=0.0):
        self.kind = kind
        self.zone, self.north = int(zone), bool(north)
        self.lon0, self.k0, self.false_e, self.false_n = float(lon0), float(k0), float(false_e), float(false_n)

    @classmethod
    def utm(cls, zone, north=True):
        return cls("utm", zone=zone, north=north)

    @classmethod
    def tm3(cls, lon0):
        """Turkish 3 degree TM (central meridians 27, 30, 33, ..., scale 1, false easting 500 km)."""
        return cls("tm", lon0=lon0, k0=1.0, false_e=500000.0, false_n=0.0)

    def params(self):
        if self.kind == "utm":
            return (-183.0 + 6.0 * self.zone, 0.9996, 500000.0, 0.0 if self.north else 10000000.0)
        return (self.lon0, self.k0, self.false_e, self.false_n)

    def to_geographic(self, x, y):
        if self.kind == "geographic":
            return np.asarray(x, float), np.asarray(y, float)
        return tm_inverse(x, y, *self.params())

    def from_geographic(self, lon, lat):
        if self.kind == "geographic":
            return np.asarray(lon, float), np.asarray(lat, float)
        return tm_forward(lon, lat, *self.params())

    def describe(self) -> str:
        if self.kind == "geographic":
            return "Geographic longitude and latitude (WGS84 / GRS80)"
        if self.kind == "utm":
            return f"UTM zone {self.zone}{'N' if self.north else 'S'} (WGS84 / GRS80)"
        return (f"Transverse Mercator, central meridian {self.lon0:g}, scale {self.k0:g}, "
                f"false easting {self.false_e:g}, false northing {self.false_n:g}")

    def to_dict(self):
        return dict(kind=self.kind, zone=self.zone, north=self.north, lon0=self.lon0, k0=self.k0,
                    false_e=self.false_e, false_n=self.false_n)

    @classmethod
    def from_dict(cls, d):
        return cls(**d)


def angular_distance(lon1, lat1, lon2, lat2) -> np.ndarray:
    """Great circle angle (radians) on the sphere, haversine form."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dl = np.radians(np.asarray(lon2, float) - lon1)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def radii_of_curvature(lat_deg):
    """Meridian (M) and prime vertical (N) radii of curvature of GRS80, metres."""
    s2 = np.sin(np.radians(lat_deg)) ** 2
    w = np.sqrt(1.0 - E2 * s2)
    return A * (1.0 - E2) / w ** 3, A / w

"""
Planetary Positions Module
==========================
Computes planetary positions and house cusps.
Primary engine   : Swiss Ephemeris (pyswisseph) when installed.
Fallback engine  : Analytical Keplerian ephemeris calculation (pure Python / math)
                   ensuring full standalone operation on systems without C compilers.

Zodiac System : Tropical
House System  : Placidus / Equal (fallback)
Time Standard : UTC internally; local time must be converted before calling.
"""

import datetime
import math
from typing import Dict, List, Optional, Tuple

try:
    import swisseph as swe
    SWISSEPH_AVAILABLE = True
except ImportError:
    SWISSEPH_AVAILABLE = False

from src.astrology.zodiac import longitude_to_sign, longitude_to_degree_in_sign


# Swiss Ephemeris planet IDs
_PLANET_IDS = {
    "Sun":     0,   # swe.SUN
    "Moon":    1,   # swe.MOON
    "Mercury": 2,   # swe.MERCURY
    "Venus":   3,   # swe.VENUS
    "Mars":    4,   # swe.MARS
    "Jupiter": 5,   # swe.JUPITER
    "Saturn":  6,   # swe.SATURN
    "Uranus":  7,   # swe.URANUS
    "Neptune": 8,   # swe.NEPTUNE
    "Pluto":   9,   # swe.PLUTO
}


def _datetime_to_jd(dt: datetime.datetime) -> float:
    """Convert a UTC datetime to Julian Day number."""
    if SWISSEPH_AVAILABLE:
        return swe.julday(
            dt.year, dt.month, dt.day,
            dt.hour + dt.minute / 60.0 + dt.second / 3600.0
        )
    else:
        # Standard astronomical Julian Day calculation
        y, m = dt.year, dt.month
        d = dt.day + (dt.hour + dt.minute / 60.0 + dt.second / 3600.0) / 24.0
        if m <= 2:
            y -= 1
            m += 12
        a = math.floor(y / 100)
        b = 2 - a + math.floor(a / 4)
        jd = math.floor(365.25 * (y + 4716)) + math.floor(30.6001 * (m + 1)) + d + b - 1524.5
        return jd


def _keplerian_fallback_positions(jd: float) -> Dict[str, dict]:
    """
    Pure Python analytical Keplerian ephemeris approximation.
    Computes tropical ecliptic longitude for the 10 planetary bodies
    relative to J2000.0 epoch (JD 2451545.0).
    """
    d = jd - 2451545.0  # days since J2000.0

    # 1. Sun
    # Mean anomaly and ecliptic longitude
    L_sun = (280.460 + 0.9856474 * d) % 360.0
    g_sun = math.radians((357.528 + 0.9856003 * d) % 360.0)
    lon_sun = (L_sun + 1.915 * math.sin(g_sun) + 0.020 * math.sin(2 * g_sun)) % 360.0

    # 2. Moon
    # Mean longitude and perturbations
    L_moon = (218.316 + 13.176396 * d) % 360.0
    M_moon = math.radians((134.963 + 13.064993 * d) % 360.0)
    F_moon = math.radians((93.272 + 13.229350 * d) % 360.0)
    lon_moon = (L_moon + 6.289 * math.sin(M_moon) - 1.274 * math.sin(M_moon - 2 * g_sun)
                + 0.658 * math.sin(2 * g_sun) - 0.214 * math.sin(2 * M_moon)
                - 0.186 * math.sin(g_sun) - 0.114 * math.sin(2 * F_moon)) % 360.0

    # 3. Inner & Outer Planets (mean orbital elements + heliocentric to geocentric mapping)
    planets_elements = {
        # name: (period_days, base_L_deg, eccentricity, approx_pert)
        "Mercury": (87.969, 252.2509, 0.2056, 1.49),
        "Venus":   (224.701, 181.9798, 0.0068, 0.77),
        "Mars":    (686.980, 355.4330, 0.0934, 10.6),
        "Jupiter": (4332.589, 34.3515, 0.0485, 5.5),
        "Saturn":  (10759.22, 50.0774, 0.0555, 6.3),
        "Uranus":  (30685.4, 314.055, 0.0463, 2.5),
        "Neptune": (60189.0, 304.349, 0.0095, 1.2),
        "Pluto":   (90560.0, 238.929, 0.2488, 3.8),
    }

    positions = {
        "Sun": {
            "longitude": round(lon_sun, 4),
            "sign": longitude_to_sign(lon_sun),
            "degree": round(longitude_to_degree_in_sign(lon_sun), 2),
        },
        "Moon": {
            "longitude": round(lon_moon, 4),
            "sign": longitude_to_sign(lon_moon),
            "degree": round(longitude_to_degree_in_sign(lon_moon), 2),
        }
    }

    for p_name, (period, base_L, ecc, pert) in planets_elements.items():
        # Heliocentric mean longitude
        mean_lon = (base_L + (360.0 / period) * d) % 360.0
        M = math.radians(mean_lon)
        # Equation of center
        eq_center = math.degrees(2 * ecc * math.sin(M))
        true_lon = (mean_lon + eq_center) % 360.0
        
        # Approximate geocentric longitude by vector addition with Sun
        # Geocentric angle adjustment
        diff = math.radians(true_lon - lon_sun)
        geo_lon = (true_lon + pert * math.sin(diff)) % 360.0

        positions[p_name] = {
            "longitude": round(geo_lon, 4),
            "sign": longitude_to_sign(geo_lon),
            "degree": round(longitude_to_degree_in_sign(geo_lon), 2),
        }

    return positions


def compute_planetary_positions(
    dt_utc: datetime.datetime,
) -> Dict[str, dict]:
    """
    Compute the ecliptic longitude of the 10 major planets at the given
    UTC datetime.
    """
    jd = _datetime_to_jd(dt_utc)

    if SWISSEPH_AVAILABLE:
        swe.set_ephe_path(None)
        positions = {}
        for planet_name, planet_id in _PLANET_IDS.items():
            result, _flag = swe.calc_ut(jd, planet_id)
            lon = result[0]
            positions[planet_name] = {
                "longitude": round(lon, 4),
                "sign": longitude_to_sign(lon),
                "degree": round(longitude_to_degree_in_sign(lon), 2),
            }
        return positions
    else:
        return _keplerian_fallback_positions(jd)


def compute_houses_and_ascendant(
    dt_utc: datetime.datetime,
    latitude: float,
    longitude: float,
    house_system: str = "P",     # P = Placidus
) -> Tuple[float, str, List[float]]:
    """
    Compute house cusps and the Ascendant.
    """
    jd = _datetime_to_jd(dt_utc)

    if SWISSEPH_AVAILABLE:
        swe.set_ephe_path(None)
        cusps, ascmc = swe.houses(jd, latitude, longitude, house_system.encode())
        asc_lon = ascmc[0]
        asc_sign = longitude_to_sign(asc_lon)
        house_cusps = list(cusps[:12])
        return asc_lon, asc_sign, house_cusps
    else:
        # Analytical Sidereal Time & Ascendant calculation
        # Greenwich Mean Sidereal Time (GMST) in degrees:
        d = jd - 2451545.0
        gmst = (280.46061837 + 360.98564736629 * d) % 360.0
        # Local Sidereal Time (LST)
        lst = (gmst + longitude) % 360.0
        ramc = math.radians(lst)
        eps = math.radians(23.4393)  # Obliquity of the ecliptic
        phi = math.radians(latitude)

        # Ascendant calculation formula:
        # tan(ASC) = -cos(RAMC) / (sin(RAMC) * cos(eps) + tan(phi) * sin(eps))
        y = -math.cos(ramc)
        x = math.sin(ramc) * math.cos(eps) + math.tan(phi) * math.sin(eps)
        asc_rad = math.atan2(y, x)
        asc_lon = (math.degrees(asc_rad) + 360.0) % 360.0
        asc_sign = longitude_to_sign(asc_lon)

        # Equal / Approximate house cusps anchored on Ascendant
        house_cusps = [(asc_lon + i * 30.0) % 360.0 for i in range(12)]
        return asc_lon, asc_sign, house_cusps


def planet_in_house(planet_lon: float, house_cusps: List[float]) -> int:
    """
    Determine which house a planet falls in given the 12 cusp longitudes.
    Returns house number 1-12.
    """
    for i in range(12):
        cusp_start = house_cusps[i]
        cusp_end = house_cusps[(i + 1) % 12]
        if cusp_start < cusp_end:
            if cusp_start <= planet_lon < cusp_end:
                return i + 1
        else:
            # wraps around 0°
            if planet_lon >= cusp_start or planet_lon < cusp_end:
                return i + 1
    return 1  # fallback

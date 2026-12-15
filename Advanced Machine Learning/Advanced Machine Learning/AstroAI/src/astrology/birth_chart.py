"""
Birth Chart Module
==================
Orchestrates the generation of a complete birth chart from user-supplied
birth details.  Handles timezone conversion, geocoding, and graceful
degradation when optional services (Swiss Ephemeris, geocoding) are
unavailable.
"""

import datetime
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from src.astrology.planetary_positions import (
    SWISSEPH_AVAILABLE,
    compute_houses_and_ascendant,
    compute_planetary_positions,
    planet_in_house,
)
from src.astrology.zodiac import (
    compute_element_distribution,
    compute_modality_distribution,
    get_element,
    get_modality,
    get_planet_symbol,
    get_sign_symbol,
    longitude_to_sign,
)


# ── Bundled city database (fallback when geocoding API is unavailable) ─────
# Latitude (+ N), Longitude (+ E), timezone name
CITY_COORDS = {
    "new york": (40.7128, -74.0060, "America/New_York"),
    "los angeles": (34.0522, -118.2437, "America/Los_Angeles"),
    "chicago": (41.8781, -87.6298, "America/Chicago"),
    "london": (51.5074, -0.1278, "Europe/London"),
    "paris": (48.8566, 2.3522, "Europe/Paris"),
    "berlin": (52.5200, 13.4050, "Europe/Berlin"),
    "tokyo": (35.6762, 139.6503, "Asia/Tokyo"),
    "sydney": (-33.8688, 151.2093, "Australia/Sydney"),
    "mumbai": (19.0760, 72.8777, "Asia/Kolkata"),
    "delhi": (28.7041, 77.1025, "Asia/Kolkata"),
    "new delhi": (28.6139, 77.2090, "Asia/Kolkata"),
    "bangalore": (12.9716, 77.5946, "Asia/Kolkata"),
    "chennai": (13.0827, 80.2707, "Asia/Kolkata"),
    "kolkata": (22.5726, 88.3639, "Asia/Kolkata"),
    "hyderabad": (17.3850, 78.4867, "Asia/Kolkata"),
    "pune": (18.5204, 73.8567, "Asia/Kolkata"),
    "ahmedabad": (23.0225, 72.5714, "Asia/Kolkata"),
    "jaipur": (26.9124, 75.7873, "Asia/Kolkata"),
    "dubai": (25.2048, 55.2708, "Asia/Dubai"),
    "singapore": (1.3521, 103.8198, "Asia/Singapore"),
    "beijing": (39.9042, 116.4074, "Asia/Shanghai"),
    "shanghai": (31.2304, 121.4737, "Asia/Shanghai"),
    "moscow": (55.7558, 37.6173, "Europe/Moscow"),
    "toronto": (43.6532, -79.3832, "America/Toronto"),
    "cairo": (30.0444, 31.2357, "Africa/Cairo"),
    "sao paulo": (-23.5505, -46.6333, "America/Sao_Paulo"),
    "mexico city": (19.4326, -99.1332, "America/Mexico_City"),
    "lagos": (6.5244, 3.3792, "Africa/Lagos"),
    "istanbul": (41.0082, 28.9784, "Europe/Istanbul"),
    "bangkok": (13.7563, 100.5018, "Asia/Bangkok"),
    "kuala lumpur": (3.1390, 101.6869, "Asia/Kuala_Lumpur"),
    "rome": (41.9028, 12.4964, "Europe/Rome"),
    "madrid": (40.4168, -3.7038, "Europe/Madrid"),
    "amsterdam": (52.3676, 4.9041, "Europe/Amsterdam"),
    "lisbon": (38.7223, -9.1393, "Europe/Lisbon"),
    "vienna": (48.2082, 16.3738, "Europe/Vienna"),
    "zurich": (47.3769, 8.5417, "Europe/Zurich"),
    "seoul": (37.5665, 126.9780, "Asia/Seoul"),
    "jakarta": (-6.2088, 106.8456, "Asia/Jakarta"),
    "nairobi": (-1.2921, 36.8219, "Africa/Nairobi"),
    "cape town": (-33.9249, 18.4241, "Africa/Johannesburg"),
    "buenos aires": (-34.6037, -58.3816, "America/Argentina/Buenos_Aires"),
    "lima": (-12.0464, -77.0428, "America/Lima"),
    "bogota": (4.7110, -74.0721, "America/Bogota"),
    "vancouver": (49.2827, -123.1207, "America/Vancouver"),
    "san francisco": (37.7749, -122.4194, "America/Los_Angeles"),
    "seattle": (47.6062, -122.3321, "America/Los_Angeles"),
    "boston": (42.3601, -71.0589, "America/New_York"),
    "houston": (29.7604, -95.3698, "America/Chicago"),
    "dallas": (32.7767, -96.7970, "America/Chicago"),
    "atlanta": (33.7490, -84.3880, "America/New_York"),
    "miami": (25.7617, -80.1918, "America/New_York"),
    "denver": (39.7392, -104.9903, "America/Denver"),
    "phoenix": (33.4484, -112.0740, "America/Phoenix"),
    "honolulu": (21.3069, -157.8583, "Pacific/Honolulu"),
}


@dataclass
class BirthChartResult:
    """Container for the complete birth chart output."""
    planets: Dict[str, dict] = field(default_factory=dict)
    ascendant_longitude: Optional[float] = None
    ascendant_sign: Optional[str] = None
    house_cusps: List[float] = field(default_factory=list)
    planet_houses: Dict[str, int] = field(default_factory=dict)
    element_distribution: Dict[str, int] = field(default_factory=dict)
    modality_distribution: Dict[str, int] = field(default_factory=dict)
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    timezone_name: Optional[str] = None
    utc_datetime: Optional[datetime.datetime] = None
    warnings: List[str] = field(default_factory=list)
    error: Optional[str] = None

    def to_dict(self) -> dict:
        """Convert birth chart to a flat dictionary for ML inference."""
        data = {
            "ascendant_sign": self.ascendant_sign or "Aries",
            "element_distribution": self.element_distribution,
            "modality_distribution": self.modality_distribution,
        }
        for p, pos in self.planets.items():
            key_name = f"{p.lower()}_sign"
            data[key_name] = pos.get("sign", "Aries")
            house_key = f"{p.lower()}_house"
            data[house_key] = self.planet_houses.get(p, 1)

        # Elements and modalities counts
        for el, cnt in self.element_distribution.items():
            data[f"{el.lower()}_count"] = cnt
        for mod, cnt in self.modality_distribution.items():
            data[f"{mod.lower()}_count"] = cnt

        # Dominant element & modality (derived categorical features expected by ML pipeline)
        elem_dist = self.element_distribution
        mod_dist = self.modality_distribution
        data["dominant_element"] = max(elem_dist, key=elem_dist.get) if elem_dist else "Fire"
        data["dominant_modality"] = max(mod_dist, key=mod_dist.get) if mod_dist else "Cardinal"

        # Relational aspect features (derived numerical features expected by ML pipeline)
        sun_sign = data.get("sun_sign", "Aries")
        moon_sign = data.get("moon_sign", "Cancer")
        venus_sign = data.get("venus_sign", "Libra")
        mars_sign = data.get("mars_sign", "Aries")
        data["sun_moon_same_element"] = int(get_element(sun_sign) == get_element(moon_sign))
        data["venus_mars_same_element"] = int(get_element(venus_sign) == get_element(mars_sign))

        return data


def geocode_city(city_name: str) -> Optional[tuple]:
    """
    Resolve a city name to (latitude, longitude, timezone_name).
    Uses the built-in city database.  Returns None if not found.
    """
    key = city_name.strip().lower()
    return CITY_COORDS.get(key, None)


def local_to_utc(
    birth_date: datetime.date,
    birth_time: datetime.time,
    tz_name: str,
) -> datetime.datetime:
    """
    Convert local birth date/time to UTC using the timezone name.
    Falls back to treating it as UTC if pytz/zoneinfo is unavailable.
    """
    try:
        # Python 3.9+
        import zoneinfo
        tz = zoneinfo.ZoneInfo(tz_name)
        local_dt = datetime.datetime.combine(birth_date, birth_time, tzinfo=tz)
        utc_dt = local_dt.astimezone(datetime.timezone.utc).replace(tzinfo=None)
        return utc_dt
    except Exception:
        pass

    try:
        import pytz
        tz = pytz.timezone(tz_name)
        local_dt = datetime.datetime.combine(birth_date, birth_time)
        local_dt = tz.localize(local_dt)
        utc_dt = local_dt.astimezone(pytz.utc).replace(tzinfo=None)
        return utc_dt
    except Exception:
        pass

    # Fallback: treat as UTC
    return datetime.datetime.combine(birth_date, birth_time)


def generate_birth_chart(
    birth_date: datetime.date,
    birth_time: Optional[datetime.time] = None,
    city: Optional[str] = None,
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
    timezone_name: Optional[str] = None,
) -> BirthChartResult:
    """
    Generate a complete birth chart.

    Parameters
    ----------
    birth_date   : date of birth
    birth_time   : time of birth (optional; noon UTC used if missing)
    city         : birthplace city name (for geocoding)
    latitude     : manual latitude override
    longitude    : manual longitude override
    timezone_name: manual timezone override (e.g. 'Asia/Kolkata')

    Returns
    -------
    BirthChartResult with planetary positions, houses (when possible),
    and element/modality distributions.
    """
    result = BirthChartResult()

    # ── Swiss Ephemeris check ─────────────────────────────────────────
    if not SWISSEPH_AVAILABLE:
        result.warnings.append(
            "Swiss Ephemeris (pyswisseph) is not installed. "
            "Using pure-Python Keplerian analytical ephemeris calculation."
        )

    # ── Resolve location ──────────────────────────────────────────────
    if latitude is not None and longitude is not None:
        result.latitude = latitude
        result.longitude = longitude
        result.timezone_name = timezone_name or "UTC"
    elif city:
        geo = geocode_city(city)
        if geo:
            result.latitude, result.longitude, result.timezone_name = geo
        else:
            result.warnings.append(
                f"City '{city}' not found in the built-in database. "
                "Using UTC and no house/ascendant calculation. "
                "You can enter latitude, longitude, and timezone manually."
            )
    else:
        result.warnings.append(
            "No birthplace provided. House positions and Ascendant "
            "cannot be calculated. Planetary sign positions are still valid."
        )

    # ── Time handling ─────────────────────────────────────────────────
    if birth_time is None:
        birth_time = datetime.time(12, 0, 0)  # noon
        result.warnings.append(
            "Birth time not provided – using 12:00 noon. "
            "Moon position and houses may be inaccurate."
        )

    if result.timezone_name and result.timezone_name != "UTC":
        utc_dt = local_to_utc(birth_date, birth_time, result.timezone_name)
    else:
        utc_dt = datetime.datetime.combine(birth_date, birth_time)
    result.utc_datetime = utc_dt

    # ── Planetary positions ───────────────────────────────────────────
    try:
        result.planets = compute_planetary_positions(utc_dt)
    except Exception as e:
        result.error = f"Failed to compute planetary positions: {e}"
        return result

    # ── Houses & Ascendant ────────────────────────────────────────────
    if result.latitude is not None and result.longitude is not None:
        try:
            asc_lon, asc_sign, cusps = compute_houses_and_ascendant(
                utc_dt, result.latitude, result.longitude
            )
            result.ascendant_longitude = round(asc_lon, 4)
            result.ascendant_sign = asc_sign
            result.house_cusps = cusps

            # Determine which house each planet falls in
            for planet_name, pdata in result.planets.items():
                result.planet_houses[planet_name] = planet_in_house(
                    pdata["longitude"], cusps
                )
        except Exception as e:
            result.warnings.append(f"Could not compute houses/Ascendant: {e}")

    # ── Element & modality distributions ──────────────────────────────
    signs = [p["sign"] for p in result.planets.values()]
    result.element_distribution = compute_element_distribution(signs)
    result.modality_distribution = compute_modality_distribution(signs)

    return result

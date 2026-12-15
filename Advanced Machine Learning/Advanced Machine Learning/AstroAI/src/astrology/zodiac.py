"""
Zodiac Module
=============
Provides zodiac sign calculation, element/modality lookups, and
astrology symbol mappings.

Zodiac System: Tropical (Western Astrology)
  - Signs are defined by the ecliptic longitude of the Sun relative
    to the vernal equinox, divided into 12 equal 30° arcs.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from config import ZODIAC_SIGNS, ELEMENTS, MODALITIES

# Unicode symbols for zodiac signs
ZODIAC_SYMBOLS = {
    "Aries": "♈", "Taurus": "♉", "Gemini": "♊", "Cancer": "♋",
    "Leo": "♌", "Virgo": "♍", "Libra": "♎", "Scorpio": "♏",
    "Sagittarius": "♐", "Capricorn": "♑", "Aquarius": "♒", "Pisces": "♓",
}

# Planet symbols
PLANET_SYMBOLS = {
    "Sun": "☉", "Moon": "☽", "Mercury": "☿", "Venus": "♀",
    "Mars": "♂", "Jupiter": "♃", "Saturn": "♄", "Uranus": "♅",
    "Neptune": "♆", "Pluto": "♇",
}

# Ruling planets for each sign
RULING_PLANETS = {
    "Aries": "Mars", "Taurus": "Venus", "Gemini": "Mercury",
    "Cancer": "Moon", "Leo": "Sun", "Virgo": "Mercury",
    "Libra": "Venus", "Scorpio": "Pluto", "Sagittarius": "Jupiter",
    "Capricorn": "Saturn", "Aquarius": "Uranus", "Pisces": "Neptune",
}


def longitude_to_sign(longitude: float) -> str:
    """
    Convert ecliptic longitude (0-360°) to its zodiac sign.
    Each sign spans exactly 30° in the tropical system.
    """
    sign_index = int(longitude // 30) % 12
    return ZODIAC_SIGNS[sign_index]


def longitude_to_degree_in_sign(longitude: float) -> float:
    """Return the degree within the sign (0–29.99…)."""
    return longitude % 30


def get_element(sign: str) -> str:
    """Return the element (Fire / Earth / Air / Water) for a sign."""
    for element, signs in ELEMENTS.items():
        if sign in signs:
            return element
    return "Unknown"


def get_modality(sign: str) -> str:
    """Return the modality (Cardinal / Fixed / Mutable) for a sign."""
    for modality, signs in MODALITIES.items():
        if sign in signs:
            return modality
    return "Unknown"


def get_sign_symbol(sign: str) -> str:
    """Return the unicode symbol for a zodiac sign."""
    return ZODIAC_SYMBOLS.get(sign, "?")


def get_planet_symbol(planet: str) -> str:
    """Return the unicode symbol for a planet."""
    return PLANET_SYMBOLS.get(planet, "?")


def get_ruling_planet(sign: str) -> str:
    """Return the ruling planet of a zodiac sign."""
    return RULING_PLANETS.get(sign, "Unknown")


def compute_element_distribution(sign_list: list) -> dict:
    """
    Given a list of zodiac signs (e.g. planetary placements),
    return the count of each element.
    """
    dist = {"Fire": 0, "Earth": 0, "Air": 0, "Water": 0}
    for sign in sign_list:
        element = get_element(sign)
        if element in dist:
            dist[element] += 1
    return dist


def compute_modality_distribution(sign_list: list) -> dict:
    """
    Given a list of zodiac signs, return the count of each modality.
    """
    dist = {"Cardinal": 0, "Fixed": 0, "Mutable": 0}
    for sign in sign_list:
        mod = get_modality(sign)
        if mod in dist:
            dist[mod] += 1
    return dist

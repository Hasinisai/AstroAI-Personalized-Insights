"""
Unit Tests for Astrology Calculation Modules
"""

import pytest
import datetime
from src.astrology.zodiac import (
    longitude_to_sign,
    longitude_to_degree_in_sign,
    get_element,
    get_modality,
    get_ruling_planet,
)
from src.astrology.birth_chart import generate_birth_chart


def test_longitude_to_sign():
    assert longitude_to_sign(0.0) == "Aries"
    assert longitude_to_sign(15.5) == "Aries"
    assert longitude_to_sign(30.0) == "Taurus"
    assert longitude_to_sign(60.0) == "Gemini"
    assert longitude_to_sign(90.0) == "Cancer"
    assert longitude_to_sign(120.0) == "Leo"
    assert longitude_to_sign(150.0) == "Virgo"
    assert longitude_to_sign(180.0) == "Libra"
    assert longitude_to_sign(210.0) == "Scorpio"
    assert longitude_to_sign(240.0) == "Sagittarius"
    assert longitude_to_sign(270.0) == "Capricorn"
    assert longitude_to_sign(300.0) == "Aquarius"
    assert longitude_to_sign(330.0) == "Pisces"
    assert longitude_to_sign(359.9) == "Pisces"


def test_longitude_to_degree_in_sign():
    assert round(longitude_to_degree_in_sign(15.5), 2) == 15.5
    assert round(longitude_to_degree_in_sign(45.5), 2) == 15.5
    assert round(longitude_to_degree_in_sign(30.0), 2) == 0.0


def test_elements_and_modalities():
    assert get_element("Aries") == "Fire"
    assert get_element("Taurus") == "Earth"
    assert get_element("Gemini") == "Air"
    assert get_element("Cancer") == "Water"

    assert get_modality("Aries") == "Cardinal"
    assert get_modality("Taurus") == "Fixed"
    assert get_modality("Gemini") == "Mutable"


def test_ruling_planets():
    assert get_ruling_planet("Aries") == "Mars"
    assert get_ruling_planet("Leo") == "Sun"
    assert get_ruling_planet("Cancer") == "Moon"


def test_generate_birth_chart():
    chart = generate_birth_chart(
        birth_date=datetime.date(1998, 5, 15),
        birth_time=datetime.time(14, 30),
        city="London",
    )
    assert chart is not None
    assert chart.planets["Sun"]["sign"] == "Taurus"
    assert chart.ascendant_sign in [
        "Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo",
        "Libra", "Scorpio", "Sagittarius", "Capricorn", "Aquarius", "Pisces"
    ]
    assert len(chart.planets) >= 7
    d = chart.to_dict()
    assert "sun_sign" in d
    assert "element_distribution" in d
    assert "modality_distribution" in d

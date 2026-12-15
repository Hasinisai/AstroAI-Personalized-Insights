"""
Interpretation Module
=====================
Generates four structured, chart-grounded interpretation sections:
  - Personality Analysis
  - Career Guidance
  - Relationship Analysis
  - Personalized Advice

All interpretations are deterministic given the same chart data
(no random selection).  Every field uses only features that are
actually present in the chart dictionary.

DISCLAIMER: These interpretations are synthetic educational content for
entertainment and academic demonstration purposes only.  They are NOT
scientifically validated predictions.
"""

from typing import Dict, List, Optional, Any

from src.astrology.zodiac import get_element, get_modality, get_ruling_planet


# ─────────────────────────────────────────────────────────────────────────────
# Lookup tables
# ─────────────────────────────────────────────────────────────────────────────

ELEMENT_TRAITS = {
    "Fire":  "enthusiasm, initiative, and bold self-expression",
    "Earth": "practicality, reliability, and grounded determination",
    "Air":   "intellectual curiosity, sociability, and adaptability",
    "Water": "emotional depth, intuition, and empathy",
}

ELEMENT_STRENGTHS = {
    "Fire":  ["natural leadership", "courageous action", "inspiring others", "creative drive"],
    "Earth": ["dependability", "attention to detail", "long-term planning", "resourcefulness"],
    "Air":   ["clear communication", "open-mindedness", "networking", "analytical thinking"],
    "Water": ["deep empathy", "emotional intelligence", "intuitive insight", "nurturing others"],
}

ELEMENT_CHALLENGES = {
    "Fire":  ["impatience", "burnout from overcommitment", "impulsive decisions"],
    "Earth": ["resistance to change", "over-caution", "difficulty delegating"],
    "Air":   ["difficulty committing", "overthinking", "emotional detachment"],
    "Water": ["over-sensitivity", "difficulty setting boundaries", "escapist tendencies"],
}

MODALITY_TRAITS = {
    "Cardinal": "initiating and leadership-oriented",
    "Fixed":    "persistent and stability-seeking",
    "Mutable":  "flexible and change-embracing",
}

MODALITY_WORK_STYLE = {
    "Cardinal": "You prefer to initiate projects and take charge of direction.",
    "Fixed":    "You excel at seeing long projects through to completion.",
    "Mutable":  "You adapt quickly and thrive in varied, evolving environments.",
}

SIGN_PERSONALITY = {
    "Aries":       ("assertive and pioneering", "courage and initiative", "impatience with slow progress"),
    "Taurus":      ("steady and determined", "reliability and persistence", "resistance to sudden change"),
    "Gemini":      ("curious and communicative", "versatility and wit", "difficulty with deep focus"),
    "Cancer":      ("nurturing and perceptive", "loyalty and emotional intelligence", "moodiness under stress"),
    "Leo":         ("confident and expressive", "charisma and generosity", "need for recognition"),
    "Virgo":       ("analytical and service-oriented", "precision and helpfulness", "self-critical tendencies"),
    "Libra":       ("diplomatic and fair-minded", "cooperation and aesthetic sense", "indecisiveness under pressure"),
    "Scorpio":     ("intense and investigative", "depth of focus and resilience", "difficulty trusting others"),
    "Sagittarius": ("optimistic and expansive", "vision and love of learning", "overextending commitments"),
    "Capricorn":   ("disciplined and ambitious", "strategic thinking and endurance", "over-seriousness"),
    "Aquarius":    ("innovative and independent", "original thinking and humanitarianism", "emotional detachment"),
    "Pisces":      ("imaginative and empathetic", "creativity and compassion", "susceptibility to overwhelm"),
}

SIGN_CAREER = {
    "Aries":       ["entrepreneurship", "competitive sports", "military or emergency services", "sales"],
    "Taurus":      ["finance", "architecture", "agriculture", "culinary arts", "real estate"],
    "Gemini":      ["journalism", "teaching", "marketing", "public relations", "technology"],
    "Cancer":      ["healthcare", "social work", "hospitality", "real estate", "early childhood education"],
    "Leo":         ["performing arts", "management", "politics", "luxury brands", "coaching"],
    "Virgo":       ["healthcare", "data analysis", "editing", "environmental services", "research"],
    "Libra":       ["law", "diplomacy", "design", "counselling", "fashion"],
    "Scorpio":     ["psychology", "investigative work", "medicine", "finance", "research"],
    "Sagittarius": ["education", "travel and tourism", "publishing", "philosophy", "international business"],
    "Capricorn":   ["corporate leadership", "engineering", "government", "accounting", "project management"],
    "Aquarius":    ["technology", "social activism", "science", "innovation", "community organizing"],
    "Pisces":      ["arts", "music", "spiritual services", "healthcare", "film and photography"],
}

SIGN_RELATIONSHIP = {
    "Aries":       ("direct and passionate", "genuine enthusiasm and protectiveness", "slow down and listen actively"),
    "Taurus":      ("loyal and affectionate", "steadiness and dependability", "embrace occasional spontaneity"),
    "Gemini":      ("playful and communicative", "stimulating conversation and adaptability", "build emotional depth"),
    "Cancer":      ("devoted and nurturing", "deep empathy and commitment", "guard against over-attachment"),
    "Leo":         ("warm and generous", "loyalty and romantic flair", "make space for a partner's needs"),
    "Virgo":       ("attentive and supportive", "reliability and genuine care", "relax perfectionist expectations"),
    "Libra":       ("harmonious and romantic", "fairness and social grace", "practise expressing personal needs"),
    "Scorpio":     ("intensely loyal and perceptive", "depth and transformative connection", "build trust incrementally"),
    "Sagittarius": ("adventurous and honest", "shared exploration and optimism", "honour commitments consistently"),
    "Capricorn":   ("steady and responsible", "long-term dedication and stability", "express warmth more openly"),
    "Aquarius":    ("egalitarian and original", "intellectual bond and freedom", "cultivate emotional intimacy"),
    "Pisces":      ("romantic and compassionate", "emotional attunement and creativity", "set healthy boundaries"),
}

VENUS_LOVE_STYLE = {
    "Fire":  "passionate and spontaneous — you love boldly and openly",
    "Earth": "sensual and loyal — you show love through consistent acts of care",
    "Air":   "intellectual and communicative — you value mental connection",
    "Water": "deeply emotional and intuitive — you seek soul-level bonding",
}

MARS_ASSERTION = {
    "Fire":  "direct and energetic, pursuing what you want without hesitation",
    "Earth": "steady and determined, building toward goals methodically",
    "Air":   "strategic and communicative, using reasoning to navigate conflict",
    "Water": "instinctual and emotion-driven, asserting needs through feeling",
}

MOON_EMOTIONAL_NEED = {
    "Fire":  "excitement, acknowledgement, and room to express yourself",
    "Earth": "security, consistency, and tangible support",
    "Air":   "stimulating conversation, freedom, and intellectual respect",
    "Water": "emotional safety, deep understanding, and closeness",
}

SATURN_DISCIPLINE = {
    "Aries":       "Starting projects and following them to completion",
    "Taurus":      "Letting go of excessive attachment to material security",
    "Gemini":      "Focusing communication and completing long-term study",
    "Cancer":      "Emotional independence and healthy family boundaries",
    "Leo":         "Sharing leadership and accepting constructive criticism",
    "Virgo":       "Practical skill-building over perfectionist delay",
    "Libra":       "Making decisions clearly without excessive deliberation",
    "Scorpio":     "Transforming power dynamics and releasing control",
    "Sagittarius": "Following through on philosophical commitments",
    "Capricorn":   "Ambition balanced with rest and personal relationships",
    "Aquarius":    "Grounding innovative ideas in practical action",
    "Pisces":      "Healthy boundaries between self and others' emotions",
}

MERCURY_COMM_STYLE = {
    "Fire":  "enthusiastic and persuasive — speak and write with energy",
    "Earth": "clear, methodical, and precise — excel at structured writing",
    "Air":   "quick, logical, and wide-ranging — natural in debate and dialogue",
    "Water": "intuitive and empathetic — communicate through feeling and imagery",
}

JUPITER_GROWTH = {
    "Fire":  "bold action, entrepreneurial risk, and leadership opportunities",
    "Earth": "practical investments, long-term professional development",
    "Air":   "education, networking, and idea-driven expansion",
    "Water": "creative and healing pursuits, emotional growth",
}


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _dominant(dist: dict) -> str:
    """Return the key with the highest count in a distribution dict."""
    if not dist:
        return "Unknown"
    return max(dist, key=dist.get)


def _bullet(items: List[str]) -> str:
    """Format a list as a markdown bulleted string."""
    return "\n".join(f"• {item}" for item in items)


def _get(chart: dict, key: str, fallback: str = "Unknown") -> str:
    """Safe getter that returns a fallback for None or missing values."""
    val = chart.get(key)
    return val if val and val != "Unknown" else fallback


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def generate_personality_analysis(chart: dict, prediction: Optional[dict] = None) -> dict:
    """
    Generate a structured personality analysis from birth-chart features.

    Parameters
    ----------
    chart      : flat chart dict (output of BirthChartResult.to_dict())
    prediction : optional dict from predict() — used as a secondary signal

    Returns
    -------
    dict with keys: summary, strengths, challenges, growth_suggestions
    """
    sun   = _get(chart, "sun_sign", "Aries")
    moon  = _get(chart, "moon_sign", "Cancer")
    asc   = chart.get("ascendant_sign")

    sun_el   = get_element(sun)
    moon_el  = get_element(moon)
    sun_mod  = get_modality(sun)
    ruler    = get_ruling_planet(sun)

    sun_desc, sun_strength, sun_challenge = SIGN_PERSONALITY.get(
        sun, ("expressive and unique", "natural authenticity", "finding direction")
    )
    moon_desc, _, _ = SIGN_PERSONALITY.get(
        moon, ("emotionally perceptive", "inner sensitivity", "emotional balance")
    )

    elem_dist = chart.get("element_distribution", {})
    dom_elem  = _get(chart, "dominant_element") or _dominant(elem_dist) or sun_el

    # Build summary paragraph
    asc_line = f" Your {asc} Ascendant shapes the first impression you make on the world." if asc else ""
    summary = (
        f"Your Sun in **{sun}** gives you a {sun_desc} quality, expressed through the "
        f"{ELEMENT_TRAITS.get(sun_el, sun_el)} of the {sun_el} element. "
        f"Your Moon in **{moon}** colours your inner life with {moon_desc} energy — "
        f"emotionally, you are drawn toward {ELEMENT_TRAITS.get(moon_el, moon_el)}."
        f"{asc_line} "
        f"Ruled by **{ruler}**, your {sun_mod} modality means you are {MODALITY_TRAITS.get(sun_mod, '')}."
    )

    # Strengths come from both Sun and dominant element
    strengths = [sun_strength] + ELEMENT_STRENGTHS.get(dom_elem, [])[:3]

    # Challenges from Sun sign and Moon element
    challenges = [sun_challenge] + ELEMENT_CHALLENGES.get(moon_el, [])[:2]

    # Growth suggestions
    growth = [
        f"Develop awareness of your {sun_el} tendency toward {ELEMENT_CHALLENGES.get(sun_el, [''])[0]}.",
        f"Nurture your {moon_el} emotional needs by seeking {MOON_EMOTIONAL_NEED.get(moon_el, 'balance')}.",
        f"Your {sun_mod} quality can be your greatest asset — channel it in direction rather than diffusion.",
        f"Work with your ruling planet {ruler}'s energy through consistent daily practice in its domain.",
    ]

    return {
        "summary": summary,
        "strengths": strengths,
        "challenges": challenges,
        "growth_suggestions": growth,
    }


def generate_career_guidance(chart: dict, prediction: Optional[dict] = None) -> dict:
    """
    Generate career guidance from birth-chart features and optional ML prediction.

    Returns
    -------
    dict with keys: work_style, strengths, career_fields, skills_to_develop, next_steps
    """
    sun     = _get(chart, "sun_sign", "Aries")
    mars    = _get(chart, "mars_sign", "Aries")
    saturn  = _get(chart, "saturn_sign", "Capricorn")
    mercury = _get(chart, "mercury_sign", "Gemini")
    jupiter = _get(chart, "jupiter_sign", "Sagittarius")

    sun_el  = get_element(sun)
    sun_mod = get_modality(sun)
    mars_el = get_element(mars)
    merc_el = get_element(mercury)
    jup_el  = get_element(jupiter)

    elem_dist = chart.get("element_distribution", {})
    dom_elem  = _get(chart, "dominant_element") or _dominant(elem_dist) or sun_el

    # Work style paragraph
    work_style = (
        f"{MODALITY_WORK_STYLE.get(sun_mod, '')} "
        f"Your {mars_el}-element Mars in {mars} drives your ambition with "
        f"{ELEMENT_TRAITS.get(mars_el, mars_el)} energy. "
        f"Saturn in {saturn} refines your discipline around: {SATURN_DISCIPLINE.get(saturn, 'consistent long-term effort')}."
    )

    # Professional strengths
    strengths = ELEMENT_STRENGTHS.get(dom_elem, [])[:3] + [
        f"Communication style: {MERCURY_COMM_STYLE.get(merc_el, 'clear and effective')}",
    ]

    # Career fields from Sun sign (primary) and dominant element
    sun_fields = SIGN_CAREER.get(sun, ["varied professional paths"])
    career_fields = sun_fields[:4]

    # Skills to develop
    skills = [
        f"Deepen your {merc_el}-element Mercury ({mercury}) communication strengths — "
        f"{MERCURY_COMM_STYLE.get(merc_el, 'written and verbal expression')}.",
        f"Leverage {jup_el}-element Jupiter ({jupiter}) for growth through {JUPITER_GROWTH.get(jup_el, 'expanding your professional network')}.",
        f"Address the Saturn in {saturn} lesson: {SATURN_DISCIPLINE.get(saturn, 'consistent long-term planning')}.",
    ]

    # Next steps
    next_steps = [
        f"Identify one project in {career_fields[0] if career_fields else 'your chosen field'} and commit to it for 90 days.",
        f"Build a portfolio or case study showcasing your {dom_elem}-element strengths.",
        "Find a mentor whose career aligns with one of your top fields and schedule a conversation.",
        f"Take one course or certification in {career_fields[1] if len(career_fields) > 1 else 'a complementary discipline'}.",
    ]

    # Incorporate ML prediction if available
    if prediction and prediction.get("predicted_category") == "Career":
        conf = prediction.get("confidence", 0)
        next_steps.insert(0,
            f"Your ML model aligns this chart most strongly with the Career archetype "
            f"({conf*100:.0f}% confidence) — a signal to prioritise professional development now."
        )

    return {
        "work_style": work_style,
        "strengths": strengths,
        "career_fields": career_fields,
        "skills_to_develop": skills,
        "next_steps": next_steps,
    }


def generate_relationship_analysis(chart: dict, prediction: Optional[dict] = None) -> dict:
    """
    Generate relationship guidance from birth-chart features.

    Returns
    -------
    dict with keys: communication_style, emotional_needs, strengths, areas_for_growth, suggestions
    """
    moon   = _get(chart, "moon_sign", "Cancer")
    venus  = _get(chart, "venus_sign", "Libra")
    mars   = _get(chart, "mars_sign", "Aries")
    sun    = _get(chart, "sun_sign", "Aries")

    moon_el  = get_element(moon)
    venus_el = get_element(venus)
    mars_el  = get_element(mars)
    sun_el   = get_element(sun)

    # Venus defines the love / attraction style
    venus_style, venus_strength, venus_growth = SIGN_RELATIONSHIP.get(
        venus, ("warm and sincere", "genuine affection", "deeper self-expression")
    )

    # Communication in relationships
    comm_style = (
        f"In relationships, your **{moon}** Moon seeks {MOON_EMOTIONAL_NEED.get(moon_el, 'emotional comfort')}. "
        f"You communicate {MERCURY_COMM_STYLE.get(get_element(_get(chart, 'mercury_sign', 'Gemini')), 'authentically and openly')}, "
        f"and your {mars_el}-element Mars in {mars} means you assert needs in a "
        f"{MARS_ASSERTION.get(mars_el, 'direct')} way."
    )

    # Emotional needs
    emotional_needs = [
        f"Your {moon_el} Moon needs: {MOON_EMOTIONAL_NEED.get(moon_el, 'genuine connection')}.",
        f"Venus in {venus} means you feel loved when {venus_style}.",
        f"You are emotionally nourished by partners who offer {ELEMENT_TRAITS.get(moon_el, 'depth')}.",
    ]

    # Strengths in relationships
    strengths = [venus_strength] + ELEMENT_STRENGTHS.get(venus_el, [])[:2]

    # Areas for growth
    areas_for_growth = [
        venus_growth,
        ELEMENT_CHALLENGES.get(moon_el, ["maintaining balance"])[0],
    ]
    if chart.get("venus_mars_same_element") == 0:
        areas_for_growth.append(
            f"Your Venus ({venus_el}) and Mars ({mars_el}) are in different elements — "
            "bridging what you desire with how you pursue it strengthens consistency in love."
        )

    # Practical suggestions
    suggestions = [
        f"Practise expressing your {moon_el} emotional needs clearly rather than expecting a partner to intuit them.",
        f"Honour your Venus in {venus} love style — {VENUS_LOVE_STYLE.get(venus_el, 'show care in your natural way')}.",
        "Set aside dedicated time for meaningful conversation — your Mars drives action, not always connection.",
        "Notice when your emotional needs conflict with a partner's and name it early rather than letting tension build.",
    ]

    return {
        "communication_style": comm_style,
        "emotional_needs": emotional_needs,
        "strengths": strengths,
        "areas_for_growth": areas_for_growth,
        "suggestions": suggestions,
    }


def generate_personalized_advice(
    chart: dict,
    prediction: Optional[dict],
    personality: dict,
    career: dict,
    relationships: dict,
) -> dict:
    """
    Synthesise personalised advice from chart, prediction, and the three analysis sections.

    Returns
    -------
    dict with keys: personal_growth, career_actions, relationship_tips, immediate_actions
    """
    sun    = _get(chart, "sun_sign", "Aries")
    moon   = _get(chart, "moon_sign", "Cancer")
    saturn = _get(chart, "saturn_sign", "Capricorn")

    sun_el  = get_element(sun)
    moon_el = get_element(moon)
    sun_mod = get_modality(sun)

    elem_dist = chart.get("element_distribution", {})
    dom_elem  = _get(chart, "dominant_element") or _dominant(elem_dist) or sun_el

    # Personal growth draws from personality challenges
    personal_growth = []
    for challenge in personality.get("challenges", [])[:2]:
        personal_growth.append(f"Work on: {challenge}.")
    personal_growth.append(
        f"Your {sun_mod} modality: {MODALITY_TRAITS.get(sun_mod, '')} — "
        f"use it deliberately rather than reactively."
    )
    personal_growth.append(
        f"Journalling around your {moon_el} Moon emotions once a week builds self-awareness and reduces reactivity."
    )

    # Career actions from career section
    career_actions = career.get("next_steps", [])[:3]

    # Relationship tips from relationship section
    relationship_tips = relationships.get("suggestions", [])[:3]

    # Immediate actions (3 concrete next steps synthesised from all sections)
    top_field = career.get("career_fields", ["your field"])[0]
    immediate_actions = [
        f"**This week:** Reflect on one situation where your {sun_el} energy helped you — write down what made it work.",
        f"**This month:** Research one opportunity in {top_field} and take one concrete step toward it.",
        f"**Ongoing:** Each day, name one emotional need your {moon_el} Moon has and communicate it clearly to someone you trust.",
    ]

    # Weight advice toward ML-predicted category
    if prediction:
        cat  = prediction.get("predicted_category", "")
        conf = prediction.get("confidence", 0)
        if conf >= 0.6:
            if cat == "Personality":
                immediate_actions.insert(0, f"**ML insight:** Your chart aligns most strongly with Personality themes — focus energy on self-understanding and authentic expression.")
            elif cat == "Career":
                immediate_actions.insert(0, f"**ML insight:** Your chart aligns most strongly with Career themes — prioritise professional direction this season.")
            elif cat == "Relationships":
                immediate_actions.insert(0, f"**ML insight:** Your chart aligns most strongly with Relationship themes — invest in your close connections now.")
            elif cat == "General":
                immediate_actions.insert(0, f"**ML insight:** Your chart reflects balanced life themes — work on all four areas in parallel.")

    return {
        "personal_growth": personal_growth,
        "career_actions": career_actions,
        "relationship_tips": relationship_tips,
        "immediate_actions": immediate_actions[:4],
    }


# ─────────────────────────────────────────────────────────────────────────────
# Legacy compatibility wrapper
# ─────────────────────────────────────────────────────────────────────────────

def generate_interpretation(category: str, chart_data: dict, seed: Optional[int] = None) -> str:
    """
    Backwards-compatible single-string interpretation for a given category.
    Uses the new structured functions internally for consistency.
    """
    try:
        if category == "Personality":
            analysis = generate_personality_analysis(chart_data)
            return (
                analysis["summary"] + "\n\n"
                + "**Strengths:** " + ", ".join(analysis["strengths"]) + "\n\n"
                + "**Challenges:** " + ", ".join(analysis["challenges"])
                + "\n\n⚠️ *This interpretation is generated from synthetic rules for educational purposes.*"
            )
        elif category == "Career":
            analysis = generate_career_guidance(chart_data)
            return (
                analysis["work_style"] + "\n\n"
                + "**Fields to explore:** " + ", ".join(analysis["career_fields"])
                + "\n\n⚠️ *This interpretation is generated from synthetic rules for educational purposes.*"
            )
        elif category == "Relationships":
            analysis = generate_relationship_analysis(chart_data)
            return (
                analysis["communication_style"] + "\n\n"
                + "**Strengths:** " + ", ".join(analysis["strengths"])
                + "\n\n⚠️ *This interpretation is generated from synthetic rules for educational purposes.*"
            )
        else:  # General
            sun   = _get(chart_data, "sun_sign", "Aries")
            moon  = _get(chart_data, "moon_sign", "Cancer")
            elem  = _get(chart_data, "dominant_element") or get_element(sun)
            return (
                f"Your chart centres on a **{elem}** emphasis, blending the {sun} Sun's "
                f"{ELEMENT_TRAITS.get(get_element(sun), '')} with the {moon} Moon's inner life. "
                f"This configuration points toward a path of {ELEMENT_TRAITS.get(elem, 'self-discovery')}."
                "\n\n⚠️ *This interpretation is generated from synthetic rules for educational purposes.*"
            )
    except Exception as e:
        return (
            f"Interpretation could not be fully generated ({e}). "
            "Please ensure your birth chart data is complete."
        )

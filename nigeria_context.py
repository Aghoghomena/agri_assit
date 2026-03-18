NIGERIA_ZONES = {
    "Lagos": {
        "zone": "Rainforest",
        "rainfall": "high",
        "dry_season_months": 2,
        "gps": (6.5244, 3.3792),
        "cassava_disease_risk": {
            "CMD": "HIGH",
            "brown_streak": "MODERATE",
            "bacterial_blight": "LOW",
            "root_rot": "HIGH",
            "whitefly": "HIGH"
        },
        "best_varieties": ["TMS 30572", "TME 419", "TMS 92/0326"],
        "planting_season": "March-April or August-September",
        "climate_note": "High humidity year round increases fungal disease risk"
    },
    "Ogun": {
        "zone": "Rainforest",
        "rainfall": "high",
        "dry_season_months": 2,
        "gps": (6.9980, 3.4737),
        "cassava_disease_risk": {
            "CMD": "HIGH",
            "brown_streak": "MODERATE",
            "bacterial_blight": "LOW",
            "root_rot": "HIGH",
            "whitefly": "HIGH"
        },
        "best_varieties": ["TMS 30572", "TME 419"],
        "planting_season": "March-April or August-September",
        "climate_note": "One of Nigeria's top cassava states. High whitefly pressure."
    },
    "Benue": {
        "zone": "Guinea Savanna",
        "rainfall": "moderate",
        "dry_season_months": 5,
        "gps": (7.3369, 8.7404),
        "cassava_disease_risk": {
            "CMD": "MODERATE",
            "bacterial_blight": "MODERATE",
            "drought_stress": "HIGH",
            "whitefly": "MODERATE"
        },
        "best_varieties": ["TMS 98/0505", "IITA-TMS-IBA011368", "TME 419"],
        "planting_season": "April-June",
        "climate_note": "Nigeria's largest cassava producer. Watch for drought stress in dry season."
    },
    "Kogi": {
        "zone": "Guinea Savanna",
        "rainfall": "moderate",
        "dry_season_months": 5,
        "gps": (7.7337, 6.6906),
        "cassava_disease_risk": {
            "CMD": "MODERATE",
            "bacterial_blight": "MODERATE",
            "drought_stress": "HIGH"
        },
        "best_varieties": ["TMS 98/0505", "TME 419"],
        "planting_season": "April-June",
        "climate_note": "High CMD severity recorded in field surveys. Use resistant varieties."
    },
    "Kano": {
        "zone": "Sudan Savanna",
        "rainfall": "low",
        "dry_season_months": 7,
        "gps": (12.0022, 8.5920),
        "cassava_disease_risk": {
            "drought_stress": "VERY HIGH",
            "bacterial_blight": "HIGH",
            "CMD": "LOW"
        },
        "best_varieties": ["Drought tolerant varieties only"],
        "planting_season": "May-June only",
        "climate_note": "Marginal cassava zone. Severe drought stress. Only plant in wet season."
    },
    "Kaduna": {
        "zone": "Guinea Savanna",
        "rainfall": "moderate",
        "dry_season_months": 5,
        "gps": (10.5264, 7.4382),
        "cassava_disease_risk": {
            "CMD": "MODERATE",
            "drought_stress": "HIGH",
            "bacterial_blight": "MODERATE"
        },
        "best_varieties": ["TMS 98/0505", "TME 419"],
        "planting_season": "April-May",
        "climate_note": "Northern fringe of good cassava zone. Shorter growing window."
    },
    "Abuja": {
        "zone": "Guinea Savanna",
        "rainfall": "moderate",
        "dry_season_months": 5,
        "gps": (9.0765, 7.3986),
        "cassava_disease_risk": {
            "CMD": "MODERATE",
            "bacterial_blight": "MODERATE",
            "drought_stress": "MODERATE"
        },
        "best_varieties": ["TME 419", "TMS 98/0505"],
        "planting_season": "April-June",
        "climate_note": "Central Nigeria — balanced conditions for cassava."
    },
    "Rivers": {
        "zone": "Rainforest",
        "rainfall": "very high",
        "dry_season_months": 2,
        "gps": (4.8156, 7.0498),
        "cassava_disease_risk": {
            "CMD": "HIGH",
            "root_rot": "VERY HIGH",
            "bacterial_blight": "LOW",
            "whitefly": "HIGH"
        },
        "best_varieties": ["TMS 30572", "TME 419"],
        "planting_season": "March-April",
        "climate_note": "Very high rainfall. Root rot major risk in waterlogged soils."
    },
    "Enugu": {
        "zone": "Derived Savanna",
        "rainfall": "moderate-high",
        "dry_season_months": 4,
        "gps": (6.4584, 7.5464),
        "cassava_disease_risk": {
            "CMD": "HIGH",
            "bacterial_blight": "MODERATE",
            "whitefly": "HIGH"
        },
        "best_varieties": ["TME 419", "TMS 30572"],
        "planting_season": "March-May",
        "climate_note": "South East Nigeria. High CMD incidence. Use certified disease-free cuttings."
    },
    "Imo": {
        "zone": "Rainforest",
        "rainfall": "high",
        "dry_season_months": 3,
        "gps": (5.5720, 7.0588),
        "cassava_disease_risk": {
            "CMD": "HIGH",
            "root_rot": "HIGH",
            "whitefly": "HIGH"
        },
        "best_varieties": ["TME 419", "TMS 92/0326"],
        "planting_season": "March-April",
        "climate_note": "High cassava production state. CMD pressure high — monitor regularly."
    }
}


def get_zone_context(state: str) -> dict:
    """
    Returns zone context for a given Nigerian state.
    Falls back to Guinea Savanna defaults if state not found.
    """
    state = state.strip().title()
    if state in NIGERIA_ZONES:
        return NIGERIA_ZONES[state]
    else:
        # Default fallback
        return {
            "zone": "Guinea Savanna",
            "rainfall": "moderate",
            "dry_season_months": 5,
            "gps": (9.0765, 7.3986),
            "cassava_disease_risk": {
                "CMD": "MODERATE",
                "bacterial_blight": "MODERATE"
            },
            "best_varieties": ["TME 419"],
            "planting_season": "April-June",
            "climate_note": "Location not found — using central Nigeria defaults."
        } 


def format_zone_for_prompt(state: str) -> str:
    """
    Returns a formatted string ready to inject into Claude RAG prompt.
    """
    ctx = get_zone_context(state)
    risks = ", ".join([
        f"{disease}: {level}"
        for disease, level in ctx["cassava_disease_risk"].items()
    ])
    return f"""
    LOCATION CONTEXT:
    State: {state}
    Agro-ecological Zone: {ctx['zone']}
    Rainfall: {ctx['rainfall']}
    Dry Season: {ctx['dry_season_months']} months
    Disease Risk Profile: {risks}
    Recommended Varieties: {', '.join(ctx['best_varieties'])}
    Planting Season: {ctx['planting_season']}
    Climate Note: {ctx['climate_note']}
    """


def main():
    print("Hello from backend!")
    print(get_zone("Lagos"))

if __name__ == "__main__":
    main()
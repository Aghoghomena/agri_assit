import requests
from knowledge_base.nigeria_context import get_zone_context


def get_climate_data(state: str) -> dict:
    """
    Fetches climate data for a given Nigerian state.
    For this demo, we will use the static context from nigeria_context.py.
    In a real implementation, this could be an API call to a climate data provider.
    """
    ctx = get_zone_context(state)
    lat, lon = ctx["gps"]
    # Example API call (commented out since we are using static data)
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": [
            "precipitation_sum",
            "temperature_2m_max",
            "temperature_2m_min"
        ],
        "past_days": 14,
        "forecast_days": 1,
        "timezone": "Africa/Lagos"
    }
    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()

        daily = data.get("daily", {})
        rainfall_list = daily.get("precipitation_sum", [])
        temp_max_list = daily.get("temperature_2m_max", [])
        temp_min_list = daily.get("temperature_2m_min", [])

        # Calculate summary values
        total_rainfall = sum(r for r in rainfall_list if r is not None)
        avg_temp_max = sum(t for t in temp_max_list if t is not None) / len(temp_max_list)
        avg_temp_min = sum(t for t in temp_min_list if t is not None) / len(temp_min_list)

        # Classify weather condition
        condition, disease_risk, advice = classify_weather(total_rainfall, avg_temp_max, state)
        return {
            "state": state,
            "zone": ctx["zone"],
            "total_rainfall_14days_mm": round(total_rainfall, 1),
            "avg_temp_max_c": round(avg_temp_max, 1),
            "avg_temp_min_c": round(avg_temp_min, 1),
            "condition": condition,
            "disease_risk": disease_risk,
            "farming_advice": advice,
            "success": True
        }
    except Exception as e:
        return {
            "state": state,
            "zone": ctx["zone"],
            "condition": "unknown",
            "disease_risk": "Unable to fetch weather data",
            "farming_advice": "Check local weather before making farming decisions",
            "success": False,
            "error": str(e)
        }
    

def classify_weather(total_rainfall: float, avg_temp: float, state: str) -> tuple:
    """
    Classifies weather condition based on rainfall and temperature.
    This is a simplified logic for demonstration purposes.
    """
    #heavy rain threshold is 150mm in 14 days, dry is less than 10mm    
    if total_rainfall > 150:
        condition = "heavy_rain"
        disease_risk = (
            "HIGH fungal disease risk. "
            "Cassava Mosaic Disease spreads fast in wet conditions. "
            "Whitefly populations increase after heavy rain. "
            "Root rot risk is elevated in waterlogged soils."
        )
        advice = (
            "Check drainage around your cassava. "
            "Inspect leaves for mosaic patterns weekly. "
            "Avoid harvesting in waterlogged conditions."
        )
    # Moderate rain — good conditions
    elif 50 <= total_rainfall <= 150:
        condition = "normal"
        disease_risk = (
            "MODERATE — normal seasonal disease pressure. "
            "Monitor regularly but conditions are manageable."
        )
        advice = (
            "Good growing conditions. "
            "Maintain regular inspection schedule. "
            "Apply preventive measures if you see early symptoms."
        )
     # Low rain — drought stress
    elif 10 <= total_rainfall < 50:
        condition = "dry"
        disease_risk = (
            "MODERATE bacterial blight risk due to drought stress. "
            "Stressed plants are more vulnerable to disease. "
            "Cassava bacterial blight spreads faster in dry windy conditions."
        )
        advice = (
            "Water your cassava if possible. "
            "Avoid wounding plants during dry periods. "
            "Mulch around plants to retain soil moisture."
        )
    # Severe drought
    else:
        condition = "drought"
        disease_risk = (
            "HIGH bacterial blight and drought stress risk. "
            "Severe moisture stress weakens plant immunity. "
            "Cassava leaves may wilt and show tip die-back."
        )
        advice = (
            "Irrigate urgently if possible. "
            "Consider early harvest if drought continues. "
            "Remove any infected plants immediately to prevent spread."
        )

    # Add heat stress if very hot

    if avg_temp > 38:
        disease_risk += " Heat stress above 38°C further weakens crop immunity."
        advice += " Provide shade for young plants if temperature exceeds 38°C."

    # Additional logic based on temperature can be added here
    return condition, disease_risk, advice



def format_climate_for_prompt(state: str) -> str:
    """
    Returns formatted climate string to be added to give accurate context and get correct responses.
    """
    climate = get_climate_data(state)

    if not climate["success"]:
        return f"\nCLIMATE DATA for:\nLocation: {state}\nWeather data unavailable.\n"

    return f"""
CLIMATE CONTEXT:
State: {climate['state']}
Zone: {climate['zone']}
Rainfall (last 14 days): {climate['total_rainfall_14days_mm']}mm
Average Max Temperature: {climate['avg_temp_max_c']}°C
Condition: {climate['condition'].replace('_', ' ').title()}
Disease Risk: {climate['disease_risk']}
Farming Advice: {climate['farming_advice']}
"""

def get_current_season(dry_season_months: int) -> str:
    """
    Returns current season based on dry season length.
    Uses current month to determine wet vs dry.
    """
    from datetime import datetime
    month = datetime.now().month

    # Nigeria wet season generally April - October
    # Dry season November - March
    if 4 <= month <= 10:
        return "wet season"
    else:
        return "dry season"
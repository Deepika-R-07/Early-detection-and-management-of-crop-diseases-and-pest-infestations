
def calculate_risk(temperature, humidity, rainfall):

    score = 0
    reasons = []

    # Temperature assessment
    if 20 <= temperature <= 30:
        score += 30
        reasons.append("Temperature is favorable for some crop pathogens.")

    elif temperature < 15 or temperature > 35:
        score += 5
        reasons.append("Temperature is outside the selected favorable range.")

    else:
        score += 15
        reasons.append("Temperature may support some pathogen activity.")

    # Humidity assessment
    if humidity >= 85:
        score += 40
        reasons.append("High humidity may favor disease development.")

    elif humidity >= 65:
        score += 25
        reasons.append("Moderate to high humidity detected.")

    else:
        score += 5
        reasons.append("Humidity is relatively low.")

    # Rainfall assessment
    if rainfall >= 10:
        score += 30
        reasons.append("Recent rainfall may increase leaf wetness.")

    elif rainfall > 0:
        score += 15
        reasons.append("Some rainfall has been reported.")

    else:
        score += 0
        reasons.append("No rainfall reported.")

    # Determine risk level
    if score >= 70:
        risk_level = "High Risk"

    elif score >= 40:
        risk_level = "Moderate Risk"

    else:
        risk_level = "Low Risk"

    return {
        "risk_score": score,
        "risk_level": risk_level,
        "reasons": reasons
    }


# Test the risk assessment
if __name__ == "__main__":

    result = calculate_risk(
        temperature=28,
        humidity=90,
        rainfall=15
    )

    print("Environmental Risk Assessment")
    print("-----------------------------")
    print("Risk Score:", result["risk_score"], "%")
    print("Risk Level:", result["risk_level"])

    for reason in result["reasons"]:
        print("-", reason)

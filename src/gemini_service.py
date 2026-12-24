import time
from google import genai
from google.genai.errors import APIError


def generate_recommendations(api_key, order_details, prediction):
    client = genai.Client(api_key=api_key)

    prompt = f"""
    You are a supply chain operations analyst.

    Analyse the following delivery risk prediction.

    ORDER DETAILS:
    {order_details}

    RANDOM FOREST PREDICTION:
    {prediction['result']}

    MODEL RISK PROBABILITY:
    {prediction['risk_probability'] * 100:.2f}%

    YOUR TASK:

    1. Explain the prediction in simple business language.
    2. Identify possible operational concerns based on the
       provided order details.
    3. Suggest 3 to 5 practical recommendations.
    4. Explain what the operations team should check.
    5. Keep the recommendations specific and actionable.

    IMPORTANT:
    - Do not change or challenge the Random Forest prediction.
    - Do not claim that a feature caused the delivery risk.
    - Do not invent information that is not provided.
    - Clearly distinguish possible risks from confirmed facts.
    - Use simple English.
    """

    models_to_try = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
    last_error = None

    for model_name in models_to_try:
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt
                )
                return response.text
            except APIError as e:
                last_error = e
                if e.code == 503:
                    time.sleep(2)
                    continue
                raise

    raise last_error
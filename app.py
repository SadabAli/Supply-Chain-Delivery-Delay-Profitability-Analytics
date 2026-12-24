
import streamlit as st
from datetime import date, time

from src.prediction import (
    load_model_bundle,
    predict_delivery_risk
)

from src.gemini_service import generate_recommendations


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Supply Chain Delivery Risk Analysis",
    layout="wide"
)


# --------------------------------------------------
# LOAD RANDOM FOREST MODEL
# --------------------------------------------------

@st.cache_resource
def load_bundle():
    return load_model_bundle()


try:
    bundle = load_bundle()

except Exception as e:
    st.error(f"Unable to load the Random Forest model: {e}")
    st.stop()


# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------

st.title("Supply Chain Delivery Risk Analysis")

st.write(
    """
    Analyse delivery risk using a trained Random Forest model
    and generate operational recommendations using Gemini AI.
    """
)

st.divider()


# --------------------------------------------------
# ORDER INPUT FORM
# --------------------------------------------------

st.header("Order Information")

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Order Details")

        order_date = st.date_input(
            "Order Date",
            value=date(2017, 6, 15)
        )

        order_time = st.time_input(
            "Order Time",
            value=time(14, 0)
        )

        order_type = st.selectbox(
            "Order Type",
            bundle["categorical_options"]["Type"]
        )

        category = st.selectbox(
            "Product Category",
            bundle["categorical_options"]["Category Name"]
        )

        customer_segment = st.selectbox(
            "Customer Segment",
            bundle["categorical_options"]["Customer Segment"]
        )

    with col2:

        st.subheader("Shipping Details")

        department = st.selectbox(
            "Department",
            bundle["categorical_options"]["Department Name"]
        )

        region = st.selectbox(
            "Order Region",
            bundle["categorical_options"]["Order Region"]
        )

        shipping_mode = st.selectbox(
            "Shipping Mode",
            bundle["categorical_options"]["Shipping Mode"]
        )

        scheduled_days = st.selectbox(
            "Scheduled Shipping Days",
            bundle["numeric_options"]["Days for shipment (scheduled)"]
        )

    submitted = st.form_submit_button(
        "Predict Delivery Risk",
        use_container_width=True
    )


# --------------------------------------------------
# PROCESS SUBMITTED INPUT
# --------------------------------------------------

if submitted:

    # Prepare input for Random Forest
    user_input = {
        "Type": order_type,
        "Days for shipment (scheduled)": scheduled_days,
        "Category Name": category,
        "Customer Segment": customer_segment,
        "Department Name": department,
        "Order Region": region,
        "Shipping Mode": shipping_mode,
        "order_month": order_date.month,
        "order_hour": order_time.hour
    }

    # Clear previous results
    st.session_state.pop("prediction_result", None)
    st.session_state.pop("order_input", None)
    st.session_state.pop("ai_recommendations", None)
    st.session_state.pop("gemini_error", None)

    # Check date range
    if (
        order_date < date(2015, 1, 1)
        or order_date > date(2018, 1, 31)
    ):

        st.warning(
            "The selected date is outside the dataset period "
            "(January 2015 to January 2018). "
            "Treat this prediction as an experimental scenario."
        )

    # Random Forest prediction
    try:

        result = predict_delivery_risk(
            user_input,
            bundle
        )

        st.session_state["prediction_result"] = result
        st.session_state["order_input"] = user_input

    except Exception as e:

        st.error(f"Prediction failed: {e}")


# --------------------------------------------------
# DISPLAY RANDOM FOREST RESULTS
# --------------------------------------------------

if "prediction_result" in st.session_state:

    result = st.session_state["prediction_result"]
    user_input = st.session_state["order_input"]

    st.divider()

    st.header("Random Forest Prediction")

    col1, col2 = st.columns(2)

    with col1:

        if result["prediction"] == 1:

            st.error("Late Delivery Risk Predicted")

        else:

            st.success("No Late Delivery Risk Predicted")

    with col2:

        st.metric(
            "Model Risk Probability",
            f"{result['risk_probability'] * 100:.2f}%"
        )

    st.caption(
        "This probability is the model's estimated probability, "
        "not a guarantee of the actual delivery outcome."
    )

    # Display submitted order details
    with st.expander("View Submitted Order Details"):

        st.json(user_input)


    # --------------------------------------------------
    # GEMINI AI RECOMMENDATIONS
    # --------------------------------------------------

    st.divider()

    st.header("AI Business Recommendations")

    if "ai_recommendations" not in st.session_state:

        if "gemini_error" not in st.session_state:

            try:

                api_key = st.secrets["GEMINI_API_KEY"]

                with st.spinner(
                    "Gemini is analysing the prediction..."
                ):

                    recommendations = generate_recommendations(
                        api_key=api_key,
                        order_details=user_input,
                        prediction=result
                    )

                st.session_state["ai_recommendations"] = recommendations

            except Exception as e:

                st.session_state["gemini_error"] = str(e)


    # Display Gemini response
    if "ai_recommendations" in st.session_state:

        st.markdown(
            st.session_state["ai_recommendations"]
        )

    elif "gemini_error" in st.session_state:

        st.warning(
            "The Random Forest prediction was successful, "
            "but Gemini recommendations could not be generated."
        )

        st.caption(
            f"Gemini error: {st.session_state['gemini_error']}"
        )

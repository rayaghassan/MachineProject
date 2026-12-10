"""Score one new telecom customer with the saved churn pipeline."""

import pickle
from pathlib import Path

import streamlit as st

MODEL_PATH = Path(__file__).resolve().with_name("churn_random_forest.joblib")


def render_customer_form():
    with st.form("customer", border=True):
        activity, account = st.columns(2)
        with activity:
            st.subheader("Usage")
            call_failures = st.number_input("Failed calls", min_value=0, step=1, value=None)
            call_seconds = st.number_input("Total call time (seconds)", min_value=0, step=1, value=None)
            call_count = st.number_input("Total calls", min_value=0, step=1, value=None)
            sms_count = st.number_input("Text messages sent", min_value=0, step=1, value=None)
            distinct_calls = st.number_input(
                "Distinct calling activity (count)", min_value=0, step=1, value=None,
                help="Use the count recorded for the Distinct Called Numbers field.",
            )
        with account:
            st.subheader("Account")
            tenure = st.number_input("Subscription length (months)", min_value=0, step=1, value=None)
            charge_band = st.number_input(
                "Charge band (code)", min_value=0, max_value=10, step=1, value=None,
                help="Enter the recorded band code, with 0 the lowest. Code 10 occurs in training; its meaning is undocumented.",
            )
            complaint = st.selectbox(
                "Complaint recorded", [0, 1], index=None,
                format_func={0: "No", 1: "Yes"}.get,
            )
            age_group = st.selectbox(
                "Age group (code)", [1, 2, 3, 4, 5], index=None,
                help="Use the recorded group. Code 1 is the youngest and 5 is the oldest.",
            )
            tariff = st.selectbox(
                "Tariff plan", [1, 2], index=None,
                format_func={1: "Pay as you go", 2: "Contractual"}.get,
            )
        submitted = st.form_submit_button("Score customer", type="primary")

    customer = {
        "Call  Failure": call_failures,
        "Subscription  Length": tenure,
        "Charge  Amount": charge_band,
        "Seconds of Use": call_seconds,
        "Frequency of use": call_count,
        "Frequency of SMS": sms_count,
        "Distinct Called Numbers": distinct_calls,
        "Complains": complaint,
        "Age Group": age_group,
        "Tariff Plan": tariff,
    }
    return submitted, customer


def main():
    st.set_page_config(page_title="Customer churn", page_icon="📞")
    st.html("""
        <style>
        /* Streamlit 1.58.0 renders Stop in a span next to the running icon. */
        [data-testid="stStatusWidget"]
        [data-testid="stStatusWidgetRunningIcon"] + span > button[data-testid="stBaseButton-header"] {
            display: none;
        }
        </style>
    """)
    st.title("Customer churn")
    st.write("Enter one customer's information as of the end of month 9 to assess outreach priority.")
    st.info(
        "Intended for telecom retention staff as a preliminary outreach aid. "
        "This research prototype uses one Iranian telecom dataset; usage shifts, "
        "uncalibrated model scores, and uncertain source-field timing limit real-world conclusions."
    )

    # Send the existing toolbar styling before importing the model dependencies.
    import joblib
    from churn_prediction import predict_customer, validate_model_artifact

    try:
        artifact = joblib.load(MODEL_PATH)
    except FileNotFoundError:
        st.error("The saved churn model is missing. Restore churn_random_forest.joblib from the project repository.")
        return
    except (
        AttributeError, EOFError, ImportError, KeyError, OSError, pickle.UnpicklingError,
        TypeError, ValueError,
    ) as error:
        st.error(
            "The saved model could not be loaded. Use the Python and package versions "
            "listed in the README and the original project artifact."
        )
        st.caption(f"Load error: {error}")
        return

    try:
        validate_model_artifact(artifact)
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        st.error(f"The saved model is incompatible with this application: {error}")
        return

    submitted, customer = render_customer_form()
    if not submitted:
        return
    if any(value is None for value in customer.values()):
        st.warning("Fill in all ten inputs. Enter 0 where the recorded count is zero.")
        return

    try:
        score, outreach = predict_customer(artifact, customer)
    except (AttributeError, IndexError, TypeError, ValueError) as error:
        st.error(f"Could not score this input with the saved model: {error}")
        return

    if outreach:
        st.warning("Flag for outreach")
    else:
        st.success("No outreach flag")
    st.metric("Class-1 model score (uncalibrated)", f"{score:.3f}")
    st.caption(
        f"Saved outreach threshold: {artifact['threshold']:g} · "
        "flags scores at or above this value; the score is not a guaranteed probability."
    )


if __name__ == "__main__":
    main()

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from datetime import date, timedelta
import io

# ---------- Load datasets ----------
# Use st.cache_data for performance, so data is loaded only once
@st.cache_data
def load_data():
    try:
        business = pd.read_csv("business.csv")
        economy = pd.read_csv("economy.csv")
        indian_airlines = pd.read_csv("Indian Airlines.csv")
        return business, economy, indian_airlines
    except FileNotFoundError as e:
        st.error(f"Error: Missing data file. Please ensure all CSV files are in the same directory: {e}")
        return None, None, None

business, economy, indian_airlines = load_data()

# Exit if data loading failed
if business is None or economy is None or indian_airlines is None:
    st.stop()

# ---------- Cleaning helpers ----------
def clean_price(price):
    if isinstance(price, str):
        return int(price.replace(",", "").strip())
    return int(price)

def to_title(s):
    try:
        return str(s).strip().title()
    except Exception:
        return s

# Clean price columns
business["price"] = business["price"].apply(clean_price)
economy["price"] = economy["price"].apply(clean_price)
indian_airlines["price"] = indian_airlines["price"].astype(int)

# Normalize city text just in case
if "source_city" in indian_airlines.columns:
    indian_airlines["source_city"] = indian_airlines["source_city"].apply(to_title)
if "destination_city" in indian_airlines.columns:
    indian_airlines["destination_city"] = indian_airlines["destination_city"].apply(to_title)

# Convert days_left if present
if "days_left" in indian_airlines.columns:
    indian_airlines["days_left"] = pd.to_numeric(indian_airlines["days_left"], errors="coerce")

st.success("✅ Data Loaded & Cleaned")

# ---------- Feature: General Trends ----------
def show_general_trends():
    st.header("General Price Trends")
    
    # Overall dataset averages
    fig1, ax1 = plt.subplots(figsize=(8,5))
    avg_prices = {
        "Business": business["price"].mean(),
        "Economy": economy["price"].mean(),
        "Indian Airlines": indian_airlines["price"].mean()
    }
    ax1.bar(list(avg_prices.keys()), list(avg_prices.values()))
    ax1.set_title("Average Flight Prices (Overall)")
    ax1.set_ylabel("Price (INR)")
    st.pyplot(fig1)

    # Airline-wise average from Indian Airlines dataset
    if "airline" in indian_airlines.columns:
        fig2, ax2 = plt.subplots(figsize=(10,6))
        indian_airlines.groupby("airline")["price"].mean().sort_values().plot(kind="bar", ax=ax2)
        ax2.set_title("Average Price by Airline")
        ax2.set_ylabel("Price (INR)")
        ax2.tick_params(axis='x', rotation=45)
        st.pyplot(fig2)

# ---------- Probability-based Booking Advice ----------
def probability_booking_advice(window_df):
    """Uses simple Bayesian-style reasoning to estimate price movement probabilities."""
    trend_data = window_df.sort_values("days_left").copy()
    trend_data["diff"] = trend_data["price"].diff()
    increases = (trend_data["diff"] > 0).sum()
    decreases = (trend_data["diff"] < 0).sum()
    total = increases + decreases

    if total == 0:
        return "ℹ️ Not enough trend data to calculate probabilities."

    prob_increase = (increases / total) * 100
    prob_decrease = (decreases / total) * 100

    if prob_increase > 60:
        return f"📊 Probability Advice: **{prob_increase:.1f}% chance prices will increase → Book soon!**"
    elif prob_decrease > 60:
        return f"📊 Probability Advice: **{prob_decrease:.1f}% chance prices will decrease → You may wait.**"
    else:
        return f"📊 Probability Advice: Mixed trend (↑ {prob_increase:.1f}% / ↓ {prob_decrease:.1f}%) → Uncertain, decide based on urgency."

# ---------- Feature: Search + Advice + Best Booking Day ----------
def search_flights():
    st.header("Search Flights & Get Advice")
    
    # Get user input using Streamlit widgets
    src = st.text_input("Enter Source City:").strip().title()
    dst = st.text_input("Enter Destination City:").strip().title()
    col1, col2 = st.columns(2)
    with col1:
        booking_date = st.date_input("Booking Date", date.today())
    with col2:
        travel_date = st.date_input("Travel Date")
        
    if st.button("Analyze Route"):
        # Basic validation
        if not src or not dst:
            st.warning("Please enter both source and destination cities.")
            return
        if travel_date < booking_date:
            st.error("❌ Travel date cannot be before booking date.")
            return

        # Filter by route
        route_df = indian_airlines[
            (indian_airlines["source_city"] == src) &
            (indian_airlines["destination_city"] == dst)
        ].copy()

        if route_df.empty:
            st.warning(f"❌ No flights found for the route **{src} → {dst}** in the dataset.")
            return

        # ---- Show current cheapest options (route snapshot) ----
        route_sorted = route_df.sort_values("price")
        st.subheader("✈️ Top 5 Cheapest Flights for this Route:")
        cols_to_show = [c for c in ["airline","flight","departure_time","duration","class","price"] if c in route_sorted.columns]
        st.dataframe(route_sorted[cols_to_show].head(5))

        # Advice relative to route average
        avg_price = route_sorted["price"].mean()
        cheapest = route_sorted.iloc[0]["price"]
        st.subheader("💡 Booking Advice (Current Snapshot):")
        if cheapest < 0.8 * avg_price:
            st.success("✅ Prices are low — a good time to book!")
        else:
            st.warning("⚠️ Prices are a bit high — if not urgent, you may wait for a better deal.")

        # Airline vs average price
        if "airline" in route_df.columns:
            fig, ax = plt.subplots(figsize=(9,5))
            route_df.groupby("airline")["price"].mean().sort_values().plot(kind="bar", ax=ax)
            ax.set_title(f"Average Price by Airline: {src} → {dst}")
            ax.set_ylabel("Price (INR)")
            ax.tick_params(axis='x', rotation=45)
            st.pyplot(fig)

        # ---- Best Booking Day (uses days_left) ----
        if "days_left" not in route_df.columns or route_df["days_left"].isna().all():
            st.info("\nℹ️ Could not compute best booking date because 'days_left' column is missing in your dataset.")
            return

        # Keep rows with valid days_left
        route_df = route_df.dropna(subset=["days_left"]).copy()
        route_df["days_left"] = route_df["days_left"].astype(int)

        # Only consider window from booking_date → travel_date
        days_until_travel = (travel_date - booking_date).days
        window_df = route_df[(route_df["days_left"] >= 0) & (route_df["days_left"] <= days_until_travel)].copy()

        if window_df.empty:
            st.warning("⚠️ No price history available between your booking date and travel date for this route.")
            return

        # Min price per day_left
        daily_min = (
            window_df.groupby("days_left")["price"]
            .min()
            .reset_index()
            .sort_values("days_left", ascending=True)
        )

        # Best booking day_left and calendar date
        best_row = daily_min.loc[daily_min["price"].idxmin()]
        best_days_left = int(best_row["days_left"])
        best_price = int(best_row["price"])
        best_booking_date = travel_date - timedelta(days=best_days_left)

        st.subheader("📅 Best Day to Book (within your window):")
        st.write(f"👉 **{best_booking_date}** (i.e., {best_days_left} days before travel) at ₹{best_price}")

        # If today's days_left is available, compare
        today_days_left = (travel_date - booking_date).days
        todays_price_row = daily_min[daily_min["days_left"] == today_days_left]
        if not todays_price_row.empty:
            todays_price = int(todays_price_row["price"].values[0])
            delta = todays_price - best_price
            if delta > 0:
                st.info(f"ℹ️ Today’s estimated price: ₹{todays_price} (≈ ₹{delta} higher than the best day).")
            elif delta < 0:
                st.balloons()
                st.success(f"🎉 Today looks better than the historical best by ₹{abs(delta)} — **consider booking now!**")
            else:
                st.success("✅ Today’s estimated price matches the best historical price for this window.")

        # ---- Probability-based advice ----
        st.markdown(probability_booking_advice(daily_min))

        # Plot: min price vs days_left
        fig3, ax3 = plt.subplots(figsize=(10,5))
        ax3.plot(daily_min["days_left"], daily_min["price"], marker="o")
        ax3.invert_xaxis()
        ax3.set_title(f"Min Price vs Days Before Travel: {src} → {dst}\n(Booking window {booking_date} → {travel_date})")
        ax3.set_xlabel("Days before travel (higher = earlier booking)")
        ax3.set_ylabel("Min Price (INR)")
        ax3.axvline(x=best_days_left, linestyle="--", label=f"Best: {best_booking_date} (₹{best_price})")
        if 0 <= today_days_left <= daily_min["days_left"].max():
            ax3.axvline(x=today_days_left, linestyle=":", label=f"Today ({booking_date})")
        ax3.legend()
        st.pyplot(fig3)


# ---------- Menu (Streamlit style) ----------
st.sidebar.title("Flight Assistant Menu")
choice = st.sidebar.radio("Go to:", ["General Trends", "Search & Advice"])

if choice == "General Trends":
    show_general_trends()
elif choice == "Search & Advice":
    search_flights()
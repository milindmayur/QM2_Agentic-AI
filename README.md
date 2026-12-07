# E-Commerce Profitability & Decision-Support App

An interactive Streamlit web application for diagnosing e-commerce profitability drivers, reconciling order-level financials, running what-if and goal-seeking scenarios, and prioritizing managerial interventions.

## Features

- **In-Memory CSV Upload & Validation**: Accepts any compatible orders CSV regardless of filename, standardizes obvious data-quality issues (e.g., `Bangalore` -> `Bengaluru`), validates required columns and types, and keeps uploaded data strictly in per-session server memory.
- **Executive Overview & Financial Reconciliation**: Exact waterfall and line-item reconciliation from Gross Sales through Discounts, Booked Net Sales, Refunded Returns, Realized Revenue, COGS, Delivery Costs, and Return Handling Costs to Contribution Profit, plus dynamically generated **Management Insights**.
- **Segment & Driver Diagnostics**: Interactive filters and breakdowns across Campaign, Category, Sales Channel, City, and Product, along with return-reason and delivery-delay diagnostics.
- **What-If & Goal-Seeking**: Multi-lever scenario modeling (discount reductions/caps, return rate reductions, COGS/delivery/return-handling cost changes, and demand elasticity) plus bounded goal-seeking for target Contribution Profit or Profit Margin.
- **Decision Support**: Ranked `Campaign × Category` action priority table.

## Local Setup & Running

1. Create and activate a virtual environment (or use the project `.venv` directly):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
   *(Local development tested with Python 3.14.7; for Streamlit Community Cloud deployment, Python 3.12 or 3.13 is recommended.)*

2. Launch the application:
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app.py
   ```

3. Open the local URL shown in the terminal (typically `http://localhost:8501`) and upload a compatible orders CSV via the sidebar.

## Cloud Deployment (Streamlit Community Cloud)

1. Push `app.py`, `analytics.py`, `requirements.txt`, `README.md`, and `.gitignore` to your public GitHub repository (do **not** commit `orders.csv` or `.venv/`).
2. In Streamlit Community Cloud, create a new app pointing to `app.py` on the `main` branch and select Python 3.12 or 3.13.

# Hotel Booking Cancellation Prediction – Data Cleaning & Preprocessing

## Project Overview
This project is part of the **GTC ML Project 1** challenge. The objective is to build a robust **data preprocessing pipeline** for a hotel booking cancellation prediction model. The focus is on transforming raw data into a clean, machine-learning-ready dataset.  

**Business Problem:**  
Last-minute booking cancellations significantly impact hotel revenue. Preparing high-quality data is crucial to build a predictive model that can help the revenue team minimize losses.  

**Note:** This project focuses on **data cleaning, feature engineering, and preprocessing**, not the final predictive model.

---

## Dataset
The dataset `hotel_bookings.csv` is sourced from a Property Management System (PMS) and contains hotel booking records with 32 columns, including:

- Booking details: `lead_time`, `arrival_date`, `stays_in_week_nights`, `adults`, `children`, etc.
- Customer information: `country`, `market_segment`, `distribution_channel`, `customer_type`
- Booking outcomes: `is_canceled`, `reservation_status`, `reservation_status_date`

---

## Project Phases

### Phase 1 – Exploratory Data Analysis (EDA) & Data Quality Report
- Load the dataset and inspect basic info using `.info()` and `.describe()`.
- Identify missing values and visualize them using `missingno`.
- Detect duplicate rows.
- Detect outliers in key numerical columns (`adr`, `lead_time`) using boxplots and IQR method.
- Document main data quality issues:
  - Missing values in `children`, `country`, `agent`, `company`
  - Duplicates
  - Outliers
  - Incorrect data types

### Phase 2 – Data Cleaning
- **Handle Missing Values:**
  - `children` → median
  - `country` → mode
  - `agent` & `company` → 0
- **Remove duplicates**
- **Handle outliers** using IQR method
- **Fix data types**, especially date columns

### Phase 3 – Feature Engineering & Preprocessing
- **Create new features:**
  - `total_guests = adults + children + babies`
  - `total_nights = stays_in_weekend_nights + stays_in_week_nights`
  - `is_family` → binary flag for bookings with children or babies
- **Encode categorical variables:**
  - Label Encoding for low-cardinality columns
  - Frequency Encoding for high-cardinality columns like `country`
- **Remove data leakage columns:** `reservation_status` & `reservation_status_date`
- **Split dataset** into training and testing sets (`test_size=0.2`, `random_state=42`)

---

## How to Run
1. Upload `hotel_bookings.csv` to the working directory or Google Colab.
2. Open the Jupyter Notebook or Colab file.
3. Run cells sequentially from **Phase 1 → Phase 3**.
4. After preprocessing, the cleaned dataset is ready for building a predictive model.

---

## Tools & Libraries
- Python 3.x
- Pandas, NumPy
- Matplotlib, Seaborn, Missingno
- Scikit-learn

---

## Output
- Cleaned dataset ready for machine learning
- Features engineered for model input
- Train/Test splits available for model building

---

## Notes
- Extreme values in `adr` and `lead_time` were capped using the IQR method.
- Missing values and categorical variables were handled to avoid information leakage.
- This preprocessing ensures the dataset is **machine-learning-ready** and **robust for predictive modeling**.


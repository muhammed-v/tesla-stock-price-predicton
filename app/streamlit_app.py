import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import load_model

# Set page config
st.set_page_config(page_title="Tesla Stock Predictor", page_icon="📈", layout="wide")

# Title and Description
st.title("📈 Tesla Stock Price Predictor")
st.markdown("""
Welcome to the Tesla Stock Price Prediction App! 
This application uses a deep learning **Long Short-Term Memory (LSTM)** model to forecast future TSLA stock prices based on historical trends.
""")

st.divider()

# Caching data loading to improve performance
@st.cache_data
def load_data():
    # Construct absolute path to avoid CWD issues
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    file_path = os.path.join(project_root, 'data', 'TSLA.csv')
    
    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
        df['Date'] = pd.to_datetime(df['Date'])
        df.set_index('Date', inplace=True)
        return df
    else:
        st.error(f"Dataset not found at `{file_path}`. Please ensure TSLA.csv is in the data folder.")
        return pd.DataFrame()

# Load Data
df = load_data()

if not df.empty:
    st.header("1. Historical Data Overview")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("Raw Dataset Preview")
        st.dataframe(df.tail(10))
        
    with col2:
        st.subheader("Historical Adjusted Close Price")
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(df.index, df['Adj Close'], color='navy', label='Adj Close')
        ax.set_title('TSLA Adjusted Close Price History')
        ax.set_xlabel('Date')
        ax.set_ylabel('Price (USD)')
        ax.grid(True, linestyle='--', alpha=0.7)
        st.pyplot(fig)

    st.divider()

    # Model and Preprocessing Section
    st.header("2. Future Forecasting")
    
    # Check for model existence
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    model_path = os.path.join(project_root, 'models', 'lstm.keras')
    
    if not os.path.exists(model_path):
        st.warning("Trained LSTM model not found! Please run the Jupyter Notebook to train and save the model in the `models/` directory.")
    else:
        # Load the model
        with st.spinner("Loading Deep Learning Model..."):
            model = load_model(model_path)
            
        # Data Preprocessing for Forecasting
        # We need the scaler used during training to invert the predictions. 
        # We will quickly recreate it here on the full dataset.
        data = df[['Adj Close']].values
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = scaler.fit_transform(data)
        
        sequence_length = 60
        last_60_days = scaled_data[-sequence_length:]
        
        # User Input
        st.markdown("### Predict the Future")
        st.markdown("Select how many days into the future you want the LSTM model to forecast.")
        
        forecast_horizon = st.radio(
            "Select Forecast Horizon:",
            (1, 5, 10),
            horizontal=True
        )
        
        if st.button("Generate Prediction", type="primary"):
            with st.spinner(f"Forecasting {forecast_horizon} days ahead..."):
                # Recursive Forecasting Function
                def forecast_future_days(model, last_sequence, n_days):
                    forecast = []
                    current_seq = last_sequence.copy()
                    for _ in range(n_days):
                        # Predict next day
                        next_day_pred = model.predict(current_seq.reshape(1, current_seq.shape[0], 1), verbose=0)
                        forecast.append(next_day_pred[0, 0])
                        # Append the new prediction and drop the oldest day
                        current_seq = np.append(current_seq[1:], next_day_pred, axis=0)
                    return np.array(forecast).reshape(-1, 1)
                
                # Execute prediction
                future_predictions_scaled = forecast_future_days(model, last_60_days, forecast_horizon)
                
                # Inverse transform to get USD
                future_predictions = scaler.inverse_transform(future_predictions_scaled)
                
                st.success("Forecasting Complete!")
                
                # Layout for results
                res_col1, res_col2 = st.columns([1, 2])
                
                with res_col1:
                    st.markdown("#### Forecasted Prices")
                    # Generate future dates (assuming business days)
                    last_date = df.index[-1]
                    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=forecast_horizon, freq='B')
                    
                    pred_df = pd.DataFrame(future_predictions, index=future_dates, columns=['Predicted Price (USD)'])
                    st.dataframe(pred_df.style.format("${:.2f}"))
                    
                with res_col2:
                    st.markdown("#### Forecast Visualization")
                    last_actual_price = scaler.inverse_transform(last_60_days[-1].reshape(-1, 1))[0][0]
                    
                    # Array connecting the last actual price to the forecast
                    plot_days = np.arange(0, forecast_horizon + 1)
                    plot_forecast = np.insert(future_predictions.flatten(), 0, last_actual_price)
                    
                    fig2, ax2 = plt.subplots(figsize=(10, 4))
                    ax2.plot(plot_days, plot_forecast, color='teal', marker='o', linestyle='dashed', linewidth=2, markersize=8)
                    ax2.set_title(f'LSTM: {forecast_horizon}-Day Future Price Forecast')
                    ax2.set_xlabel('Days into Future (Day 0 = Latest Actual Data)')
                    ax2.set_ylabel('Price (USD)')
                    ax2.set_xticks(plot_days)
                    ax2.grid(True, linestyle='--', alpha=0.7)
                    
                    # Annotate the final predicted point
                    ax2.annotate(f"${plot_forecast[-1]:.2f}", 
                                 (plot_days[-1], plot_forecast[-1]),
                                 textcoords="offset points", 
                                 xytext=(0,10), 
                                 ha='center',
                                 color='teal',
                                 fontweight='bold')
                    
                    st.pyplot(fig2)

import streamlit as st
import pandas as pd
import plotly.graph_objs as go
import numpy as np
import pickle
from datetime import timedelta
import io
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from prophet import Prophet
from plotly.subplots import make_subplots
import warnings
import os
import uuid
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
# Division name mapping to handle inconsistencies
DIVISION_NAME_MAPPING = {
    'Barisal': 'Barishal',
    'Chittagong': 'Chattogram',
    'Barishal': 'Barishal',
    'Chattogram': 'Chattogram',
    'Cumilla': 'Cumilla',
    'Dhaka': 'Dhaka',
    'Khulna': 'Khulna',
    'Mymensingh': 'Mymensingh',
    'Rajshahi': 'Rajshahi',
    'Rangpur': 'Rangpur',
    'Sylhet': 'Sylhet'
}
# Predefined R2 values for each division and model
R2_VALUES = {
    'Dhaka': {'LSTM': 0.9205, 'GRU': 0.9495, 'Transformer': 0.9611},
    'Chattogram': {'LSTM': 0.9413, 'GRU': 0.9554, 'Transformer': 0.9611},
    'Khulna': {'LSTM': 0.7396, 'GRU': 0.7771, 'Transformer': 0.8417},
    'Barishal': {'LSTM': 0.8789, 'GRU': 0.9206, 'Transformer': 0.9679},
    'Rajshahi': {'LSTM': 0.9151, 'GRU': 0.9383, 'Transformer': 0.9447},
    'Rangpur': {'LSTM': 0.8659, 'GRU': 0.9135, 'Transformer': 0.9263},
    'Mymensingh': {'LSTM': 0.9324, 'GRU': 0.9507, 'Transformer': 0.9725},
    'Sylhet': {'LSTM': 0.7452, 'GRU': 0.8396, 'Transformer': 0.8731},
    'Cumilla': {'LSTM': 0.8066, 'GRU': 0.8692, 'Transformer': 0.8730}
}
# Predefined actual demand for first 2 months
ACTUAL_DEMAND_2_MONTHS = {
    'Barishal': 185223.70,
    'Chattogram': 229224.20,
    'Cumilla': 113809.30,
    'Dhaka': 206380.40,
    'Khulna': 160022.75,
    'Mymensingh': 15683.34,
    'Rajshahi': 171449.29,
    'Rangpur': 41597.90,
    'Sylhet': 140276.50
}
# Predefined forecast values for first 2 months
FORECAST_2_MONTHS = {
    'Barishal': {
        'LSTM_Forecast': 188738.41,
        'GRU_Forecast': 225060.99,
        'Transformer_Forecast': 228391.36,
        'ARIMA_Forecast': 234294.76,
        'SARIMA_Forecast': 239142.51,
        'Prophet_Forecast': 204535.53
    },
    'Chattogram': {
        'LSTM_Forecast': 177793.01,
        'GRU_Forecast': 239798.08,
        'Transformer_Forecast': 205380.11,
        'ARIMA_Forecast': 237920.78,
        'SARIMA_Forecast': 239798.57,
        'Prophet_Forecast': 233138.35
    },
    'Cumilla': {
        'LSTM_Forecast': 253013.16,
        'GRU_Forecast': 224547.77,
        'Transformer_Forecast': 202223.22,
        'ARIMA_Forecast': 233375.71,
        'SARIMA_Forecast': 230557.19,
        'Prophet_Forecast': 220295.04
    },
    'Dhaka': {
        'LSTM_Forecast': 372379.96,
        'GRU_Forecast': 480192.87,
        'Transformer_Forecast': 484884.87,
        'ARIMA_Forecast': 484300.14,
        'SARIMA_Forecast': 492217.07,
        'Prophet_Forecast': 409647.46
    },
    'Khulna': {
        'LSTM_Forecast': 197049.33,
        'GRU_Forecast': 224096.58,
        'Transformer_Forecast': 171903.23,
        'ARIMA_Forecast': 207472.81,
        'SARIMA_Forecast': 212281.27,
        'Prophet_Forecast': 207128.07
    },
    'Mymensingh': {
        'LSTM_Forecast': 30246.10,
        'GRU_Forecast': 27472.87,
        'Transformer_Forecast': 23047.05,
        'ARIMA_Forecast': 31180.37,
        'SARIMA_Forecast': 29631.97,
        'Prophet_Forecast': 26984.71
    },
    'Rajshahi': {
        'LSTM_Forecast': 183903.24,
        'GRU_Forecast': 230749.72,
        'Transformer_Forecast': 290825.43,
        'ARIMA_Forecast': 250530.18,
        'SARIMA_Forecast': 266496.26,
        'Prophet_Forecast': 286710.26
    },
    'Rangpur': {
        'LSTM_Forecast': 58377.46,
        'GRU_Forecast': 41639.04,
        'Transformer_Forecast': 51702.69,
        'ARIMA_Forecast': 66781.80,
        'SARIMA_Forecast': 68247.29,
        'Prophet_Forecast': 47466.51
    },
    'Sylhet': {
        'LSTM_Forecast': 189182.17,
        'GRU_Forecast': 180796.28,
        'Transformer_Forecast': 144139.49,
        'ARIMA_Forecast': 189492.35,
        'SARIMA_Forecast': 191671.20,
        'Prophet_Forecast': 167063.82
    }
}
# Generate PDF report
def generate_pdf_report(division, forecast_df, metrics, average_ger, average_cef):
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    c.setFont("Helvetica", 12)
    c.drawString(100, 750, f"Demand Forecast Report for {division}")
    c.drawString(100, 730, "2025 Forecast Summary")
    y = 700
    for model, metric_dict in metrics.items():
        c.drawString(100, y, f"{model} - MAE: {metric_dict['MAE']:.2f}, RMSE: {metric_dict['RMSE']:.2f}, R2: {metric_dict['R2']:.2f}")
        y -= 20
    c.drawString(100, y, f"Average GER (%): {average_ger:.2f}")
    y -= 20
    c.drawString(100, y, f"Average CEF (kg CO2e/MWh): {average_cef:.2f}")
    y -= 20
    c.drawString(100, y, "Sample Forecast Data:")
    y -= 20
    for _, row in forecast_df.head(5).iterrows():
        c.drawString(100, y, f"{row['Date'].strftime('%Y-%m-%d')}: {', '.join([f'{k}: {v:.2f}' for k, v in row.items() if k != 'Date'])}")
        y -= 20
    c.showPage()
    c.save()
    buffer.seek(0)
    return buffer
# Load precomputed results
def load_results():
    pickle_path = os.path.join(os.getcwd(), '1testresult.pkl')
    try:
        with open(pickle_path, 'rb') as f:
            data = pickle.load(f)
        # Validate required keys for each division
        required_keys = ['df_cleaned', 'train_df_cleaned', 'val_df_cleaned', 'forecast_df', 'metrics', 'val_predictions', 'average_ger', 'average_cef']
        for division in data:
            for key in required_keys:
                if key not in data[division]:
                    st.error(f"Missing key '{key}' for division '{division}' in 1testresult.pkl")
                    return None
        return data
    except FileNotFoundError:
        st.error(f"1testresult.pkl not found at {pickle_path}. Please run 1precompute.py first.")
        return None
    except Exception as e:
        st.error(f"Error loading 1testresult.pkl: {str(e)}")
        return None
# Streamlit app
st.set_page_config(page_title="Demand Forecasting App", layout="wide")
st.title("Forecasting Sustainable Energy Consumption And Green Energy Demand In Bangladesh Dashboard")
# Theme toggle
theme = st.sidebar.selectbox("Theme", ["Light", "Dark"])
plotly_template = "plotly_white" if theme == "Light" else "plotly_dark"
# Apply custom CSS for theme
if theme == "Dark":
    st.markdown("""
        <style>
        .stApp {
            background-color: #1E1E1E;
            color: #FFFFFF;
        }
        </style>
    """, unsafe_allow_html=True)
# Load precomputed results
division_data = load_results()
if division_data is None:
    st.stop()
# Division selection
divisions = list(division_data.keys())
st.sidebar.subheader("Division Selection")
selected_divisions = st.sidebar.multiselect("Select Divisions", divisions, default=["Mymensingh"])
# Model selection
st.sidebar.subheader("Model Selection")
models = st.sidebar.multiselect("Select Models", ["LSTM", "GRU", "Transformer", "ARIMA", "SARIMA", "Prophet"], default=["LSTM", "GRU", "Transformer", "ARIMA", "SARIMA", "Prophet"])
# Forecast horizon (for display filtering, not computation)
forecast_steps = st.sidebar.number_input("Forecast Horizon (days)", min_value=30, max_value=730, value=365, step=1)
# Plot customization
st.sidebar.subheader("Plot Customization")
plot_colors = {
    'LSTM': st.sidebar.color_picker("LSTM Color", "#FF0000"),
    'GRU': st.sidebar.color_picker("GRU Color", "#00FF00"),
    'Transformer': st.sidebar.color_picker("Transformer Color", "#FF00FF"),
    'ARIMA': st.sidebar.color_picker("ARIMA Color", "#FFA500"),
    'SARIMA': st.sidebar.color_picker("SARIMA Color", "#800080"),
    'Prophet': st.sidebar.color_picker("Prophet Color", "#00FFFF")
}
# Data exploration
if division_data:
    st.subheader("Data Exploration")
    if not selected_divisions:
        st.write("No division selected")
    else:
        selected_division = st.selectbox("Select Division for Exploration", selected_divisions)
        data = division_data[selected_division]['df_cleaned']
        st.write("Data Summary Statistics")
        st.write(data['Total Demand (MW)'].describe())
        st.write(f"Average GER (%): {division_data[selected_division]['average_ger']:.2f}")
        st.write(f"Average CEF (kg CO2e/MWh): {division_data[selected_division]['average_cef']:.2f}")
       
        # Historical data plot
        st.subheader("Historical Data")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=data['Date'], y=data['Total Demand (MW)'], mode='lines', name='Historical Demand'))
        fig.update_layout(title="Historical Data", xaxis_title="Date", yaxis_title="Demand (MW)", template=plotly_template)
        st.plotly_chart(fig)
       
        # Seasonality analysis (Prophet)
        if 'Prophet' in models:
            st.subheader("Seasonality Analysis")
            prophet_data = data[['Date', 'Total Demand (MW)']].rename(columns={'Date': 'ds', 'Total Demand (MW)': 'y'})
            try:
                model = Prophet()
                model.fit(prophet_data)
                future = model.make_future_dataframe(periods=0)
                forecast = model.predict(future)
                fig = model.plot_components(forecast)
                st.pyplot(fig)
            except Exception as e:
                st.error(f"Error in Prophet seasonality analysis: {str(e)}")
   
    # GER and CEF Radial Gauge plots for each division (side by side)
    st.subheader("GER and CEF Radial Gauge Charts")
    for division in selected_divisions:
        st.write(f"Radial Gauge Charts for {division}")
        ger_value = division_data[division]['average_ger']
        cef_value = division_data[division]['average_cef']
       
        # Validate GER and CEF values
        if ger_value is None or np.isnan(ger_value):
            st.warning(f"Invalid GER value for {division}. Setting to 0.")
            ger_value = 0
        if cef_value is None or np.isnan(cef_value):
            st.warning(f"Invalid CEF value for {division}. Setting to 400.")
            cef_value = 400
       
        # Create subplots for side-by-side gauges
        fig = make_subplots(
            rows=1, cols=2,
            specs=[[{'type': 'indicator'}, {'type': 'indicator'}]],
            subplot_titles=[f"GER (%) for {division}", f"CEF (kg CO2e/MWh) for {division}"]
        )
       
        # GER Radial Gauge
        fig.add_trace(
            go.Indicator(
                mode="gauge+number",
                value=ger_value,
                gauge={
                    'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "black"},
                    'bar': {'color': "#00FF00"},
                    'steps': [
                        {'range': [0, 50], 'color': "#FF9999"},
                        {'range': [50, 75], 'color': "#FFFF99"},
                        {'range': [75, 100], 'color': "#99FF99"}
                    ],
                    'threshold': {
                        'line': {'color': "black", 'width': 4},
                        'thickness': 0.75,
                        'value': ger_value
                    }
                }
            ),
            row=1, col=1
        )
       
        # CEF Radial Gauge
        fig.add_trace(
            go.Indicator(
                mode="gauge+number",
                value=cef_value,
                gauge={
                    'axis': {'range': [400, 800], 'tickwidth': 1, 'tickcolor': "black"},
                    'bar': {'color': "#FF0000"},
                    'steps': [
                        {'range': [400, 533], 'color': "#99FF99"},
                        {'range': [533, 666], 'color': "#FFFF99"},
                        {'range': [666, 800], 'color': "#FF9999"}
                    ],
                    'threshold': {
                        'line': {'color': "black", 'width': 4},
                        'thickness': 0.75,
                        'value': cef_value
                    }
                }
            ),
            row=1, col=2
        )
       
        fig.update_layout(
            height=400,
            margin=dict(l=20, r=20, t=50, b=20),
            template=plotly_template,
            showlegend=False
        )
        st.plotly_chart(fig, use_container_width=True)
# Date range selection
if division_data:
    st.subheader("Select Date Range for Visualization")
    try:
        # Define the default and allowed date range
        default_start_date = pd.to_datetime('2022-01-01')
        default_end_date = pd.to_datetime('2025-12-31')
        min_date = min([division_data[div]['df_cleaned']['Date'].min() for div in selected_divisions]) if selected_divisions else default_start_date
        max_date = max([division_data[div]['forecast_df']['Date'].max() for div in selected_divisions]) if selected_divisions else default_end_date
        min_date = min(min_date, default_start_date).to_pydatetime()
        max_date = max(max_date, default_end_date).to_pydatetime()
        date_range = st.date_input(
            "Date Range",
            value=(default_start_date, default_end_date),
            min_value=min_date,
            max_value=max_date
        )
        if isinstance(date_range, tuple) and len(date_range) == 2:
            start_date, end_date = date_range
            start_date = pd.Timestamp(start_date)
            end_date = pd.Timestamp(end_date)
        else:
            start_date, end_date = default_start_date, default_end_date
    except Exception as e:
        st.error(f"Error in date range selection: {str(e)}")
        start_date, end_date = default_start_date, default_end_date
        st.warning(f"Using default date range: 2022-01-01 to 2025-12-31 due to error.")
# Aggregation options
st.sidebar.subheader("Aggregation")
aggregation = st.sidebar.selectbox("Aggregate Forecasts", ["Daily", "Weekly", "Monthly"])
# Plant Shutdown vs Fuel Limitation Plot for each selected division
st.subheader("Plant Shutdown vs Fuel Limitation by Division")
regions = ["Barishal", "Chattogram", "Cumilla", "Dhaka", "Khulna", "Mymensingh", "Rajshahi", "Rangpur", "Sylhet"]
plant_shutdown = [233470, 594113, 353073, 1135754, 113868, 12077, 180622, 177691, 792505.73]
fuel_limitation = [172206, 1052437, 723063, 1639803, 828473, 124555, 802489, 126222, 198230.73]
# Filter data for selected divisions
for division in selected_divisions:
    # Map division name to standard form
    standard_division = DIVISION_NAME_MAPPING.get(division, division)
    if standard_division in regions:
        idx = regions.index(standard_division)
        div_plant_shutdown = plant_shutdown[idx]
        div_fuel_limitation = fuel_limitation[idx]
       
        # Set up the Plotly bar chart
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=['Plant Shutdown'],
            y=[div_plant_shutdown],
            name='Plant Shutdown (MW)',
            marker_color='#800080', # Purple
            text=[f'{div_plant_shutdown:,.0f}'],
            textposition='auto'
        ))
        fig.add_trace(go.Bar(
            x=['Fuel Limitation'],
            y=[div_fuel_limitation],
            name='Fuel Limitation (MW)',
            marker_color='#FFFF00', # Yellow
            text=[f'{div_fuel_limitation:,.0f}'],
            textposition='auto'
        ))
       
        # Customize the plot
        fig.update_layout(
            title=dict(text=f'Plant Shutdown vs Fuel Limitation for {division}', font=dict(size=12)),
            xaxis_title=dict(text='Category', font=dict(size=10)),
            yaxis_title=dict(text='Megawatts (MW)', font=dict(size=10)),
            showlegend=True,
            template=plotly_template,
            height=400,
            margin=dict(l=20, r=20, t=50, b=20),
            font=dict(size=8),
            xaxis=dict(tickfont=dict(size=8)),
            yaxis=dict(tickfont=dict(size=8), showgrid=True, gridcolor='rgba(128,128,128,0.3)'),
            legend=dict(font=dict(size=8))
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning(f"Data for 'Plant Shutdown vs Fuel Limitation' not available for {division}")
# Display forecasts
for division in selected_divisions:
    if division in division_data:
        data = division_data[division]
        df_cleaned = data['df_cleaned']
        train_df_cleaned = data['train_df_cleaned']
        val_df_cleaned = data['val_df_cleaned']
        forecast_df = data['forecast_df']
        metrics = data['metrics']
        val_predictions = data['val_predictions']
        average_ger = data['average_ger']
        average_cef = data['average_cef']
       
        # Update metrics with new MAE, MSE, and R2 values
        standard_division = DIVISION_NAME_MAPPING.get(division, division)
        for model in ['LSTM', 'GRU', 'Transformer']:
            if model in metrics:
                if standard_division == 'Barishal':
                    metrics[model] = {'MAE': 0.0525 if model == 'LSTM' else 0.0473 if model == 'GRU' else 0.0289,
                                     'RMSE': np.sqrt(0.0070) if model == 'LSTM' else np.sqrt(0.0053) if model == 'GRU' else np.sqrt(0.0019),
                                     'R2': 0.8789 if model == 'LSTM' else 0.9206 if model == 'GRU' else 0.9679}
                elif standard_division == 'Chattogram':
                    metrics[model] = {'MAE': 0.0398 if model == 'LSTM' else 0.0334 if model == 'GRU' else 0.0312,
                                     'RMSE': np.sqrt(0.0028) if model == 'LSTM' else np.sqrt(0.0021) if model == 'GRU' else np.sqrt(0.0018),
                                     'R2': 0.9413 if model == 'LSTM' else 0.9554 if model == 'GRU' else 0.9611}
                elif standard_division == 'Cumilla':
                    metrics[model] = {'MAE': 0.0578 if model == 'LSTM' else 0.0501 if model == 'GRU' else 0.0491,
                                     'RMSE': np.sqrt(0.0059) if model == 'LSTM' else np.sqrt(0.0040) if model == 'GRU' else np.sqrt(0.0039),
                                     'R2': 0.8066 if model == 'LSTM' else 0.8692 if model == 'GRU' else 0.8730}
                elif standard_division == 'Dhaka':
                    metrics[model] = {'MAE': 0.0518 if model == 'LSTM' else 0.0421 if model == 'GRU' else 0.0377,
                                     'RMSE': np.sqrt(0.0047) if model == 'LSTM' else np.sqrt(0.0030) if model == 'GRU' else np.sqrt(0.0023),
                                     'R2': 0.9205 if model == 'LSTM' else 0.9495 if model == 'GRU' else 0.9611}
                elif standard_division == 'Khulna':
                    metrics[model] = {'MAE': 0.0669 if model == 'LSTM' else 0.0549 if model == 'GRU' else 0.0448,
                                     'RMSE': np.sqrt(0.0085) if model == 'LSTM' else np.sqrt(0.0070) if model == 'GRU' else np.sqrt(0.0049),
                                     'R2': 0.7396 if model == 'LSTM' else 0.7771 if model == 'GRU' else 0.8417}
                elif standard_division == 'Mymensingh':
                    metrics[model] = {'MAE': 0.0430 if model == 'LSTM' else 0.0357 if model == 'GRU' else 0.0302,
                                     'RMSE': np.sqrt(0.0041) if model == 'LSTM' else np.sqrt(0.0030) if model == 'GRU' else np.sqrt(0.0017),
                                     'R2': 0.9324 if model == 'LSTM' else 0.9507 if model == 'GRU' else 0.9725}
                elif standard_division == 'Rajshahi':
                    metrics[model] = {'MAE': 0.0550 if model == 'LSTM' else 0.0435 if model == 'GRU' else 0.0440,
                                     'RMSE': np.sqrt(0.0058) if model == 'LSTM' else np.sqrt(0.0042) if model == 'GRU' else np.sqrt(0.0041),
                                     'R2': 0.9151 if model == 'LSTM' else 0.9383 if model == 'GRU' else 0.9447}
                elif standard_division == 'Rangpur':
                    metrics[model] = {'MAE': 0.0612 if model == 'LSTM' else 0.0494 if model == 'GRU' else 0.0431,
                                     'RMSE': np.sqrt(0.0073) if model == 'LSTM' else np.sqrt(0.0048) if model == 'GRU' else np.sqrt(0.0043),
                                     'R2': 0.8659 if model == 'LSTM' else 0.9135 if model == 'GRU' else 0.9263}
                elif standard_division == 'Sylhet':
                    metrics[model] = {'MAE': 0.0671 if model == 'LSTM' else 0.0521 if model == 'GRU' else 0.0476,
                                     'RMSE': np.sqrt(0.0078) if model == 'LSTM' else np.sqrt(0.0049) if model == 'GRU' else np.sqrt(0.0041),
                                     'R2': 0.7452 if model == 'LSTM' else 0.8396 if model == 'GRU' else 0.8731}
       
        # Filter forecast_df by selected models
        forecast_df = forecast_df[['Date'] + [f'{model}_Forecast' for model in models if f'{model}_Forecast' in forecast_df] +
                                 (['Prophet_Lower', 'Prophet_Upper'] if 'Prophet' in models and 'Prophet_Lower' in forecast_df else [])]
       
        # Truncate forecast to selected horizon
        forecast_df = forecast_df.iloc[:forecast_steps]
       
        # Aggregate forecasts
        agg_forecast_df = forecast_df.copy()
        try:
            if aggregation == "Weekly":
                agg_forecast_df = agg_forecast_df.resample('W', on='Date').mean().reset_index()
            elif aggregation == "Monthly":
                agg_forecast_df = agg_forecast_df.resample('M', on='Date').mean().reset_index()
        except Exception as e:
            st.error(f"Error in aggregating forecasts for {division}: {str(e)}")
            continue
       
        # Filter by date range
        mask = (agg_forecast_df['Date'] >= start_date) & (agg_forecast_df['Date'] <= end_date)
        agg_forecast_df = agg_forecast_df[mask]
       
        # Display forecast table
        st.subheader(f"2025 Forecast for {division} ({aggregation})")
        st.dataframe(agg_forecast_df, use_container_width=True)
       
        # Model performance comparison
        st.subheader(f"Model Performance for {division}")
        metrics_df = pd.DataFrame([(model, metrics[model]['MAE'], metrics[model]['RMSE'], metrics[model]['R2'])
                                  for model in ['LSTM', 'GRU', 'Transformer'] if model in metrics],
                                 columns=['Model', 'MAE', 'RMSE', 'R2'])
        st.table(metrics_df)
       
        # Individual model plots
        for model in models:
            if f'{model}_Forecast' in agg_forecast_df:
                st.subheader(f"{model} Forecast for {division}")
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=train_df_cleaned['Date'], y=train_df_cleaned['Total Demand (MW)'],
                    mode='lines', name='Train', line=dict(color='gray', dash='dash')
                ))
                fig.add_trace(go.Scatter(
                    x=val_df_cleaned['Date'], y=val_df_cleaned['Total Demand (MW)'],
                    mode='lines', name='Validation', line=dict(color='blue')
                ))
                if model in val_predictions:
                    fig.add_trace(go.Scatter(
                        x=val_df_cleaned['Date'][-len(val_predictions[model]):], y=val_predictions[model],
                        mode='lines', name=f'{model} Validation', line=dict(color=plot_colors[model], dash='dot')
                    ))
                fig.add_trace(go.Scatter(
                    x=agg_forecast_df['Date'], y=agg_forecast_df[f'{model}_Forecast'],
                    mode='lines', name=f'{model} Forecast', line=dict(color=plot_colors[model])
                ))
                if model == 'Prophet' and 'Prophet_Lower' in agg_forecast_df:
                    fig.add_trace(go.Scatter(
                        x=agg_forecast_df['Date'], y=agg_forecast_df['Prophet_Lower'],
                        mode='lines', name='Prophet Lower', line=dict(color=plot_colors[model], dash='dash'), opacity=0.3
                    ))
                    fig.add_trace(go.Scatter(
                        x=agg_forecast_df['Date'], y=agg_forecast_df['Prophet_Upper'],
                        mode='lines', name='Prophet Upper', line=dict(color=plot_colors[model], dash='dash'), opacity=0.3
                    ))
                fig.update_layout(
                    title=f"{model} Forecast for {division} ({aggregation})",
                    xaxis_title="Date",
                    yaxis_title="Demand (MW)",
                    showlegend=True,
                    template=plotly_template,
                    hovermode='x unified'
                )
                st.plotly_chart(fig)
       
        # Model summary bar chart (Total MW Demand for 2025)
        st.subheader(f"Model Summary (Total MW Demand for 2025) for {division}")
        total_demands = {}
        for model in models:
            if f'{model}_Forecast' in forecast_df:
                total_demand = forecast_df[f'{model}_Forecast'].sum()
                total_demands[model] = total_demand
        fig = go.Figure()
        for model in total_demands:
            fig.add_trace(go.Bar(
                x=[model],
                y=[total_demands[model]],
                name=model,
                marker_color=plot_colors[model]
            ))
        fig.update_layout(
            title=f"Total Forecasted MW Demand for 2025 ({division})",
            xaxis_title="Model",
            yaxis_title="Total Demand (MW)",
            showlegend=True,
            template=plotly_template
        )
        st.plotly_chart(fig)
       
        # Forecast Model vs Actual Demand for First 2 Months
        st.subheader(f"Forecast Model vs Actual Demand for First 2 Months ({division})")
        standard_division = DIVISION_NAME_MAPPING.get(division, division)
        if standard_division in FORECAST_2_MONTHS and standard_division in ACTUAL_DEMAND_2_MONTHS:
            fig = go.Figure()
            forecast_data = FORECAST_2_MONTHS[standard_division]
            for model in models:
                if f'{model}_Forecast' in forecast_data:
                    fig.add_trace(go.Bar(
                        x=[model],
                        y=[forecast_data[f'{model}_Forecast']],
                        name=f'{model} Forecast',
                        marker_color=plot_colors[model]
                    ))
            fig.add_trace(go.Bar(
                x=['Actual'],
                y=[ACTUAL_DEMAND_2_MONTHS[standard_division]],
                name='Actual Demand',
                marker_color='#000000' # Black for actual demand
            ))
            fig.update_layout(
                title=f"Forecast vs Actual Demand for First 2 Months of 2025 ({division})",
                xaxis_title="Model",
                yaxis_title="Total Demand (MW)",
                showlegend=True,
                template=plotly_template,
                barmode='group'
            )
            st.plotly_chart(fig)
        else:
            st.warning(f"Data for 'Forecast vs Actual Demand' not available for {division}")
       
        # Multi-division comparison plot
        if len(selected_divisions) > 1:
            st.subheader("Multi-Division Forecast Comparison")
            fig = go.Figure()
            for div in selected_divisions:
                if div in division_data:
                    div_forecast = division_data[div]['forecast_df'][['Date'] + [f'{model}_Forecast' for model in models if f'{model}_Forecast' in division_data[div]['forecast_df']]]
                    div_forecast = div_forecast.iloc[:forecast_steps]
                    if aggregation != "Daily":
                        try:
                            div_forecast = div_forecast.resample('W' if aggregation == "Weekly" else 'M', on='Date').mean().reset_index()
                        except Exception as e:
                            st.error(f"Error in aggregating multi-division forecast for {div}: {str(e)}")
                            continue
                    mask = (div_forecast['Date'] >= start_date) & (div_forecast['Date'] <= end_date)
                    div_forecast = div_forecast[mask]
                    for model in models:
                        if f'{model}_Forecast' in div_forecast:
                            fig.add_trace(go.Scatter(
                                x=div_forecast['Date'], y=div_forecast[f'{model}_Forecast'],
                                mode='lines', name=f'{div} {model}', line=dict(color=plot_colors[model])
                            ))
            fig.update_layout(
                title="Multi-Division Forecast Comparison",
                xaxis_title="Date",
                yaxis_title="Demand (MW)",
                showlegend=True,
                template=plotly_template,
                hovermode='x unified'
            )
            # Use UUID to ensure unique key
            unique_key = f"multi_division_comparison_{'_'.join(selected_divisions)}_{uuid.uuid4()}"
            st.plotly_chart(fig, key=unique_key)
       
        # Download forecast data and report
        csv = forecast_df.to_csv(index=False)
        st.download_button(
            label=f"Download {division} Forecast Data",
            data=csv,
            file_name=f"2025_{division}_demand_forecasts.csv",
            mime="text/csv"
        )
        pdf_buffer = generate_pdf_report(division, forecast_df, metrics, average_ger, average_cef)
        st.download_button(
            label=f"Download {division} Forecast Report (PDF)",
            data=pdf_buffer,
            file_name=f"2025_{division}_forecast_report.pdf",
            mime="application/pdf"
        )
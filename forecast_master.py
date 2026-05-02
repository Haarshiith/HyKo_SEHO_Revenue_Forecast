#this is the main file that runs the entire forecasting pipeline for all countries, generates the forecasts, benchmarks the models, and saves the final outputs in a unified format. It also creates an interactive graph for easy comparison of forecasts across countries.
import pandas as pd
from prophet import Prophet
from prophet.diagnostics import cross_validation, performance_metrics
import plotly.express as px
import os
import logging

# Hide annoying informational logs from Prophet
logging.getLogger('prophet').setLevel(logging.WARNING)
logging.getLogger('cmdstanpy').setLevel(logging.ERROR)

def forecast_master_pipeline(file_path):
    print("Loading cleaned data...")
    df = pd.read_csv(file_path)
    
    current_folder = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(current_folder, 'Forecasts_Master_Summary')
    os.makedirs(output_dir, exist_ok=True)
    
    all_countries = df['Land'].unique()
    holiday_map = {
        'D': 'DE', 'USA': 'US', 'I': 'IT', 'E': 'ES', 
        'GB': 'GB', 'F': 'FR', 'CH': 'CH', 'A': 'AT'
    }

    all_forecasts_data = [] 
    metrics_data = []
    success_count = 0

    for country in all_countries:
        country_df = df[df['Land'] == country].copy()
        
        if len(country_df) < 12:
            continue 
            
        print(f"Training Model & Benchmarking: {country}...")
        m = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
        
        if country in holiday_map:
            m.add_country_holidays(country_name=holiday_map[country])
            
        m.fit(country_df)
        
        # --- BENCHMARKING ---
        wape_val = "N/A"
        rmse_val = "N/A"
        try:
            df_cv = cross_validation(m, initial='730 days', period='180 days', horizon='365 days', disable_tqdm=True)
            
            # 1. Calculate WAPE: (Sum of Absolute Errors / Sum of Actual Revenue)
            total_absolute_error = (df_cv['y'] - df_cv['yhat']).abs().sum()
            total_actual_revenue = df_cv['y'].sum()
            
            # Multiply by 100 to make it a readable percentage, and round to 2 decimals
            wape_val = round((total_absolute_error / total_actual_revenue) * 100, 2)
            
            # 2. Keep RMSE using the standard performance_metrics function
            df_p = performance_metrics(df_cv)
            rmse_val = round(df_p['rmse'].mean(), 2)
            
            print(f"   -> Accuracy: {wape_val}% WAPE")
        except Exception:
            pass
            
        metrics_data.append({
            'Country': country,
            'Historical_Months': len(country_df),
            'WAPE_(%)': wape_val,   # <-- Changed the column name here!
            'RMSE': rmse_val
        })
        
        # --- FORECASTING ---
        future = m.make_future_dataframe(periods=12, freq='MS') 
        forecast = m.predict(future)
        
        final_output = forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(12).copy()
        
        # NEW: Added " (80% Confidence Interval)" to the column names
        final_output = final_output.rename(columns={
            'ds': 'Date', 'yhat': 'Predicted_Revenue', 
            'yhat_lower': 'Worst_Case (80% Confidence Interval)', 
            'yhat_upper': 'Best_Case (80% Confidence Interval)'
        })
        
        # Force any negative predictions to stop at 0 (Updated to match new names)
        final_output['Predicted_Revenue'] = final_output['Predicted_Revenue'].clip(lower=0)
        final_output['Worst_Case (80% Confidence Interval)'] = final_output['Worst_Case (80% Confidence Interval)'].clip(lower=0)
        final_output['Best_Case (80% Confidence Interval)'] = final_output['Best_Case (80% Confidence Interval)'].clip(lower=0)
        
        final_output.insert(0, 'Country', country)
        all_forecasts_data.append(final_output)
        success_count += 1

    print("\n--- SAVING MASTER FILES ---")
    
    # Merge and SORT the dates so the graph lines draw cleanly left-to-right
    master_df = pd.concat(all_forecasts_data, ignore_index=True)
    master_df = master_df.sort_values(by=['Country', 'Date'])
    
    metrics_df = pd.DataFrame(metrics_data)
    final_combined_df = pd.merge(master_df, metrics_df, on='Country', how='left')
    
    # Format the Date for Excel
    final_combined_df['Date'] = final_combined_df['Date'].dt.strftime('%Y-%m')
    
    # 1. Save Unified Excel File
    excel_path = os.path.join(output_dir, 'Master_2026_Forecast_and_Benchmarks.xlsx')
    final_combined_df.to_excel(excel_path, index=False)
    print(f"Saved Unified Master Excel File to: {excel_path}")
    
    # 2. Save INTERACTIVE Plotly Graph
    fig = px.line(
        final_combined_df, 
        x='Date', 
        y='Predicted_Revenue', 
        color='Country',
        title='SEHO Systems: 2026 Revenue Forecast Comparison (Interactive)',
        markers=True
    )
    fig.update_traces(hovertemplate='<b>Date:</b> %{x}<br><b>Predicted Revenue:</b> %{y:,.2f}')
    
    graph_path = os.path.join(output_dir, 'Master_2026_Interactive_Graph.html')
    fig.write_html(graph_path)
    print(f"Saved Interactive Master Graph to: {graph_path}")
    
    print(f"\n✅ DONE! Successfully processed {success_count} countries.")

# This is the trigger that was missing!
if __name__ == "__main__":
    current_folder = os.path.dirname(os.path.abspath(__file__))
    clean_file = os.path.join(current_folder, 'clean_monthly_revenue.csv')
    
    if os.path.exists(clean_file):
        forecast_master_pipeline(clean_file)
    else:
        print("Error: clean_monthly_revenue.csv not found! Run data_prep.py first.")
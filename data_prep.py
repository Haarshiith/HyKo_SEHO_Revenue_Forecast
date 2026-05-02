# This script reads the original SEHO dataset, cleans it, and saves the cleaned data in both CSV and Excel formats.
import pandas as pd
import os

def clean_seho_data(file_path):
    print(f"Loading Excel data from {file_path}...")
    
    # We also specify engine='openpyxl' just to be safe
    df = pd.read_excel(file_path, skiprows=3, engine='openpyxl')
    
    columns_to_keep = ['Land', 'Jahr', 'Monat', 'AuftrNr', 'Umsatz']
    df = df[columns_to_keep]
    print(f"Original dataset rows: {len(df)}")

    print("Fixing immutable database entries...")
    df_orders = df.groupby(['AuftrNr', 'Land', 'Jahr', 'Monat'])['Umsatz'].sum().reset_index()
    df_orders = df_orders[df_orders['Umsatz'] > 0]
    print(f"Rows after fixing orders: {len(df_orders)}")

    df_monthly = df_orders.groupby(['Land', 'Jahr', 'Monat'])['Umsatz'].sum().reset_index()

    df_monthly['ds'] = pd.to_datetime(df_monthly['Jahr'].astype(str) + '-' + df_monthly['Monat'].astype(str) + '-01')
    df_monthly.rename(columns={'Umsatz': 'y'}, inplace=True)
    df_monthly = df_monthly[['Land', 'ds', 'y']]

    return df_monthly

if __name__ == "__main__":
    current_folder = os.path.dirname(os.path.abspath(__file__))
    
    # 1. Update the path to look inside the "dataset" subfolder
    file_name = 'seho_dataset.xlsx' 
    full_file_path = os.path.join(current_folder, 'dataset', file_name)
    
    # 2. Run the cleaning function
    cleaned_data = clean_seho_data(full_file_path)
    
    # 1. Save the CSV version (For Prophet / Python)
    output_csv = os.path.join(current_folder, 'clean_monthly_revenue.csv')
    cleaned_data.to_csv(output_csv, index=False)
    
    # 2. Save the Excel version (to view easily)
    output_excel = os.path.join(current_folder, 'clean_monthly_revenue.xlsx')
    cleaned_data.to_excel(output_excel, index=False)
    
    print(f"\nSUCCESS!")
    print(f"Saved Machine Learning data to: clean_monthly_revenue.csv")
    print(f"Saved Business Review data to: clean_monthly_revenue.xlsx")
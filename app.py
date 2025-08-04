import json
import dash
import geopandas as gpd
import pandas as pd
import numpy as np
from dash import dcc, html, dash_table
from dash.dependencies import Input, Output
import plotly.express as px
import plotly.graph_objects as go
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# File paths (update to your real paths)
EXCEL_PATH   = "data/DARe_NationalScenarios_Dataset_v1.xlsx"
POLYGON_PATH = "data/Local_Authority_Districts_May_2024.geojson"
FLOW_DATA_PATH = "data/OD_flow_2011_travel_time2.csv"
GNN_MODEL_PATH = "models/gnn_flow_model.pth"  # Path to your trained GNN model

# Replace with your own Mapbox token
MAPBOX_TOKEN = "pk.eyJ1IjoieXVoMjAyMyIsImEiOiJjbTRxeWRxaGsweDQ5MnJxczFpbmJyY28zIn0.noRYvCCzhPqymY5c7RIA0g"

# Load data
gdf_poly = gpd.read_file(POLYGON_PATH)
gdf_poly['LAD24CD'] = gdf_poly['LAD24CD'].astype(str)
poly_id_col = "LAD24CD"

# Create LAD name to code mapping
lad_name_to_code = dict(zip(gdf_poly['LAD24NM'], gdf_poly['LAD24CD']))
lad_code_to_name = dict(zip(gdf_poly['LAD24CD'], gdf_poly['LAD24NM']))
lad_names = sorted(gdf_poly['LAD24NM'].dropna().unique())

# Load flow data
try:
    flow_df = pd.read_csv(FLOW_DATA_PATH)
    flow_available = True
    print(f"Flow data loaded: {len(flow_df)} records")
    # Get unique LAD names for selection dropdown
    #lad_names = sorted(flow_df['origin_nm'].dropna().unique())

    print(f"Available LADs: {len(lad_names)} unique LADs")
except FileNotFoundError:
    print("Flow data not found - flow visualization will be disabled")
    flow_available = False
    flow_df = pd.DataFrame()
    #lad_names = []

geojson_data = json.loads(gdf_poly.to_json())

# Define socioeconomic variables to extract
SOCIOECONOMIC_VARS = ['Population', 'Household', 'Dwelling', 'Rents', 'Employment', 'wage']


# 'Total', 'work_home', 'underground', 'train', 'bus', 'taxi', 'motorcycle', 'car', 'passenger_car', 'bicycle', 'on_foot', 'other_method'

# Simple GNN Model Definition (you should replace this with your trained model architecture)
class FlowGNN(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, output_dim=1):
        super(FlowGNN, self).__init__()
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.gnn_layer1 = nn.Linear(hidden_dim * 2, hidden_dim)  # *2 for origin + destination features
        self.gnn_layer2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.output_layer = nn.Linear(hidden_dim // 2, output_dim)
        self.dropout = nn.Dropout(0.2)
        
    def forward(self, origin_features, dest_features):
        # Project features
        origin_proj = F.relu(self.input_projection(origin_features))
        dest_proj = F.relu(self.input_projection(dest_features))
        
        # Concatenate origin and destination features
        combined = torch.cat([origin_proj, dest_proj], dim=-1)
        
        # GNN layers
        x = F.relu(self.gnn_layer1(combined))
        x = self.dropout(x)
        x = F.relu(self.gnn_layer2(x))
        x = self.dropout(x)
        
        # Output layer
        flow_prediction = F.relu(self.output_layer(x))
        return flow_prediction

# Initialize GNN model (replace with your actual model loading)
def load_gnn_model():
    try:
        # Replace this with your actual model architecture and loading
        model = FlowGNN(input_dim=len(SOCIOECONOMIC_VARS))
        # model.load_state_dict(torch.load(GNN_MODEL_PATH, map_location='cpu'))
        model.eval()
        print("GNN model loaded successfully")
        return model
    except Exception as e:
        print(f"Could not load GNN model: {e}")
        print("Using dummy model for demonstration")
        model = FlowGNN(input_dim=len(SOCIOECONOMIC_VARS))
        return model

gnn_model = load_gnn_model()
scaler = StandardScaler()  # You should load your trained scaler

def get_numeric_column_options(sheet):
    df = all_sheets[sheet]
    num_cols = [c for c in df.columns if c not in [poly_id_col, 'LAD24CD', 'LAD21CD', 'LAD24NM',
                                                   'LONG', 'LAT', 'Area code', 'Area name'] and pd.api.types.is_numeric_dtype(df[c])]
    return [{"label": c, "value": c} for c in num_cols]

def extract_socioeconomic_data(year, all_sheets):
    """Extract socioeconomic data for a given year from all sheets"""
    combined_data = pd.DataFrame()
    
    # Initialize with LAD codes from the first sheet that has them
    for sheet_name, df in all_sheets.items():
        if 'LAD24CD' in df.columns:
            combined_data = df[['LAD24CD']].copy()
            break
    
    if combined_data.empty:
        print("No LAD24CD found in any sheet")
        return pd.DataFrame()
    
    # Convert year to string for column matching (Excel columns are often strings)
    year_str = str(year)
    
    # Debug: Print all sheet names and their columns to understand data structure
    print(f"\n=== DEBUG: Looking for socioeconomic data for year {year} ===")
    for sheet_name, df in all_sheets.items():
        print(f"Sheet '{sheet_name}': {list(df.columns[:10])}{'...' if len(df.columns) > 10 else ''}")
        # Check if this sheet has any of our target variables
        has_vars = [var for var in SOCIOECONOMIC_VARS if var in df.columns]
        if has_vars:
            print(f"  -> Contains variables: {has_vars}")
        if year_str in [str(col) for col in df.columns]:
            print(f"  -> Contains year column: {year_str}")
    print("=" * 60)
    
    # Extract data for each socioeconomic variable
    for var in SOCIOECONOMIC_VARS:
        var_data = None
        found_in_sheet = None
        
        # Strategy 1: Look for sheets with both the variable and year columns
        for sheet_name, df in all_sheets.items():
            df_cols_str = [str(col) for col in df.columns]
            
            if var in df.columns and year_str in df_cols_str:
                var_data = df[['LAD24CD', var, year_str]].copy()
                var_data = var_data.rename(columns={year_str: f"{var}_{year}"})
                found_in_sheet = sheet_name
                print(f"Found {var} data for year {year} in sheet {sheet_name}")
                break
        
        # Strategy 2: If not found, look for sheets with just the variable (time-invariant data)
        if var_data is None:
            for sheet_name, df in all_sheets.items():
                if var in df.columns and 'LAD24CD' in df.columns:
                    var_data = df[['LAD24CD', var]].copy()
                    var_data = var_data.rename(columns={var: f"{var}_{year}"})
                    found_in_sheet = sheet_name
                    print(f"Using {var} column directly (no year-specific data) from sheet {sheet_name}")
                    break
        
        # Strategy 3: Look for variations of the variable name
        if var_data is None:
            # Try different case variations or partial matches
            for sheet_name, df in all_sheets.items():
                df_cols_str = [str(col) for col in df.columns]
                
                # Look for columns that contain the variable name (case-insensitive)
                matching_cols = [col for col in df.columns if var.lower() in str(col).lower()]
                
                if matching_cols and 'LAD24CD' in df.columns:
                    # Use the first matching column
                    match_col = matching_cols[0]
                    
                    # Check if year data exists for this column
                    if year_str in df_cols_str:
                        var_data = df[['LAD24CD', match_col, year_str]].copy()
                        var_data = var_data.rename(columns={year_str: f"{var}_{year}"})
                        found_in_sheet = sheet_name
                        print(f"Found {var} as '{match_col}' with year {year} in sheet {sheet_name}")
                        break
                    else:
                        var_data = df[['LAD24CD', match_col]].copy()
                        var_data = var_data.rename(columns={match_col: f"{var}_{year}"})
                        found_in_sheet = sheet_name
                        print(f"Found {var} as '{match_col}' (no year-specific data) in sheet {sheet_name}")
                        break
        # Merge the variable data
        if var_data is not None:
            # Ensure LAD24CD is string type for consistent merging
            var_data['LAD24CD'] = var_data['LAD24CD'].astype(str)
            combined_data = combined_data.merge(var_data, on='LAD24CD', how='left')
            print(f"Successfully added {var} data for year {year} from sheet {found_in_sheet}")
        else:
            print(f"Could not find {var} data for year {year} in any sheet")
            # Add dummy column with zeros
            combined_data[f"{var}_{year}"] = 0
    
    print(f"Final combined data shape: {combined_data.shape}")
    print(f"Final combined data head: {combined_data.head()}")
    print(f"Final columns: {list(combined_data.columns)}")
    return combined_data

# Alternative approach: Try to understand your Excel structure first
def analyze_excel_structure(all_sheets):
    """Analyze the structure of your Excel file to understand data organization"""
    print("\n=== EXCEL STRUCTURE ANALYSIS ===")
    
    for sheet_name, df in all_sheets.items():
        print(f"\nSheet: '{sheet_name}'")
        print(f"  Shape: {df.shape}")
        print(f"  Columns: {list(df.columns)}")
        
        # Check for LAD codes
        lad_cols = [col for col in df.columns if 'LAD' in str(col).upper()]
        if lad_cols:
            print(f"  LAD columns: {lad_cols}")
        
        # Check for socioeconomic variables
        socio_cols = [col for col in df.columns if any(var.lower() in str(col).lower() for var in SOCIOECONOMIC_VARS)]
        if socio_cols:
            print(f"  Socioeconomic columns: {socio_cols}")
        
        # Check for year columns
        year_cols = [col for col in df.columns if str(col).isdigit() and len(str(col)) == 4]
        if year_cols:
            print(f"  Year columns: {year_cols[:5]}{'...' if len(year_cols) > 5 else ''}")
        
        # Sample some data
        if not df.empty:
            print(f"  Sample data (first 2 rows, first 5 cols):")
            print(df.iloc[:2, :5].to_string())
    print("=" * 50)

def predict_flows_with_gnn(socioeconomic_data, origin_areas, gnn_model, scaler):
    """Use GNN model to predict flows based on socioeconomic data"""
    try:
        # Prepare features (exclude LAD24CD)
        feature_columns = [col for col in socioeconomic_data.columns if col != 'LAD24CD']
        features = socioeconomic_data[feature_columns].fillna(0)
        
        # Standardize features
        try:
            features_scaled = scaler.fit_transform(features)  # In practice, use pre-fitted scaler
        except:
            features_scaled = features.values
        
        predicted_flows = []
        
        # Create area code to index mapping
        area_to_idx = {area: idx for idx, area in enumerate(socioeconomic_data['LAD24CD'])}
        
        # Generate predictions for each origin-destination pair
        for origin_area in origin_areas:
            if origin_area not in area_to_idx:
                continue
                
            origin_idx = area_to_idx[origin_area]
            origin_features = torch.tensor(features_scaled[origin_idx], dtype=torch.float32).unsqueeze(0)
            
            for dest_area in socioeconomic_data['LAD24CD']:
                if dest_area == origin_area:  # Skip intra-area flows
                    continue
                    
                dest_idx = area_to_idx[dest_area]
                dest_features = torch.tensor(features_scaled[dest_idx], dtype=torch.float32).unsqueeze(0)
                
                # Predict flow
                with torch.no_grad():
                    predicted_flow = gnn_model(origin_features, dest_features).item()
                
                # Scale up the prediction (adjust this multiplier based on your model)
                predicted_flow = max(0, predicted_flow * 1000)  # Scale to reasonable flow numbers
                
                if predicted_flow > 5:  # Only include significant flows
                    predicted_flows.append({
                        'orig_lad24': origin_area,
                        'dest_lad24': dest_area,
                        'origin_nm': lad_code_to_name.get(origin_area, origin_area),  # Simplified - you might want to map to actual names
                        'dest_nm': lad_code_to_name.get(dest_area, dest_area),
                        'Total': predicted_flow,
                        'Car_Driving': predicted_flow * 0.7,  # Dummy splits by mode
                        'Rail': predicted_flow * 0.1,
                        'Bus': predicted_flow * 0.1,
                        'On foot': predicted_flow * 0.05,
                        'Bicycle': predicted_flow * 0.03,
                        'WfH': predicted_flow * 0.02,
                        'Other': predicted_flow * 0.0,
                        'distance_meters': 50000,  # Dummy distance
                        'origin_long': 0,  # You'll need to add actual coordinates
                        'origin_lat': 0,
                        'workplace_long': 0,
                        'workplace_lat': 0
                    })
        
        predicted_df = pd.DataFrame(predicted_flows)
        print(f"Generated {len(predicted_df)} predicted flows")
        return predicted_df
        
    except Exception as e:
        print(f"Error in GNN prediction: {e}")
        return pd.DataFrame()

def add_coordinates_to_predictions(predicted_df, gdf_poly):
    """Add actual coordinates to predicted flows"""
    if predicted_df.empty:
        return predicted_df
    
    # Create coordinate mapping from polygon data
    coord_mapping = {}
    for idx, row in gdf_poly.iterrows():
        centroid = row.geometry.centroid
        coord_mapping[row['LAD24CD']] = {
            'lon': centroid.x,
            'lat': centroid.y
        }
    
    # Add coordinates to predictions
    for idx, row in predicted_df.iterrows():
        origin_coords = coord_mapping.get(row['orig_lad24'], {'lon': 0, 'lat': 0})
        dest_coords = coord_mapping.get(row['dest_lad24'], {'lon': 0, 'lat': 0})
        
        predicted_df.at[idx, 'origin_long'] = origin_coords['lon']
        predicted_df.at[idx, 'origin_lat'] = origin_coords['lat']
        predicted_df.at[idx, 'workplace_long'] = dest_coords['lon']
        predicted_df.at[idx, 'workplace_lat'] = dest_coords['lat']
        
        # Calculate actual distance
        if origin_coords['lon'] != 0 and dest_coords['lon'] != 0:
            distance = np.sqrt((dest_coords['lon'] - origin_coords['lon'])**2 + 
                             (dest_coords['lat'] - origin_coords['lat'])**2) * 111000  # Rough conversion to meters
            predicted_df.at[idx, 'distance_meters'] = distance
    
    return predicted_df

def prepare_flow_data(flow_df, flow_mode, min_flow=5, sample_size=None, selected_lads=None, top_n=10):
    """Prepare flow data for visualization with top N flows for selected LADs"""
    if flow_df.empty:
        return pd.DataFrame()
    
    print(f"Available columns in flow_df: {list(flow_df.columns)}")
    print(f"Using flow mode: {flow_mode}")
    
    # Clean and filter data
    plot_df = flow_df.copy()
    plot_df = plot_df.replace([np.inf, -np.inf], 0)
    plot_df = plot_df.dropna(subset=['origin_long', 'origin_lat', 'workplace_long', 'workplace_lat'])
    
    # Filter out intra-regional flows
    plot_df = plot_df[plot_df['orig_lad24'] != plot_df['dest_lad24']]
    
    # Check if flow_mode column exists and filter by it
    if flow_mode and flow_mode in plot_df.columns:
        plot_df[flow_mode] = pd.to_numeric(plot_df[flow_mode], errors='coerce').fillna(0)
        plot_df = plot_df[plot_df[flow_mode] >= min_flow]
        print(f"Filtered by {flow_mode} >= {min_flow}: {len(plot_df)} flows remaining")
    else:
        print(f"Warning: Flow mode '{flow_mode}' not found in data columns: {list(plot_df.columns)}")
        if 'Total' in plot_df.columns:
            plot_df['Total'] = pd.to_numeric(plot_df['Total'], errors='coerce').fillna(0)
            plot_df = plot_df[plot_df['Total'] >= min_flow]
            flow_mode = 'Total'  # Fallback to Total
            print(f"Using 'Total' as fallback. Filtered to {len(plot_df)} flows")
        else:
            print("No suitable flow column found!")
            return pd.DataFrame()
    
    # Filter by selected LADs if specified
    if selected_lads and len(selected_lads) > 0:
        origin_mask = plot_df['origin_nm'].isin(selected_lads)
        dest_mask = plot_df['dest_nm'].isin(selected_lads)
        plot_df = plot_df[origin_mask | dest_mask]
        
        filtered_flows = []
        for lad in selected_lads:
            if flow_mode in plot_df.columns:
                origin_flows = plot_df[plot_df['origin_nm'] == lad].nlargest(top_n, flow_mode)
                dest_flows = plot_df[plot_df['dest_nm'] == lad].nlargest(top_n, flow_mode)
            else:
                origin_flows = plot_df[plot_df['origin_nm'] == lad].nlargest(top_n, 'Total')
                dest_flows = plot_df[plot_df['dest_nm'] == lad].nlargest(top_n, 'Total')
            
            filtered_flows.append(origin_flows)
            filtered_flows.append(dest_flows)
        
        if filtered_flows:
            plot_df = pd.concat(filtered_flows).drop_duplicates()
        else:
            plot_df = pd.DataFrame()
        
        print(f"Filtered to {len(plot_df)} top flows for {len(selected_lads)} selected LADs")

    # Sort by the selected flow mode
    if flow_mode in plot_df.columns:
        plot_df = plot_df.sort_values(flow_mode, ascending=False)
        print(f"Sorted by {flow_mode}")
    else:
        plot_df = plot_df.sort_values('Total', ascending=False)
        print("Sorted by Total (fallback)")
    
    # Sample if requested and no specific LADs selected
    if sample_size and len(plot_df) > sample_size and (not selected_lads or len(selected_lads) == 0):
        plot_df = plot_df.head(sample_size)
    
    plot_df['distance'] = plot_df['distance_meters']
    
    # Log transform for better visualization
    if flow_mode in plot_df.columns and len(plot_df) > 0:
        plot_df[flow_mode] = pd.to_numeric(plot_df[flow_mode], errors='coerce').fillna(0)
        if plot_df[flow_mode].max() > 0:
            plot_df['log_flow'] = np.log1p(plot_df[flow_mode])
            if plot_df['log_flow'].max() > plot_df['log_flow'].min():
                plot_df['norm_flow'] = (plot_df['log_flow'] - plot_df['log_flow'].min()) / \
                                       (plot_df['log_flow'].max() - plot_df['log_flow'].min())
            else:
                plot_df['norm_flow'] = 0.5
        else:
            plot_df['norm_flow'] = 0.0
    else:
        plot_df['norm_flow'] = 0.5
    
    return plot_df


def get_top_destinations_table(flow_df, selected_lad, flow_mode='Total'):
    """Get top 10 destinations for a selected LAD"""
    if flow_df.empty or not selected_lad:
        print(f"No data available: flow_df empty={flow_df.empty}, selected_lad={selected_lad}")
        return pd.DataFrame()
    
    print(f"Filtering flows for LAD: {selected_lad}, Flow mode: {flow_mode}")
    print(f"Flow_df columns: {list(flow_df.columns)}")
    
    # Filter flows from the selected LAD
    lad_flows = flow_df[flow_df['origin_nm'] == selected_lad].copy()
    
    if lad_flows.empty:
        print(f"No flows found for origin LAD: {selected_lad}")
        return pd.DataFrame()
    
    # Ensure flow_mode exists in the DataFrame
    if flow_mode not in lad_flows.columns:
        print(f"Flow mode '{flow_mode}' not found in columns: {list(lad_flows.columns)}")
        if 'Total' in lad_flows.columns:
            flow_mode = 'Total'
            print("Falling back to 'Total' flow mode")
        else:
            print("No suitable flow column found")
            return pd.DataFrame()
    
    # Sort by the selected flow mode and get top 10
    top_destinations = lad_flows.nlargest(10, flow_mode)
    
    # Create clean table
    table_data = top_destinations[['dest_nm', flow_mode, 'distance_meters']].copy()
    table_data = table_data.rename(columns={
        'dest_nm': 'Destination',
        flow_mode: f'{flow_mode} Flow',
        'distance_meters': 'Distance (m)'
    })
    table_data['Distance (m)'] = table_data['Distance (m)'].round(0).astype(int)
    table_data[f'{flow_mode} Flow'] = table_data[f'{flow_mode} Flow'].round(0).astype(int)
    
    print(f"Returning {len(table_data)} rows for top destinations")
    return table_data

# Read all sheets into a dict of DataFrames
all_sheets = pd.read_excel(EXCEL_PATH, sheet_name=None)

# Initialize Dash app
app = dash.Dash(__name__)
app.config.suppress_callback_exceptions = True

# Pre-compute dropdown options for data sheets and columns
sheet_names = list(all_sheets.keys())

# Available years for prediction
available_years = [ "Y2020", "Y2025", "Y2030", "Y2035", "Y2040", "Y2043"]

def get_column_options(sheet):
    cols = [c for c in all_sheets[sheet].columns if c != poly_id_col and c not in ['LAD24CD', 'LAD21CD', 'LAD24NM',
                                                                                    'LONG', 'LAT', 'Area code', 'Area name']]
    return [{"label": c, "value": c} for c in cols]

# Flow visualization options
flow_mode_options = [
    {"label": "Total Flows", "value": "Total"},
    {"label": "Car Driving", "value": "car"},
    {"label": "Rail", "value": "train"},
    {"label": "Bus", "value": "bus"},
    {"label": "On Foot", "value": "on_foot"},
    {"label": "Bicycle", "value": "bicycle"},
    {"label": "Work from Home", "value": "work_home"},
    {"label": "Other", "value": "other_method"}
]


# 'Total', 'work_home', 'underground', 'train', 'bus', 'taxi', 'motorcycle', 'car', 'passenger_car', 'bicycle', 'on_foot', 'other_method'

# Flow data source options
flow_source_options = [
    {"label": "Historical Data", "value": "historical"},
    {"label": "GNN Predictions", "value": "predicted"}
]

# Layout
app.layout = html.Div(
    style={'display': 'flex', 'height': '100vh'}, children=[
    # Left side (40%)
    html.Div(style={'width': '40%', 'display': 'flex', 'flexDirection': 'column'}, 
        children=[
            # Top: selection bars (auto height)
            html.Div(style={'flex': '0 0 auto', 'padding': '20px', 'overflow': 'auto'}, children=[
                html.Label("Select Base Map Data:", style={'fontSize': '18px', 'fontWeight': 'bold'}),
                dcc.Dropdown(
                    id='sheet-dropdown',
                    options=[{"label": s, "value": s} for s in sheet_names],
                    value=sheet_names[0]
                ),
                html.Br(),
                
                html.Label("Select Column to Map:", style={'fontSize': '18px', 'fontWeight': 'bold'}),
                dcc.Dropdown(
                    id='column-dropdown',
                    options=get_column_options(sheet_names[0]),
                    value=get_column_options(sheet_names[0])[0]['value']
                ),
                html.Br(),
                
                # Flow controls
                html.Div([
                    html.Label("Show Commuting Flows:", style={'fontSize': '18px', 'fontWeight': 'bold'}),
                    dcc.Checklist(
                        id='show-flows-toggle',
                        options=[{"label": "Enable Flow Visualization", "value": "show"}],
                        value=[] if not flow_available else [],
                        style={'margin': '5px 0'}
                    ),
                    
                    # Flow data source selection
                    html.Label("Flow Data Source:", style={'fontSize': '18px', 'fontWeight': 'bold'}),
                    dcc.RadioItems(
                        id='flow-source-radio',
                        options=flow_source_options if flow_available else [{"label": "No flow data available", "value": "none", "disabled": True}],
                        value="historical" if flow_available else "none",
                        style={'margin': '5px 0'}
                    ),
                    
                    # Year selection for GNN predictions
                    html.Label("Select Year for GNN Prediction:", style={'fontSize': '18px', 'fontWeight': 'bold'}),
                    dcc.Dropdown(
                        id='prediction-year-dropdown',
                        options=[{"label": str(year), "value": year} for year in available_years] if flow_available else [],
                        value=2025 if flow_available else None
                    ),
                    
                    html.Label("Flow Type:", style={'fontSize': '18px', 'fontWeight': 'bold'}),
                    dcc.Dropdown(
                        id='flow-mode-dropdown',
                        options=flow_mode_options if flow_available else [],
                        #value="Total" if flow_available else None
                        value="Total" if flow_available else None,  # Keep default as "Total"
                        placeholder="Select flow type..." if flow_available else "No flow data available"
                    ),
                    
                    # LAD selection dropdown (renamed from origins)
                    html.Label("Select LAD (Leave empty for all):", style={'fontSize': '18px', 'fontWeight': 'bold'}),
                    dcc.Dropdown(
                        id='lad-selection-dropdown',
                        options=[{"label": lad, "value": lad} for lad in lad_names] if flow_available else [],
                        value=[],
                        multi=True,
                        placeholder="Select LADs to filter flows..." if flow_available else "No flow data available"
                    ),
                    
                    # New slider for number of flows to show
                    html.Label("Number of Top Flows per LAD:", style={'fontSize': '18px', 'fontWeight': 'bold'}),
                    dcc.Slider(
                        id='top-flows-slider',
                        min=5,
                        max=50,
                        step=5,
                        value=10,
                        marks={i: str(i) for i in [5, 10, 15, 20, 30, 40, 50]}
                    ),
                    
                    html.Label("Min Flow Volume:", style={'fontSize': '18px', 'fontWeight': 'bold'}),
                    dcc.Slider(
                        id='min-flow-slider',
                        min=2,
                        max=100,
                        step=10,
                        value=50 if flow_available else 2,
                        marks={i: str(i) for i in [2, 5, 10, 25, 50, 100]}
                    ),
                    
                    html.Label("Sample Size (when no LAD selected):", style={'fontSize': '18px', 'fontWeight': 'bold'}),
                    dcc.Slider(
                        id='sample-size-slider',
                        min=0,
                        max=5000,
                        step=100,
                        value=1000 if flow_available else 0,
                        marks={i: str(i) if i > 0 else 'All' for i in [0, 500, 1000, 2000, 5000]}
                    ),
                ]) if flow_available else html.Div([
                    html.P("Flow data not available", style={'color': 'red', 'fontStyle': 'italic', 'fontSize': '16px'})
                ]),
                
                html.Br(),

                # Table selection controls
                html.Label("Select LAD for Destinations Table:", style={'fontSize': '18px', 'fontWeight': 'bold'}),
                dcc.Dropdown(
                    id='table-lad-dropdown',
                    options=[{"label": lad, "value": lad} for lad in lad_names] if flow_available else [],
                    value=lad_names[0] if lad_names else None,
                    placeholder="Select LAD to see top destinations..." if flow_available else "No flow data available"
                ),

            ]),
            
            # Bottom: table (fills rest of height)
            html.Div(style={'flex': '1 1 0', 'padding': '20px', 'minHeight': '200px'}, children=[
                html.H4("Top 10 Destinations", style={'marginBottom': '10px'}),
                dash_table.DataTable(
                    id='destinations-table',
                    columns=[],
                    data=[],
                    style_cell={'textAlign': 'left'},
                    style_header={'backgroundColor': 'lightblue', 'fontWeight': 'bold'},
                    style_data={'backgroundColor': 'lightgray'},
                    style_table={'height': '100%', 'overflowY': 'auto'}
                ),
            ]),
        ]),
    
    # Right side (60%): Map
    html.Div(style={'width': '60%',
                    'height': '100vh',
                    'margin': '0',
                    'padding': '0',
                    'display': 'flex',
                    'flexDirection': 'column'}, 
             children=[
                dcc.Graph(
                    id='choropleth-map', 
                    style={'height': '100%', 'width': '100%'}
                ),
            ]),
])

# Callbacks
@app.callback(
    [Output('column-dropdown', 'options'),
     Output('column-dropdown', 'value')],
    [Input('sheet-dropdown', 'value')]
)
def update_column_options(selected_sheet):
    col_options = get_column_options(selected_sheet)
    return col_options, col_options[0]['value']

# Main map callback with updated flow handling
@app.callback(
    Output('choropleth-map', 'figure'),
    [Input('sheet-dropdown', 'value'),
     Input('column-dropdown', 'value'),
     Input('show-flows-toggle', 'value'),
     Input('flow-source-radio', 'value'),
     Input('prediction-year-dropdown', 'value'),
     Input('flow-mode-dropdown', 'value'),
     Input('lad-selection-dropdown', 'value'),
     Input('top-flows-slider', 'value'),
     Input('min-flow-slider', 'value'),
     Input('sample-size-slider', 'value')]
)
def update_map(selected_sheet, selected_col, show_flows, flow_source, prediction_year, 
               flow_mode, selected_lads, top_flows, min_flow, sample_size):
    #selected_col = str(selected_col)
    for sheet_name, dfi in all_sheets.items():
        dfi.columns    = dfi.columns.astype(str)

    df = all_sheets[selected_sheet]
    # Debug: Print flow mode being used
    print(f"Selected flow mode: {flow_mode}")
    
    # Debug: Print available columns
    print(f"DataFrame columns: {list(df.columns)}")
    print(f"Selected column: {selected_col}")
    
    # Check if LAD24CD exists in the dataframe, if not try common alternatives
    merge_col = None
    possible_id_cols = ['LAD24CD', 'LAD21CD', 'LAD20CD', 'LAD23CD', poly_id_col]
    
    for col in possible_id_cols:
        if col in df.columns:
            merge_col = col
            break
    
    map_center_lat = gdf_poly.geometry.centroid.y.mean() + 2.0
    map_center_lon = gdf_poly.geometry.centroid.x.mean()
    
    if merge_col is None:
        fig = px.choropleth_mapbox(
            gdf_poly,
            geojson=json.loads(gdf_poly.to_json()),
            locations=poly_id_col,
            featureidkey=f"properties.{poly_id_col}",
            mapbox_style="carto-positron",
            zoom=5.6,
            center={"lat": map_center_lat, "lon": map_center_lon},
            opacity=0.7,
        )
        fig.update_layout(
            margin={"r":20,"t":20,"l":20,"b":20},
            annotations=[{
                'text': f"No matching ID column found!<br>Available columns: {', '.join(df.columns[:5])}...",
                'xref': "paper", 'yref': "paper",
                'showarrow': False,
                'font': {'size': 14},
                'x': 0.5, 'y': 0.5,
            }]
        )
        return fig
    
    # Join the data to the polygons (left join)
    merged = gdf_poly.merge(df, how='left', left_on=poly_id_col, right_on=merge_col, suffixes=('', '_data'))
    
    # Check if selected column exists in merged dataframe
    if selected_col not in merged.columns:
        fig = px.choropleth_mapbox(
            gdf_poly,
            geojson=json.loads(gdf_poly.to_json()),
            locations=poly_id_col,
            featureidkey=f"properties.{poly_id_col}",
            mapbox_style="carto-positron",
            zoom=5.6,
            center={"lat": map_center_lat, "lon": map_center_lon},
            opacity=0.7,
        )
        fig.update_layout(
            margin={"r":20,"t":20,"l":20,"b":20},
            annotations=[{
                'text': f"Column '{selected_col}' not found!<br>Available columns: {', '.join([c for c in merged.columns if c != poly_id_col][:10])}",
                'xref': "paper", 'yref': "paper",
                'showarrow': False,
                'font': {'size': 12},
                'x': 0.5, 'y': 0.5,
            }]
        )
        return fig

    # Check if selected_col is numeric
    if not pd.api.types.is_numeric_dtype(merged[ selected_col ]):
        hover_name_col = 'LAD24NM'
        fig = px.choropleth_mapbox(
            merged,
            geojson=json.loads(merged.to_json()),
            locations=poly_id_col,
            color=None,
            featureidkey=f"properties.{poly_id_col}",
            mapbox_style="carto-positron",
            zoom=5.6,
            center={"lat": map_center_lat, "lon": map_center_lon},
            opacity=0.7,
            hover_name=hover_name_col,
        )
        
        fig.update_layout(
            margin={"r":20,"t":20,"l":20,"b":20},
            annotations=[{
                'text': "Selected column is not numeric!",
                'xref': "paper", 'yref': "paper",
                'showarrow': False,
                'font': {'size': 20},
                'x': 0.5, 'y': 0.5,
            }]
        )
    else:
        # Create base choropleth map for numeric columns
        hover_name_col = 'LAD24NM'
        possible_name_cols = ['LAD24NM_x', 'LAD24NM_y', 'LAD24NM', 'LAD21NM', 'name', 'Name']
        for col in possible_name_cols:
            if col in merged.columns:
                hover_name_col = col
                break
        
        fig = px.choropleth_mapbox(
            merged,
            geojson=json.loads(merged.to_json()),
            locations=poly_id_col,
            color=selected_col,
            featureidkey=f"properties.{poly_id_col}",
            mapbox_style="carto-positron",
            color_continuous_scale='Purples_r',
            zoom=5.6,
            center={"lat": map_center_lat, "lon": map_center_lon},
            opacity=0.7,
            hover_name=hover_name_col,
            hover_data=[selected_col]
        )

    # Add flow overlays if enabled
    if flow_available and 'show' in show_flows and flow_mode:
        # Determine which flow data to use
        if flow_source == "predicted":
            print(f"Generating GNN predictions for year {prediction_year}")
            
            # Extract socioeconomic data for the selected year
            socioeconomic_data = extract_socioeconomic_data(prediction_year, all_sheets)
            
            if not socioeconomic_data.empty:
                # Use selected LADs or sample of areas for prediction
                if selected_lads and len(selected_lads) > 0:
                    # Map LAD names to LAD codes (simplified - you may need to create proper mapping)
                    origin_areas = selected_lads[:5]  # Limit for performance
                else:
                    # Use a sample of areas for prediction
                    origin_areas = socioeconomic_data['LAD24CD'].sample(min(10, len(socioeconomic_data))).tolist()
                
                # Generate predictions using GNN
                predicted_flows = predict_flows_with_gnn(socioeconomic_data, origin_areas, gnn_model, scaler)
                
                if not predicted_flows.empty:
                    # Add coordinates to predicted flows
                    predicted_flows = add_coordinates_to_predictions(predicted_flows, gdf_poly)
                    
                    # Use predicted flows for visualization - pass flow_mode parameter
                    plot_df = prepare_flow_data(predicted_flows, flow_mode, min_flow=min_flow, 
                                              sample_size=sample_size if sample_size > 0 else None, 
                                              selected_lads=selected_lads, top_n=top_flows)
                else:
                    plot_df = pd.DataFrame()
            else:
                plot_df = pd.DataFrame()
                
        else:  # Use historical data
            sample_size_val = sample_size if sample_size > 0 else None
            # Pass flow_mode parameter to prepare_flow_data
            plot_df = prepare_flow_data(flow_df, flow_mode, min_flow=min_flow, sample_size=sample_size_val, 
                                      selected_lads=selected_lads, top_n=top_flows)
        
        if not plot_df.empty and flow_mode in plot_df.columns:
            #flow_values = pd.to_numeric(plot_df[flow_mode], errors='coerce').fillna(0)
            # Use the selected flow mode for visualization
            flow_values = plot_df[flow_mode].copy()
            
            # Convert to numeric and handle any issues
            flow_values = pd.to_numeric(flow_values, errors='coerce').fillna(0)
            
            if len(plot_df) > 0 and flow_values.sum() > 0:
                print(f"Visualizing {len(plot_df)} flows using {flow_mode} mode")
                print(f"Flow values: min={flow_values.min()}, max={flow_values.max()}, sum={flow_values.sum()}")
                
                # Normalize line widths and opacity based on flow values
                max_flow = flow_values.max()
                min_flow_val = flow_values.min()
                
                if max_flow > min_flow_val and max_flow > 0:
                    norm_flows = (flow_values - min_flow_val) / (max_flow - min_flow_val)
                else:
                    norm_flows = pd.Series([0.5] * len(flow_values), index=flow_values.index)
                
                # Count flows actually plotted
                flows_plotted = 0
                
                # Add flow lines
                for idx, row in plot_df.iterrows():
                    flow_val = flow_values.loc[idx]
                    if flow_val <= 0:
                        continue
                    flows_plotted += 1
                    norm_flow = norm_flows.loc[idx]
                    
                    base_width = 0.5
                    max_width = 4
                    line_width = base_width + (max_width - base_width) * norm_flow
                    line_opacity = max(0.4, 0.8 * norm_flow)
                    intensity = 0.3 + 0.7 * norm_flow
                    
                    # Color based on flow source
                    if flow_source == "predicted":
                        red_component = int(50 + 100 * (1-intensity))
                        green_component = int(150 + 105 * intensity)
                        blue_component = int(255)
                    else:
                        red_component = int(255)
                        green_component = int(140 + 115 * intensity)
                        blue_component = int(20 * (1 - intensity))

                    color = f'rgba({red_component}, {green_component}, {blue_component}, {line_opacity})'
            
                    fig.add_trace(go.Scattermapbox(
                        mode="lines",
                        lon=[row['origin_long'], row['workplace_long']],
                        lat=[row['origin_lat'], row['workplace_lat']],
                        line=dict(width=line_width, color=color),
                        hovertemplate=f"<b>Flow: {row['origin_nm']} → {row['dest_nm']}</b><br>" +
                                      f"{flow_mode}: {flow_val:,.1f}<br>" +
                                      f"Total: {row.get('Total', 'N/A'):,.1f}<br>" +
                                      f"Distance: {row['distance']:.0f} meters<br>" +
                                      f"Source: {flow_source}<br>" +
                                      "<extra></extra>",
                        showlegend=False,
                        name="Commuting Flow"
                    ))
                
                print(f"Actually plotted {flows_plotted} flows with {flow_mode} > 0")
                
                # Add flow statistics annotation with source information
                total_flows_count = flows_plotted
                total_flow_volume = flow_values.sum()
                
                # Build annotation text
                source_text = "Historical Data" if flow_source == "historical" else f"GNN Prediction ({prediction_year})"
                
                lad_info = ""
                if selected_lads and len(selected_lads) > 0:
                    if len(selected_lads) <= 3:
                        lad_info = f"LADs: {', '.join(selected_lads)}<br>"
                    else:
                        lad_info = f"LADs: {len(selected_lads)} selected<br>"
                else:
                    lad_info = "LADs: All<br>"
                
                fig.add_annotation(
                    x=0.02, y=0.98,
                    xref="paper", yref="paper",
                    text=f"<b>Flow Overlay ({flow_mode})</b><br>" +
                         f"Source: {source_text}<br>" +
                         lad_info +
                         f"Top flows per LAD: {top_flows}<br>" +
                         f"Flows shown: {total_flows_count:,}<br>" +
                         f"Total {flow_mode} volume: {total_flow_volume:,.0f}",
                    showarrow=False,
                    align="left",
                    bgcolor="rgba(255,255,255,0.9)",
                    bordercolor="rgba(0,0,0,0.3)",
                    borderwidth=1,
                    font=dict(size=10)
                )
            else:
                print(f"No flows found for mode {flow_mode} with current filters")
                print(f"Data shape: {plot_df.shape}, Flow sum: {flow_values.sum()}")
        else:
            if plot_df.empty:
                print("Plot dataframe is empty")
            else:
                print(f"Flow mode '{flow_mode}' not found in plot_df columns: {list(plot_df.columns)}")

    fig.update_layout(margin={"r":20,"t":20,"l":20,"b":20})
    return fig

# Table callback to show top destinations for selected LAD
@app.callback(
    [Output('destinations-table', 'data'),
     Output('destinations-table', 'columns')],
    [Input('table-lad-dropdown', 'value'),
     Input('flow-mode-dropdown', 'value'),
     Input('flow-source-radio', 'value'),
     Input('prediction-year-dropdown', 'value')]
)
def update_destinations_table(selected_lad, flow_mode, flow_source, prediction_year):
    if not selected_lad or not flow_mode:
        print("No LAD or flow mode selected")
        return [], []
    
    print(f"Updating table for LAD: {selected_lad}, Flow mode: {flow_mode}, Source: {flow_source}, Year: {prediction_year}")
    
    # Determine which flow data to use
    if flow_source == "predicted":
        socioeconomic_data = extract_socioeconomic_data(prediction_year, all_sheets)
        
        if not socioeconomic_data.empty:
            # Map LAD name to LAD code if necessary
            # Assuming lad_names contains LAD names, but flow_df uses LAD codes
            lad_code = selected_lad  # Modify this if you have a mapping
            predicted_flows = predict_flows_with_gnn(socioeconomic_data, [lad_code], gnn_model, scaler)
            
            if not predicted_flows.empty:
                predicted_flows = add_coordinates_to_predictions(predicted_flows, gdf_poly)
                table_df = get_top_destinations_table(predicted_flows, selected_lad, flow_mode)
            else:
                print("No predicted flows generated")
                table_df = pd.DataFrame()
        else:
            print("No socioeconomic data for selected year")
            table_df = pd.DataFrame()
    else:
        table_df = get_top_destinations_table(flow_df, selected_lad, flow_mode)
    
    if table_df.empty:
        print("Table data is empty")
        return [], []
    
    columns = [{"name": col, "id": col} for col in table_df.columns]
    data = table_df.to_dict('records')
    
    print(f"Table updated with {len(data)} rows")
    return data, columns

# Run the app
if __name__ == "__main__":
    app.run(debug=True)
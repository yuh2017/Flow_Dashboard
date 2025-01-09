import json
import dash
import geopandas as gpd
import pandas as pd
from dash import dcc, html
from dash.dependencies import Input, Output
import plotly.graph_objects as go
import plotly.express as px
from dash.exceptions import PreventUpdate

# Replace with your own Mapbox token
MAPBOX_TOKEN = "pk.eyJ1IjoieXVoMjAyMyIsImEiOiJjbTRxeWRxaGsweDQ5MnJxczFpbmJyY28zIn0.noRYvCCzhPqymY5c7RIA0g"

# Replace with your file path
gdf = gpd.read_file("data/output_geojson.geojson")

# Example polygon coordinates (must be closed: last point == first point)
# 1. Load the GeoJSON data
with open("data/output_geojson.geojson", "r") as f:
    geojson_data = json.load(f)

# print( gdf.columns )
# 2. Create a Dash application
app = dash.Dash(__name__)
app.config.suppress_callback_exceptions = True


# For demonstration, let's assume your GeoJSON polygons have
# a property "region_id" that uniquely identifies each feature.
# We'll define a `locations` list and a matching `z` value for each region.

# Example: Suppose your geojson has 3 polygons with "region_id" = 1, 2, 3
# and you want to map them to some values
numbers_list = list(range(1, 375))
Tot_HH      = gdf.Tot_HH.tolist()

# 3. Create the figure with Choroplethmapbox
fig = go.Figure(
    go.Choroplethmapbox(
        geojson   = geojson_data,
        locations = gdf.index,
        # locations = numbers_list,         # must match feature.id or feature.properties.<key>
        z = gdf['Tot_HH'],                # values to be color-coded
        featureidkey = "properties.OBJECTID",  # change this to the matching property in your GeoJSON
        colorscale = "Viridis",
        marker_opacity = 0.7,
        marker_line_width = 1,
        text=gdf['LAD21NM'],  # Hover text
        hoverinfo="text+z",
    )
)

# Sequential (single-hue or multi-hue gradients):
# "Blues", "Greens", "Reds", "Greys", "Oranges", "Purples"
# "YlOrRd", "YlOrBr", "YlGnBu", "BuGn", "BuPu", etc.
# "Viridis", "Cividis", "Plasma", "Inferno", "Magma"
# Diverging (transitions from one color to another through a midpoint):
# "RdBu", "RdYlBu", "RdYlGn", "Spectral", "PiYG", "PuOr", etc.
# Cyclic (colors cycle and repeat, useful for phase data):
# "Rainbow", "Sinebow"
# Miscellaneous / Legacy:

# "Jet", "Hot", "Blackbody", "Earth", "Electric", "Portland", "Picnic"
fig2 = go.Figure(
    go.Choroplethmapbox(
        geojson   = geojson_data,
        locations = gdf.index,
        # locations = numbers_list,         # must match feature.id or feature.properties.<key>
        z = gdf['Tot_Commut'],                # values to be color-coded
        featureidkey = "properties.OBJECTID",  # change this to the matching property in your GeoJSON
        colorscale = "Cividis",
        marker_opacity = 0.7,
        marker_line_width = 1,
        text=gdf['LAD21NM'],  # Hover text
        hoverinfo="text+z",
    )
)


# 4. Configure Mapbox layout


fig.update_layout(
    mapbox_style="carto-positron",
    mapbox_accesstoken=MAPBOX_TOKEN,
    mapbox_zoom=5,
    mapbox_center={"lat": 52.7175, "lon": -1.6544},
    dragmode='lasso'
)

fig2.update_layout(
    mapbox_style="carto-positron",
    mapbox_accesstoken=MAPBOX_TOKEN,
    mapbox_zoom=5,
    mapbox_center={"lat": 52.7175, "lon": -1.6544},
    dragmode='lasso'
)


# Create a DataFrame for the table and static  bar plot
app.layout = html.Div(className='main-wrapper', children=[
    # Left Column
        html.Div(
            [
                dcc.Graph(
                    id='choropleth-map1', 
                    figure=fig, 
                    config={'scrollZoom': True, 'displayModeBar': True} )],
            className='map-container',
            # style={'width': '50%', 'height': '50%'}
        ),

        html.Div(
            [
                dcc.Graph(
                    id='choropleth-map2', 
                    figure=fig2, 
                    config={'scrollZoom': True, 'displayModeBar': True} )],
            className='map-container',
            # style={'width': '50%', 'height': '40%'}
        ),
        
        html.Div(
            [
                dcc.Graph(id='bar-plot')
            ],
            className='bar-container',
            # style={'width': '50%', 'height': 'auto'}
        ),

        html.Div(
            [
                dcc.Graph(id='scatter-plot')
            ],
            className='scatter-container',
            # style={'width': '50%', 'height': 'auto'}
        )    
    ], 
)
    

@app.callback(
    Output('bar-plot', 'figure'),
    [Input('choropleth-map1', 'selectedData')]
)
def update_bar_plot(selectedData):
    if selectedData is None:
        return px.bar(title='Select regions on the map to see the population')
    selected_indices = [point['pointIndex'] for point in selectedData['points']]
    selected_gdf = gdf.iloc[selected_indices]
    bar_fig = px.bar(selected_gdf, x='LAD21NM', y='Tot_HH', title='Population by County')
    return bar_fig

@app.callback(
    Output("scatter-plot", "figure"),
    Input("choropleth-map2", "selectedData")
)
def update_scatter_plot(selectedData):
    """
    If the user selects certain points/polygons on the right map,
    create a new scatter plot from that selection.
    """
    if not selectedData or "points" not in selectedData:
        return px.scatter(title="No selection on the right map")

    selected_indices = [point['pointIndex'] for point in selectedData['points']]
    selected_gdf = gdf.iloc[selected_indices]

    # Example scatter plot (GDP vs. Life Expectancy)
    fig = px.scatter(selected_gdf, x="Tot_HH", y="Bus", 
                     size="Household", title="Tot_HH vs Bus (Selected)")
    return fig





# 6. Run server
if __name__ == "__main__":
    app.run_server(debug=True)

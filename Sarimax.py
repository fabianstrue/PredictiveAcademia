
import pmdarima as pm
import pandas as pd
from main import format_cvs

df = format_cvs(pd.read_csv('D:/Users/Fabian/Documents/#FH/Bachelorarbeit/Timeseries.csv', delimiter=';'))

# Assuming df is your DataFrame with the time series data
model = pm.auto_arima(df['A'], seasonal=True, m=2, stepwise=True, suppress_warnings=True)

# Get the identified parameters
print(model.order)        # Non-seasonal order (p, d, q)
print(model.seasonal_order)  # Seasonal order (P, D, Q, s)

endog = df['SpacesNeeded']
exog = df[['VT-Starter', 'Interns']]

# Specify the order of the SARIMA components
#order = (p, d, q)
#seasonal_order = (P, D, Q, s)

# Fit the SARIMAX model
#model = sm.tsa.statespace.SARIMAX(endog, exog=exog, order=order, seasonal_order=seasonal_order)
#results = model.fit()

# Make predictions
#forecast = results.get_forecast(steps=n_steps, exog=exog_future)

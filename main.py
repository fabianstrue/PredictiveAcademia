import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pmdarima as pm
import statsmodels.api as sm
from statsmodels.tsa.seasonal import seasonal_decompose
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX


def format_cvs(data):
    # Rename columns
    data.columns = ['Date', 'VT-Starter', 'Interns', 'SpacesNeeded']
    date_column_name = 'Date'
    data['Date'] = pd.to_datetime(data[date_column_name], format='%d.%m.%Y')
    data.set_index(date_column_name, inplace=True)
    # Handle missing values by forward filling
    data.ffill()
    # Drop empty rows
    data = data.dropna()
    return data


df = format_cvs(pd.read_csv('D:/Users/Fabian/Documents/#FH/Bachelorarbeit/Timeseries.csv', delimiter=';'))


def stuff(df):
    df_train = df[df.index < pd.to_datetime("2020-11-01", format='%Y-%m-%d')]
    df_test = df[df.index > pd.to_datetime("2020-11-01", format='%Y-%m-%d')]
    df_train.index = pd.to_datetime(df_train.index)
    df_test.index = pd.to_datetime(df_test.index)
    df_train.index.freq = pd.infer_freq(df_train.index)  # Change here
    df_test.index.freq = pd.infer_freq(df_test.index)    # Change here

    plt.plot(df_train['SpacesNeeded'], color="black", label="Train")
    plt.plot(df_test['SpacesNeeded'], color="red", label="Test")
    #plt.plot(df_train['VT-Starter'], color="green")
    #plt.plot(df_test['VT-Starter'], color="green")
    #plt.plot(df_train['Interns'], color="blue")
    #plt.plot(df_test['Interns'], color="blue")
    plt.ylabel('Places Needed')
    plt.xlabel('Date')
    plt.xticks(rotation=45)
    plt.title("Train/Test split")
    plt.legend()
    plt.show()

    y = df_train['SpacesNeeded']
    y.index.freq = pd.infer_freq(df_train.index)
    ARMA_model = SARIMAX(y, order=(1, 0, 1), enforce_stationarity=False)
    ARMA_model = ARMA_model.fit()


    #Forecast
    forecast = ARMA_model.get_forecast(steps=len(df_test))
    y_pred_out = forecast.predicted_mean
    y_pred_ci = forecast.conf_int(alpha=0.05)

    #y_pred = ARMA_model.get_forecast(steps=len(df_test), index=df_test.index)
    #y_pred_df = y_pred.conf_int(alpha=0.05)
    #y_pred_df["Predictions"] = ARMA_model.predict(start=y_pred_df.index[0], end=y_pred_df.index[-1])
    #y_pred_df.index = df_test.index
    #y_pred_out = y_pred_df["Predictions"]

    plt.plot(y_pred_out, color='green', label='Predictions')
    plt.fill_between(df_test.index, y_pred_ci.iloc[:, 0], y_pred_ci.iloc[:, 1], color='green', alpha=0.2)

    plt.legend()



def plot_time_series(dataframe):
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(df.index, dataframe['SpacesNeeded'], label='SpacesNeeded')
    ax.set(title='Your Time Series Data', xlabel='Date', ylabel='Value')
    ax.legend()
    plt.show()


def time_series(dataframe):
    plot_time_series(dataframe)

    result = seasonal_decompose(dataframe['SpacesNeeded'], model='additive', period=1)
    result.plot()
    plt.show()


def linear_regression(df):
    # Create feature matrix X and target vector y
    x = df[['VT-Starter', 'Interns']]
    y = df['SpacesNeeded']

    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.3)

    # Train a linear regression model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Make predictions on the test set
    y_pred = model.predict(X_test)

    # Evaluate the model
    mse = mean_squared_error(y_test, y_pred)
    print(f'Mean Squared Error: {mse}')

    # Plot the predicted vs. actual values
    plt.scatter(y_test, y_pred)

    plt.xlabel('Actual Spaces Needed')
    plt.ylabel('Predicted Spaces Needed')
    plt.title('Predicted vs. Actual Spaces Needed')
    limits_upper = max(max(y_test), max(y_pred)) + 20
    limits_lower = min(min(y_test), min(y_pred)) - 20
    plt.xlim(limits_lower, limits_upper)
    plt.ylim(limits_lower, limits_upper)
    plt.plot([0, limits_upper], [0, limits_upper], color='red', linestyle='--', label='y=x')
    plt.show()

    # Predict the next value
    latest_data = df[['VT-Starter', 'Interns']].iloc[-1].values.reshape(1, -1)
    next_value = model.predict(latest_data)
    print(f'Predicted Next Value: {next_value[0]}')


def sarimax(df, future_exog_values):

    # Assuming df is your DataFrame with the time series data
    model = pm.auto_arima(df['SpacesNeeded'], seasonal=True, m=2, stepwise=True, suppress_warnings=True)

    # Get the identified parameters
    print("Non-seasonal order (p, d, q):", model.order)
    print("Seasonal order (P, D, Q, s):", model.seasonal_order)
    order = model.order
    seasonal_order = model.seasonal_order

    endog = df['SpacesNeeded']
    exog = df[['VT-Starter', 'Interns']]

    # Create and fit the SARIMAX model
    sarimax_model = sm.tsa.SARIMAX(endog, exog=exog, order=order, seasonal_order=seasonal_order)
    results = sarimax_model.fit()

    print(results.summary())

    # Get forecast for future periods (adjust as needed)
    forecast_steps = 1
    future_exog_df = pd.DataFrame([future_exog_values])  # Create a DataFrame for the future exogenous variables
    forecast = results.get_forecast(steps=forecast_steps, exog=future_exog_df)

    # Print the forecast values
    print("Forecast:")
    print(forecast.predicted_mean)


# Future exogenous variables for 01.10.2023
future_exog_values = {'VT-Starter': 180, 'Interns': 123}

# Assuming df is your DataFrame
sarimax(df, future_exog_values)

#linear_regression(df)

#time_series(df)
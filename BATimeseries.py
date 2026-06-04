import pandas as pd
import matplotlib.pyplot as plt
from main import format_cvs
from statsmodels.tsa.seasonal import seasonal_decompose
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error


df = format_cvs(pd.read_csv('D:/Users/Fabian/Documents/#FH/Bachelorarbeit/Timeseries.csv', delimiter=';'))


train_test_split(x, y, test_size=0.3)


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

#linear_regression(df)

time_series(df)
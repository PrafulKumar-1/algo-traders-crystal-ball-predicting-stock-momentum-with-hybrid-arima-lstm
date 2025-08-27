import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import math

# Generate synthetic stock data
np.random.seed(42)
dates = pd.date_range(start='2023-01-01', periods=100, freq='D')
prices = np.cumsum(np.random.normal(0, 1, 100)) + 100  # Simulate stock prices
volume = np.random.randint(1000, 5000, 100)  # Simulate trading volume

df = pd.DataFrame({'Date': dates, 'Price': prices, 'Volume': volume})
df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)

# Calculate a simple technical indicator (e.g., Simple Moving Average)
df['SMA_10'] = df['Price'].rolling(window=10).mean()
df.dropna(inplace=True)

# Split data into training and testing sets
train_size = int(len(df) * 0.8)
train, test = df.iloc[:train_size], df.iloc[train_size:]

# ARIMA Model
arima_model = ARIMA(train['Price'], order=(5, 1, 0))  # Example order
arima_fit = arima_model.fit()
arima_predictions = arima_fit.predict(start=len(train), end=len(df)-1)

# LSTM Model
scaler = MinMaxScaler()
train_scaled = scaler.fit_transform(train[['Price', 'SMA_10']])
test_scaled = scaler.transform(test[['Price', 'SMA_10']])

def create_dataset(dataset, time_step=1):
    dataX, dataY = [], []
    for i in range(len(dataset)-time_step-1):
        a = dataset[i:(i+time_step), :]
        dataX.append(a)
        dataY.append(dataset[i + time_step, 0])
    return np.array(dataX), np.array(dataY)

time_step = 10
X_train, y_train = create_dataset(train_scaled, time_step)
X_test, y_test = create_dataset(test_scaled, time_step)

X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 2)
X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 2)

lstm_model = Sequential()
lstm_model.add(LSTM(50, return_sequences=True, input_shape=(time_step, 2)))
lstm_model.add(LSTM(50, return_sequences=True))
lstm_model.add(LSTM(50))
lstm_model.add(Dense(1))
lstm_model.compile(loss='mean_squared_error', optimizer='adam')

lstm_model.fit(X_train, y_train, epochs=10, batch_size=32, verbose=0)

lstm_predictions = lstm_model.predict(X_test)
lstm_predictions = scaler.inverse_transform(np.concatenate((lstm_predictions, np.zeros((len(lstm_predictions), 1))), axis=1))[:,0]

# Hybrid Model (Simple Averaging)
hybrid_predictions = (arima_predictions + lstm_predictions) / 2

# Evaluate the Hybrid Model
rmse = math.sqrt(mean_squared_error(test['Price'][time_step+1:], hybrid_predictions))
print(f'Hybrid RMSE: {rmse}')

# Plotting the results
plt.figure(figsize=(12, 6))
plt.plot(test.index[time_step+1:], test['Price'][time_step+1:], label='Actual Price')
plt.plot(test.index[time_step+1:], hybrid_predictions, label='Hybrid Prediction')
plt.xlabel('Date')
plt.ylabel('Stock Price')
plt.title('Stock Price Prediction using Hybrid ARIMA-LSTM')
plt.legend()
plt.show()
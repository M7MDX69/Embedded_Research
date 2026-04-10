import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import scipy.signal as signal
import allantools

# --- 1. Load Data ---
df = pd.read_csv("device_imu.csv")
df = df[df['MessageType'] == 'UncalAccel']

# Convert time
start_time = df['utcTimeMillis'].values[0]
df['Time_Seconds'] = (df['utcTimeMillis'].values - start_time) / 1000

# Drop unused
df = df.drop(columns=["utcTimeMillis", "MeasurementY", "MeasurementZ", 
                    "BiasX", "BiasY", "BiasZ", "MessageType"])

# --- 2. Calibration ---
time_spark = 700
# Calculate bias from the raw MeasurementX before we slice stationary_data
static_bias = np.mean(df[df['Time_Seconds'] < time_spark]["MeasurementX"])
df['CalibratedX'] = df['MeasurementX'] - static_bias

# NOW slice stationary_data so it includes the 'CalibratedX' column
stationary_data = df[df['Time_Seconds'] < time_spark].copy()

# Calculate Sampling Frequency
dt = np.mean(np.diff(df['Time_Seconds'].values))
fs = 1.0 / dt
print(f"Sampling Frequency: {fs:.2f} Hz")

# --- 3. Allan Variance ---
taus = np.logspace(-2, 2, 50)
(tau_out, adev, adeverr, n) = allantools.adev(
    stationary_data['CalibratedX'].values,
    rate=fs,
    data_type="freq",
    taus=taus
)

plt.figure(figsize=(10, 5))
plt.loglog(tau_out, adev, color='purple')
plt.title('Allan Deviation')
plt.show()

# --- 4. Filters ---
# Butterworth
nyquist = 0.5 * fs
b, a = signal.butter(4, 1.0/nyquist, btype='low')
df['ButterworthX'] = signal.filtfilt(b, a, df['CalibratedX'].values)

# Savitzky-Golay
window = int(fs)
if window % 2 == 0: window += 1
df['SavGolX'] = signal.savgol_filter(df['CalibratedX'].values, window, 3)

# Kalman
n_iter = len(df)
z = df['CalibratedX'].values
xhat, P = np.zeros(n_iter), np.zeros(n_iter)
R = np.var(stationary_data['CalibratedX'])
Q = 1e-6
xhat[0], P[0] = z[0], 1.0

for k in range(1, n_iter):
    xhat_minus = xhat[k-1]
    P_minus = P[k-1] + Q
    K = P_minus / (P_minus + R)
    xhat[k] = xhat_minus + K * (z[k] - xhat_minus)
    P[k] = (1 - K) * P_minus
df['KalmanX'] = xhat

# --- 5. Final Plot ---
plt.figure(figsize=(15, 7))
plt.plot(df['Time_Seconds'], df['CalibratedX'], alpha=0.2, label='Raw')
plt.plot(df['Time_Seconds'], df['ButterworthX'], label='Butterworth')
plt.plot(df['Time_Seconds'], df['SavGolX'], label='SavGol')
plt.plot(df['Time_Seconds'], df['KalmanX'], label='Kalman')
plt.xlim(800, 850)
plt.legend()
plt.show()
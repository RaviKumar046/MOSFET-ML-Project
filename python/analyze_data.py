
import pandas as pd
import matplotlib.pyplot as plt

# Load ngspice simulation data
df = pd.read_csv(
    "../simulation/mosfet_output.csv",
    sep=r"\s+",
    skipinitialspace=True
)

# Display first five rows
print(df.head())

# Display dataset information
print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

# Plot transfer characteristics

plt.figure(figsize=(9, 5))

plt.plot(
    df.iloc[:, 0],
    df.iloc[:, 1],
    label="NMOS Transfer Curve"
)

plt.xlabel("Gate Voltage (V)")
plt.ylabel("Drain Current (A)")
plt.title("MOSFET Transfer Characteristics")

plt.grid(True)
plt.legend()
plt.show()
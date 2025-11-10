import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import PolynomialFeatures

g = 9.81

def projectile_range(v, theta_deg):
    theta = np.deg2rad(theta_deg)
    return (v**2 * np.sin(2*theta)) / g


np.random.seed(42)
N = 1000

v = np.random.uniform(50, 300, N)
theta = np.random.uniform(10, 80, N)

# Ideal projectile range
R = projectile_range(v, theta)

# Add simple drag to simulate realistic trajectory
drag = 0.0003 * (v ** 1.2)
R = R - drag


df = pd.DataFrame({
    'v': v,
    'theta': theta,
    'range': R
})

df["sin_2theta"] = np.sin(2 * np.deg2rad(df["theta"]))
df["v2_sin2t"] = (df["v"] ** 2) * df["sin_2theta"]


X_raw = df[['v', 'theta']]
y = df['range']

X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
    X_raw, y, test_size=0.2, random_state=42
)

model_raw = LinearRegression()
model_raw.fit(X_train_raw, y_train_raw)
y_pred_raw = model_raw.predict(X_test_raw)

rmse_raw = mean_squared_error(y_test_raw, y_pred_raw)**0.5
r2_raw = r2_score(y_test_raw, y_pred_raw)

print("\nRAW MODEL")
print("RMSE:", rmse_raw)
print("R2:", r2_raw)


X_phys = df[['v2_sin2t']]

X_train_phys, X_test_phys, y_train_phys, y_test_phys = train_test_split(
    X_phys, y, test_size=0.2, random_state=42
)

model_phys = LinearRegression()
model_phys.fit(X_train_phys, y_train_phys)
y_pred_phys = model_phys.predict(X_test_phys)

rmse_phys = mean_squared_error(y_test_phys, y_pred_phys)**0.5
r2_phys = r2_score(y_test_phys, y_pred_phys)

print("\nPHYSICS FEATURE MODEL")
print("RMSE:", rmse_phys)
print("R2:", r2_phys)


poly = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly.fit_transform(df[['v2_sin2t']])

X_train_poly, X_test_poly, y_train_poly, y_test_poly = train_test_split(
    X_poly, y, test_size=0.2, random_state=42
)

ridge = Ridge(alpha=1.0)
ridge.fit(X_train_poly, y_train_poly)
y_pred_poly = ridge.predict(X_test_poly)

rmse_poly = mean_squared_error(y_test_poly, y_pred_poly)**0.5
r2_poly = r2_score(y_test_poly, y_pred_poly)

print("\nPOLYNOMIAL MODEL (deg2 + Ridge)")
print("RMSE:", rmse_poly)
print("R2:", r2_poly)


plt.figure(figsize=(7,6))

plt.scatter(y_test_raw, y_pred_raw, s=12, alpha=0.5, label='Raw model')
plt.scatter(y_test_phys, y_pred_phys, s=12, alpha=0.5, label='Physics feature')
plt.scatter(y_test_poly, y_pred_poly, s=12, alpha=0.5, label='Poly-Ridge')

min_val = min(df['range'].min(), y_pred_raw.min(), y_pred_phys.min(), y_pred_poly.min())
max_val = max(df['range'].max(), y_pred_raw.max(), y_pred_phys.max(), y_pred_poly.max())

plt.plot([min_val, max_val], [min_val, max_val], 'k--', lw=1)

plt.xlabel("True Range")
plt.ylabel("Predicted Range")
plt.title("True vs Predicted Range Comparison")
plt.legend()
plt.tight_layout()
plt.savefig("true_vs_pred_comparison.png", dpi=200)
plt.show()

df.to_excel("projectile_data_v2.xlsx", index=False)

with open("metrics_summary.txt", "w") as f:
    f.write(f"RAW MODEL: RMSE={rmse_raw}, R2={r2_raw}\n")
    f.write(f"PHYSICS MODEL: RMSE={rmse_phys}, R2={r2_phys}\n")
    f.write(f"POLYNOMIAL MODEL: RMSE={rmse_poly}, R2={r2_poly}\n")

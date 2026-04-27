import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

# =============================
# 1. 模拟数据（后续可替换真实数据）
# =============================
np.random.seed(42)
n = 500

data = pd.DataFrame({
    "temperature": np.random.normal(20, 5, n),
    "rainfall": np.random.uniform(0, 20, n),
    "soil_moisture": np.random.uniform(0.2, 0.8, n),
    "sowing_progress": np.random.uniform(0.3, 1.0, n),
    "inventory": np.random.uniform(100, 300, n),
    "import_volume": np.random.uniform(10, 50, n),
    "demand": np.random.uniform(200, 400, n)
})

# =============================
# 2. 特征工程
# =============================
# 土壤湿度指数 SMI
data["SMI"] = (data["soil_moisture"] - data["soil_moisture"].min()) / \
              (data["soil_moisture"].max() - data["soil_moisture"].min())

# 生长进度指数 GPI
data["GPI"] = 0.4 * data["sowing_progress"] + \
              0.3 * data["soil_moisture"] + \
              0.3 * (data["temperature"] / 30)

# =============================
# 3. 构造目标变量（价格）
# =============================
# 假设价格受供需和天气影响
supply = data["inventory"] + data["import_volume"]
demand = data["demand"]

data["price"] = 2000 + \
                2 * (demand / supply) * 100 + \
                50 * data["SMI"] + \
                30 * data["GPI"] + \
                np.random.normal(0, 50, n)

# =============================
# 4. 训练模型
# =============================
features = [
    "temperature", "rainfall", "soil_moisture",
    "sowing_progress", "inventory", "import_volume",
    "demand", "SMI", "GPI"
]

X = data[features]
y = data["price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = RandomForestRegressor(n_estimators=100)
model.fit(X_train, y_train)

# =============================
# 5. 评估模型
# =============================
y_pred = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print(f"模型RMSE: {rmse:.2f}")

# =============================
# 6. 特征重要性
# =============================
importance = pd.Series(model.feature_importances_, index=features)
importance = importance.sort_values(ascending=False)

print("\n特征重要性：")
print(importance)

# =============================
# 7. 可视化
# =============================
plt.figure()
plt.bar(importance.index, importance.values)
plt.xticks(rotation=45)
plt.title("Feature Importance")
plt.tight_layout()
plt.show()

# =============================
# 8. 预测函数（用于实时输入）
# =============================
def predict_price(input_dict):
    df = pd.DataFrame([input_dict])

    df["SMI"] = (df["soil_moisture"] - data["soil_moisture"].min()) / \
                (data["soil_moisture"].max() - data["soil_moisture"].min())

    df["GPI"] = 0.4 * df["sowing_progress"] + \
                0.3 * df["soil_moisture"] + \
                0.3 * (df["temperature"] / 30)

    return model.predict(df[features])[0]

# 示例预测
sample = {
    "temperature": 22,
    "rainfall": 10,
    "soil_moisture": 0.5,
    "sowing_progress": 0.8,
    "inventory": 180,
    "import_volume": 30,
    "demand": 320
}

pred_price = predict_price(sample)
print(f"\n预测玉米价格: {pred_price:.0f} 元/吨")

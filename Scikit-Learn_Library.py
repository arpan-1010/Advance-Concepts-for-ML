import pandas as pd
import numpy as np
data = pd.read_csv("advertising.csv")

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(data[["TV", "Radio", "Newspaper"]], data.Sales, test_size=0.3, random_state=42)

print(len(X_train))
print(len(X_test))

from sklearn.linear_model import LinearRegression
linreg = LinearRegression()
linreg.fit(X_train, y_train)
print(linreg.intercept_)
print(linreg.coef_)

y_pred = linreg.predict(X_test)
test_pred_df = pd.DataFrame({'actual' : y_test, 'predicted' : np.round(y_pred, 2), 'residuals' : y_test - y_pred})
print(test_pred_df.sample(10))

from sklearn import metrics
r2 = metrics.r2_score(y_train, linreg.predict(X_train))
print("R squared : ", r2)

mse = metrics.mean_squared_error(y_test, y_pred)
rmse = round(np.sqrt(mse), 2)
print("RMSE : ", rmse)
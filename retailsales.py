import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from statsmodels.tsa.arima.model import ARIMA


data=pd.read_csv("E:\\datascience project\\superstore dataset\\retail.csv")
print(data)

head=data.head()
print(head)

information=data.info()
print(information)

missingvalues= data.dropna()
print(missingvalues)

data['Order Date']=pd.to_datetime(data['Order Date'],dayfirst=True)
print(data)

data['YearMonth'] = data['Order Date'].dt.to_period('m')
print(data)

monthlysales=data.groupby("YearMonth")["Sales"].sum()
print(monthlysales)

monthlysales.plot(figsize=(10,5),marker="o")
plt.title("Monthly Sales Trends")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.show()

top_products=data.groupby("Product Name")["Sales"].sum().sort_values(ascending=False).head(10)
print(top_products)
sns.barplot(x=top_products.values,y=top_products.index)
plt.title("Top 10 Products")
plt.show()

regional_performance=data.groupby("Region")["Sales"].sum().sort_values(ascending=False)
print(regional_performance)
sns.barplot(x=regional_performance.values,y=regional_performance.index)
plt.title("Regional Performance")
plt.show()


arima_model=ARIMA(monthlysales,order=(1,1,1))
arima_fit= arima_model.fit()

forecast=arima_fit.forecast(steps=12)
monthlysales.plot(label="Actual")
forecast.plot(label="forecast",color="Red")
plt.legend()
plt.show()
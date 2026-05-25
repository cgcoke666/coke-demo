import csv

# 数据准备
data = [
    ['车型', '车龄', '行驶里程(万km)', '排量(L)', '最大功率(kW)', '变速箱', '价格(万)'],
    ['高尔夫', 3, 4.2, 1.4, 96, '自动', 10.5],
    ['高尔夫', 4, 6.1, 1.4, 96, '自动', 9.2],
    ['高尔夫', 2, 3.0, 1.4, 96, '自动', 11.8],
    ['高尔夫', 5, 8.3, 1.4, 96, '手动', 8.1],
    ['帕萨特', 5, 7.5, 2.0, 137, '自动', 12.0],
    ['帕萨特', 6, 9.2, 2.0, 137, '自动', 10.3],
    ['帕萨特', 3, 5.1, 2.0, 162, '自动', 14.7],
    ['帕萨特', 4, 6.8, 2.0, 162, '自动', 13.2],
    ['途观', 4, 5.0, 2.0, 147, '自动', 14.0],
    ['途观', 5, 7.3, 2.0, 147, '自动', 12.5],
    ['途观', 3, 4.1, 2.0, 137, '自动', 15.2],
    ['途观', 6, 9.5, 2.0, 137, '自动', 10.8],
    ['朗逸', 2, 2.5, 1.5, 83, '手动', 7.5],
    ['朗逸', 3, 3.8, 1.5, 83, '自动', 8.2],
    ['朗逸', 4, 5.2, 1.5, 83, '手动', 6.8],
    ['朗逸', 5, 6.7, 1.5, 83, '自动', 6.2],
    ['迈腾', 3, 3.8, 2.0, 162, '自动', 15.0],
    ['迈腾', 4, 5.5, 2.0, 162, '自动', 13.8],
    ['迈腾', 5, 7.2, 2.0, 162, '自动', 12.1],
    ['迈腾', 6, 9.0, 2.0, 162, '自动', 10.5],
    ['速腾', 2, 2.2, 1.4, 96, '手动', 8.3],
    ['速腾', 3, 3.5, 1.4, 96, '自动', 9.1],
    ['速腾', 4, 4.8, 1.4, 96, '手动', 7.6],
    ['速腾', 5, 6.3, 1.4, 96, '自动', 6.9],
    ['宝来', 3, 3.1, 1.5, 83, '手动', 7.2]
]

# 写入CSV文件
with open('../vw_cars.csv', 'w', newline='', encoding='utf-8-sig') as f:
    writer = csv.writer(f)
    writer.writerows(data)

print("CSV文件已成功导出为 'vw_cars.csv'")


#导入库

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
#导入Scikit—learn预处理工具
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
#导入模型划分与训练库
from sklearn.model_selection import  train_test_split
from sklearn.ensemble import RandomForestRegressor
#导入评估指标库
from sklearn.metrics import mean_squared_error,r2_score

#读取并查看数据
df = pd.read_csv("../vw_cars.csv")
print("数据前五行:")
print(df.head())
print("\n数据基本信息:")
df.info()
print("\n数值字段统计:")
print(df.describe())
#解决中文乱码问题
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

#数据可视化
#各车型价格分布箱线图
plt.figure(figsize = (10,5))
sns.boxplot(x = "车型",y = "价格(万)",data = df)
plt.title("各类车型价格分布")
plt.show()
#行驶里程与价格散点图
plt.figure(figsize = (8,4))
sns.scatterplot(x = "行驶里程(万km)",y = "价格(万)",hue = "车型",data = df)
plt.title("行驶里程 VS 二手车价格")
plt.show()
#车龄与价格趋势图
plt.figure(figsize = (8,4))
sns.lineplot(x = "车龄",y = "价格(万)",data = df,errorbar = None)
plt.title("车龄对价格的影响趋势")
plt.show()

#数据预处理与特征工程
#拆分特征与目标变量
X = df.drop("价格(万)",axis = 1)
y = df["价格(万)"]
#构建预处理管道
numeric_features = ["车龄","行驶里程(万km)","排量(L)","最大功率(kW)"]
categorical_features = ["车型","变速箱"]
numeric_transformer = StandardScaler()
categorical_transformer = OneHotEncoder(drop = "first")
preprocessor = ColumnTransformer(
    transformers = [("num",numeric_transformer,numeric_features),("cat",categorical_transformer,categorical_features)]
)

#模型训练与评估
#划分训练集与测试集
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size = 0.2,random_state = 42)
#构建并训练模型
model = Pipeline(steps = [("preprocessor",preprocessor),("regressor",RandomForestRegressor(n_estimators = 100,random_state = 42))])
model.fit(X_train,y_train)
#模型评估
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test,y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test,y_pred)
print(f"测试集均方根误差(RMSE):{rmse:.2f}万元")
print(f"测试决定系数(R^2):{r2:.2f}")
plt.figure(figsize = (6,4))
plt.scatter(y_test,y_pred,alpha = 0.7)
plt.plot([y.min(),y.max()],[y.min(),y.max()],"r--",label = "理想预测线")
plt.xlabel("真实价格(万)")
plt.ylabel("预测价格(万)")
plt.title("真实价格 vs 预测价格")
plt.legend()
plt.show()

#特征重要性分析，提取并展示特征重要性
cat_features = model.named_steps["preprocessor"].named_transformers_["cat"].get_feature_names_out(categorical_features)
all_features = np.concatenate([numeric_features,cat_features])
feature_importance = pd.DataFrame({"feature":all_features,"importance":model.named_steps["regressor"].feature_importances_}).sort_values("importance",ascending = False)
plt.figure(figsize = (10,6))
sns.barplot(x = "importance",y = "feature",data = feature_importance)
plt.title("特征重要性排序(影响价格的关键因素)")
plt.show()
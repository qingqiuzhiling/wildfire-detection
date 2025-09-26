from joblib import load  # 加载保存的模型
import pandas as pd
import xgboost as xgb
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import matplotlib.pyplot as plt
import numpy as np
import os

# 加载保存的 XGBoost 模型
model_path = 'model/demo.json'  # 替换为模型文件路径
loaded_model = xgb.Booster()
loaded_model.load_model(model_path)
print("XGBoost 模型已加载")

# 加载数据
data = pd.read_csv('20240316.csv')  # 替换为数据路径
output_dir = 'result/20240316'  # 输出结果保存目录

# 特征与标签处理
# 特征递归消除筛选后的特征
x = data.drop(['Temporal', 'X','Y','Tbb07-Tbb14','Tbb07-Tbb11',
                  'Tbb07-Tbb12','Tbb07-Tbb13','Tbb07-Tbb15','Tbb07/Tbb10','Tbb07/Tbb11','Tbb07/Tbb12','Tbb07/Tbb13',
                  'Tbb07/Tbb15','Tbb07/Tbb16'], axis=1)

# 将新数据转换为 DMatrix 格式
dnew = xgb.DMatrix(x)

# 使用模型进行预测
y_pred_prob = loaded_model.predict(dnew)
y_pred = (y_pred_prob > 0.5).astype(int)  # 二分类，概率大于0.5的预测为1，否则为0

# 创建结果保存目录
os.makedirs(output_dir, exist_ok=True)

# 可视化
# 将预测结果转为图片形式
rows, cols = 15, 15  # 图片矩阵的大小
temporal_values = data['Temporal'].unique()  # 获取所有时间步（Temporal）

# 遍历每个 Temporal，仅绘制预测值
for temporal in temporal_values:
    img_data = data[data['Temporal'] == temporal]

    y_pred_img = np.zeros((rows, cols))

    for _, row in img_data.iterrows():
        x_idx = int(row['X'])  # 行号（从0开始索引）
        y_idx = int(row['Y'])  # 列号（从0开始索引）
        y_pred_img[x_idx, y_idx] = y_pred[row.name]  # 填充预测标签

    # 绘制预测结果图片
    plt.figure(figsize=(5, 5))
    plt.imshow(y_pred_img, cmap='gray', interpolation='none')
    plt.title(f'Temporal {temporal} - Prediction')
    plt.axis('off')

    # 保存图片
    save_path = os.path.join(output_dir, f"temporal_{temporal}_prediction.png")
    plt.savefig(save_path)

    # 显示结果
    plt.tight_layout()
    plt.show()

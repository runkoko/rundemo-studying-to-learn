import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.utils.class_weight import compute_class_weight
import warnings

warnings.filterwarnings('ignore')

# 1. 数据加载
data = pd.read_csv('data/train.csv')

# 2. 数据预处理
# 分离特征和目标变量
X = data.drop('Attrition', axis=1)
y = data['Attrition']

# 处理分类变量
categorical_columns = X.select_dtypes(include=['object']).columns
X_processed = X.copy()

# 对分类变量进行标签编码
label_encoders = {}
for col in categorical_columns:
    le = LabelEncoder()
    X_processed[col] = le.fit_transform(X_processed[col])
    label_encoders[col] = le

# 3. 数据划分
X_train, X_test, y_train, y_test = train_test_split(
    X_processed, y, test_size=0.2, random_state=42, stratify=y
)

# 4. 特征标准化
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. 多种分类算法实现
models = {
    'Logistic Regression': LogisticRegression(random_state=42, class_weight='balanced'),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced'),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
    'SVM': SVC(probability=True, random_state=42, class_weight='balanced')
}

# 6. 模型训练和评估
results = {}

for name, model in models.items():
    # 对于需要标准化的模型使用标准化数据
    if name in ['Logistic Regression', 'SVM']:
        model.fit(X_train_scaled, y_train)
        y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    else:
        model.fit(X_train, y_train)
        y_pred_proba = model.predict_proba(X_test)[:, 1]

    # 计算AUC分数
    auc_score = roc_auc_score(y_test, y_pred_proba)
    results[name] = auc_score

    print(f"{name} AUC Score: {auc_score:.4f}")

# 7. 找出最佳模型
best_model_name = max(results, key=results.get)
print(f"\n最佳模型: {best_model_name} (AUC: {results[best_model_name]:.4f})")

# 8. 使用最佳模型进行详细评估
best_model = models[best_model_name]
if best_model_name in ['Logistic Regression', 'SVM']:
    y_pred = best_model.predict(X_test_scaled)
    y_pred_proba = best_model.predict_proba(X_test_scaled)[:, 1]
else:
    y_pred = best_model.predict(X_test)
    y_pred_proba = best_model.predict_proba(X_test)[:, 1]

print(f"\n{best_model_name} 详细评估:")
print(classification_report(y_test, y_pred))

# 9. 特征重要性分析（如果是树模型）
if best_model_name in ['Random Forest', 'Gradient Boosting']:
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': best_model.feature_importances_
    }).sort_values('importance', ascending=False)

    print("\n前10个重要特征:")
    print(feature_importance.head(10))

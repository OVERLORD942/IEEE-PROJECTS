import numpy as np 
import pandas as pd 
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt 
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import joblib
plt.style.use("dark_background")
df = pd.read_csv(r"D:\python\IEEE PROJECTS\TASK 1 DATA SET\WA_Fn-UseC_-Telco-Customer-Churn.csv")
df.columns=df.columns.str.strip().str.lower().str.replace(" ","_")
# print("df info")
# print(df.info())
# print("="*80)
# print("df_stat")
# print(df.describe())
# print("="*80)
# print("df_shape")
# print(df.shape)
# print("="*80)
# print("df_null values")
# print(df.isnull().sum())
# print("="*80)
df=df.drop_duplicates()
df["totalcharges"]=df["totalcharges"].replace("",np.nan)
print(df["totalcharges"].isnull().sum())
binary_columns=["partner", "dependents", "paperlessbilling", "churn"]
for i in binary_columns:
    conditions=[df[i]=="Yes"]
    choices=[1]
    df[i]=np.select(conditions,choices,default=0)
    df[i]=df[i].astype(int)
    
df['totalcharges'] = df['totalcharges'].replace(r'^\s*$', np.nan, regex=True).astype(float)
# print(df['totalcharges'].isnull().mean()*100)
df=df.dropna(subset="totalcharges")
numeric_cols = ['tenure', 'monthlycharges', 'totalcharges', 'partner', 'dependents', 'paperlessbilling', 'churn']
# plt.figure(figsize=(10,6))
# sns.heatmap(df[numeric_cols].corr(),annot=True,cmap="coolwarm",fmt='.2f', linewidths=0.5)
# plt.title("Correlation Matrix")
# plt.tight_layout()
# plt.show()
churn_counter=df["churn"].value_counts()
churn_counter.plot(kind="bar",figsize=(10,6))
# plt.xlabel('Churn (0 = No, 1 = Yes)')
# plt.ylabel('Count')
# plt.legend()
# plt.tight_layout()
# plt.show()
# contract_churn_values=df.groupby("contract")["churn"].value_counts()
# contract_churn_values.plot(kind="bar",figsize=(10,6))

# plt.ylabel('Count')
# plt.legend()
# plt.tight_layout()
# plt.show()

# plt.figure(figsize=(10,6))
# plt.boxplot([df["tenure"],df["monthlycharges"]],tick_labels=["tenure","monthlycharges"])
# plt.tight_layout()
# plt.ylabel("values")
# plt.grid(axis="y",alpha=0.3)
# plt.show()
cat_columns = [
    'gender', 'partner', 'dependents', 'phoneservice', 'multiplelines', 
    'internetservice', 'onlinesecurity', 'onlinebackup', 'deviceprotection', 
    'techsupport', 'streamingtv', 'streamingmovies', 'contract', 
    'paperlessbilling', 'paymentmethod'
]
df_encoded=pd.get_dummies(df,columns=cat_columns,drop_first=True)
print(df_encoded.head(10))
num_cols = ['tenure', 'monthlycharges', 'totalcharges']
scaler=StandardScaler()
df_encoded[num_cols]=scaler.fit_transform(df_encoded[num_cols])
if "customerid" in df_encoded.columns:
    df_encoded=df_encoded.drop(columns="customerid")


x=df_encoded.drop(columns="churn")
y=df_encoded["churn"]
x_train , x_test , y_train , y_test = train_test_split(x,y ,test_size=0.2 ,random_state=42,stratify=y)
print("before smote")
print(y_train.value_counts())
smote=SMOTE(random_state=42)
x_train_resampled , y_train_resampled=smote.fit_resample(x_train,y_train)

print("after smote")
print(y_train_resampled.value_counts())
logistic_model=LogisticRegression(max_iter=1000,random_state=42)
logistic_model.fit(x_train_resampled,y_train_resampled)
y_prediction=logistic_model.predict(x_test)


print("confusion matrix of  testing")
print(confusion_matrix(y_test,y_prediction))


print("classification report of testing")
print(classification_report(y_test,y_prediction))


y_pred_proba = logistic_model.predict_proba(x_test)[:, 1]
auc_score = roc_auc_score(y_test, y_pred_proba)
print(f"ROC-AUC Score  {auc_score:.4f}")




joblib.dump(logistic_model, 'churn_logistic_model.pkl')


joblib.dump(scaler, 'scaler.pkl')

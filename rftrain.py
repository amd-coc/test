import pandas as pd
import numpy as np

#sklearn preprocessing

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


#Regression model

from sklearn.linear_model import LinearRegression,Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor



from sklearn.ensemble import VotingRegressor, StackingRegressor


#metrices

from sklearn.metrics import mean_squared_error,r2_score,mean_absolute_error

import warnings
warnings.filterwarnings("ignore")

df = pd.read_csv("bangladesh_student_performance.csv")
if 'date' in df.columns:
  df.drop( columns = ['date'], inplace=True )

X = df.drop('hsc_result',axis=1)
y = df['hsc_result']
numeric_features = X.select_dtypes(include = ['int64','float64']).columns
categorical_features = X.select_dtypes(include = ['object']).columns
#for numerical features

num_transformer = Pipeline (
    steps = [
        ('imputer',SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ]
)
cat_transformer = Pipeline( steps = [
    ('imputer',SimpleImputer(strategy='most_frequent')),
    ('encoder',OneHotEncoder(handle_unknown='ignore'))
] )

#combine them
preprocessor = ColumnTransformer(
    transformers= [
        ('num',num_transformer,numeric_features),
        ('cat',cat_transformer,categorical_features)
    ]
    )
X_train,X_test, y_train, y_test = train_test_split(X,y, test_size = 0.2 , random_state=42)
#base learner

reg_rf = RandomForestRegressor( n_estimators=100, max_depth= 10, min_samples_leaf=2, n_jobs=-1, random_state=42 )

rfPipeline = Pipeline([
  ('preprocessor', preprocessor),
  ('model', reg_rf)]
  
)
rfPipeline.fit(X_train, y_train)
y_pred = rfPipeline.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
print(f"RMSE: {rmse}")
print(f"R2: {r2}")

import pickle
with open('studentRF.pkl', 'wb') as f:
  pickle.dump(rfPipeline, f)

print("✅ Random Forest Pipeline saved as studentRF.pkl")

"""Общие данные, предобработка, настройки и метрики."""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, train_test_split, KFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from models import KNN, Linear, Tree, Forest, Boosting
SEED=42

def data(task):
    if task=='classification':
        df=pd.read_csv('data/modechoice.csv'); y=df.choice.astype(int); groups=df.individual
        X=df.drop(columns=['choice','individual']); a,b=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=SEED).split(X,y,groups)); cv=GroupKFold(3); g=groups.iloc[a]
    else:
        df=pd.read_csv('data/randhie.csv').sample(n=2500,random_state=SEED).reset_index(drop=True); y=df.mdvis; X=df.drop(columns='mdvis'); a,b=train_test_split(np.arange(len(X)),test_size=.2,random_state=SEED); cv=KFold(3,shuffle=True,random_state=SEED); g=None
    return X.iloc[a],X.iloc[b],y.iloc[a],y.iloc[b],cv,g

def features(X):
    X=X.copy()
    if 'mode' in X.columns:
        for k in range(1,5): X[f'mode_{k}']=(X['mode']==k).astype(float)
        X['total_time']=X.ttme+X.invt; X=X.drop(columns='mode')
    else:
        X['disease_log']=np.log1p(X.disea); X['poor_limitation']=X.hlthp*X.physlm
    return X

def pipeline(model,transform='raw'):
    return Pipeline([('features',FunctionTransformer(features if transform in ('engineered','both') else None)),('scale',StandardScaler() if transform in ('scaled','both') else 'passthrough'),('model',model)])

def configuration(lab,task):
    c=task=='classification'
    if lab==1: return (KNeighborsClassifier() if c else KNeighborsRegressor()),KNN,{}, {'n_neighbors':[3,7,15,25],'weights':['uniform','distance']}
    if lab==2: return (LogisticRegression(max_iter=3000) if c else LinearRegression()),Linear,{}, {'C':[.1,1,10]} if c else {}
    if lab==3: return (DecisionTreeClassifier(random_state=SEED) if c else DecisionTreeRegressor(random_state=SEED)),Tree,{}, {'max_depth':[3,5,8,None],'min_samples_leaf':[3,10]}
    if lab==4:
        base={'n_estimators':20,'max_features':'sqrt' if c else None}
        return (RandomForestClassifier if c else RandomForestRegressor)(**{**base,'max_features':'sqrt' if c else 1.0},random_state=SEED,n_jobs=1),Forest,base,{'max_depth':[4,8],'min_samples_leaf':[3,10],'max_features':['sqrt',1.0]}
    base={'n_estimators':30,'learning_rate':.1,'max_depth':3}
    return (GradientBoostingClassifier if c else GradientBoostingRegressor)(**base,random_state=SEED),Boosting,base,{'max_depth':[1,3],'learning_rate':[.05,.15],'n_estimators':[30,60],'min_samples_leaf':[5]}

def metrics(task,y,p):
    if task=='classification': return {'Accuracy':accuracy_score(y,p),'F1':f1_score(y,p,zero_division=0),'Balanced accuracy':balanced_accuracy_score(y,p)}
    return {'MAE':mean_absolute_error(y,p),'RMSE':np.sqrt(mean_squared_error(y,p)),'R2':r2_score(y,p)}

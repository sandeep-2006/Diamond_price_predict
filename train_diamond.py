import pandas as pd
from sklearn import model_selection
from sklearn import preprocessing
from sklearn import neighbors
from sklearn import metrics
##reading csv
df=pd.read_csv('diamonds.csv')
X=df[["carat","cut","color","clarity","depth","table","x","y","z"]]
y=df['price']

##splitting
X_tr,X_te,y_tr,y_te=model_selection.train_test_split(X,y,train_size=0.8,random_state=100)

##printing all the datatype
print(X_tr.dtypes)
X_tr_num=X_tr.select_dtypes(include=['float64'])
X_te_num=X_te.select_dtypes(include=['float64'])
X_tr_cat=X_tr.select_dtypes(include=['object'])
X_te_cat=X_te.select_dtypes(include=['object'])

##transforming num data
scalar=preprocessing.StandardScaler()
X_tr_num_tran=pd.DataFrame(scalar.fit_transform(X_tr_num),columns=X_tr_num.columns,index=X_tr_num.index)
X_te_num_tran=pd.DataFrame(scalar.transform(X_te_num),columns=X_te_num.columns,index=X_te_num.index)

## transforming cat data
encoder = preprocessing.OneHotEncoder(drop='first',sparse_output=False)
X_tr_cat_tran=pd.DataFrame(encoder.fit_transform(X_tr_cat),columns=encoder.get_feature_names_out(X_tr_cat.columns),index=X_tr_cat.index)
X_te_cat_tran=pd.DataFrame(encoder.transform(X_te_cat),columns=encoder.get_feature_names_out(X_te_cat.columns),index=X_te_cat.index)

##appending 
X_tr_tran=pd.concat([X_tr_num_tran,X_tr_cat_tran],axis=1)
X_te_tran=pd.concat([X_te_num_tran,X_te_cat_tran],axis=1)

##training##KNN
regressor =neighbors.KNeighborsRegressor()
regressor.fit(X_tr_tran,y_tr)

##prediction
y_te_pred=regressor.predict(X_te_tran)

##evaluation metric
print(metrics.mean_absolute_error(y_te_pred,y_te))



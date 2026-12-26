import pandas as pd
import numpy as np
import sklearn
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
import seaborn as sns
import pickle
df=sns.load_dataset('iris')
print(df['species'].unique())
le=LabelEncoder()
df['species']=le.fit_transform(df['species'])
print(df['species'].unique())
df.to_csv('data/iris.csv')
X=df.iloc[:,:4]
y=df.iloc[:,4]
kn=KNeighborsClassifier()
kn.fit(X,y)
print(kn.score(X,y))
with open("model.pkl", "wb") as file:
  pickle.dump(kn, file)


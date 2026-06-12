#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import pickle


# In[2]:


data=pd.read_excel(r'C:\Users\Anjali\Downloads\iris.xls')


# In[3]:


data.head()


# In[10]:


data.isna().sum()


# In[11]:


data.SL.median()


# In[12]:


data.SL.fillna(data['SL'].median(),inplace=True)


# In[13]:


data.SW.median()


# In[14]:


data.SW.fillna(data['SW'].median(),inplace=True)


# In[15]:


data.PL.median()


# In[16]:


data.PL.fillna(data['PL'].median(),inplace=True)


# In[17]:


X=data.drop(['Classification'],axis=1)
y=data['Classification']


# In[18]:


from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.25)


# In[19]:


from sklearn.linear_model import LogisticRegression


# In[20]:


model=LogisticRegression(solver='liblinear')


# In[22]:


m=model.fit(X_train, y_train)


# In[23]:


pickle.dump(model,open('model.pkl','wb') )


# In[ ]:





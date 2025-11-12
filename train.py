import tensorflow as tf
from tensorflow.keras.layers import Dense
from tensorflow.keras.models import Sequential
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.layers import Dropout


data=pd.read_csv('drought_data.csv')

X = data.drop(columns=['label'])  

y = data['label']


scaler=StandardScaler()

x_scaled=scaler.fit_transform(X)

x_train,x_test,y_train,y_test=train_test_split(x_scaled,y,test_size=0.2,random_state=42)


model=Sequential([
    Dense(512,activation='relu',input_shape=(15,)),
    Dropout(0.2),
    
    # Dense(128,activation='relu'),
    # Dense(84,activation='relu'),
    # Dense(56,activation='relu'),
    # Dense(34,activation='relu'),
    Dense(1,activation='sigmoid'),
])

model.compile(optimizer='adam',loss='binary_crossentropy',metrics=['accuracy'])

history=model.fit(
    x_train,y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.2
)

plt.plot(history.history['loss'],label='loss')
plt.plot(history.history['val_loss'],label='val_loss')
plt.legend()
plt.show()





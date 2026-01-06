import numpy as np
import pandas as pd
from keras import Input
from keras.models import Sequential, load_model
from keras.layers import Dense
from keras.regularizers import L2
from keras.src.callbacks import EarlyStopping
from keras.callbacks import ModelCheckpoint
from keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
from self_exercitii.project_restaurant_revenue.model_parameters import col_to_drop


df = pd.read_csv("restaurant_data.csv")
df = df.drop(columns=['Name']) #colaona Name este doar un identificator, nu face parte din input data
df = df.drop(columns=col_to_drop, errors='ignore') #drop la coloanele cu matricea de correlatie slaba din file 'model_parameters.py'
df_numeric = pd.get_dummies(df, columns=["Location", "Cuisine","Parking Availability"], drop_first=True) #pentru a nu impacta scaler-ul cu valori ordonate numeric crescator, aceste 3 coloane de tip string se transforma in mai multe coloane de tip boolean
X = df_numeric.drop("Revenue", axis=1)
y = df_numeric["Revenue"]
original_columns = X.columns.tolist() # salvam coloanele din X pentru a le reutiliza exact pe acestea, ulterior, la predictie pe date fresh noi

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = MinMaxScaler() #este ales MinMaxScaler conform analiza grafic 'Analiza Normalitatii (Q-Q Plots) '
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


model = Sequential([
    Input(shape=(X_train.shape[1],)), # detecteaza automat numarul de features, tinand cont de crearea suplimentara automata de coloane pt categorical
    Dense(1000, kernel_regularizer=L2(0.02), activation="relu"),
    Dense(2000, kernel_regularizer=L2(0.02), activation="relu"),
    Dense(1, activation="linear")     # output de tip linear pentru o singura valoare: Revenue
])


model.compile(
    loss='mse',                             # Mean Squared Error pentru preturi/venituri
    optimizer = Adam(learning_rate=0.07),  #rata de invattare pentru o performanta mai buna
    metrics=['mae']                         # Mean Absolute Error pentru a vedea eroarea in unitati de revenue
)
checkpoint = ModelCheckpoint(
    'best_model.keras',
    monitor='val_mae',
    verbose=1,
    save_best_only=True,
    mode='min'
)
early_stop = EarlyStopping(
monitor='val_mae',
    patience=5,         # așteapta 5 epoci pentru o imbunatatire
    restore_best_weights=True, # pastreaza weights pt cea mai buna epoca
    verbose=1
)

history = model.fit(
    x=X_train,
    y=y_train,
    validation_data=(X_test, y_test),
    batch_size=100,
    epochs=20,
    verbose=True,
    callbacks=[checkpoint, early_stop]
)
model.summary()
#model.save('restaurant_rev.keras')

plt.plot(history.history['mae'], label='Eroare Antrenare (MAE)')
plt.plot(history.history['val_mae'], label='Eroare Test (Val MAE)')
min_val_mae = min(history.history['val_mae'])+1
min_val_mae_idx = np.argmin(history.history['val_mae'])+1
plt.axhline(min_val_mae, color='red', linestyle='dashed')
plt.plot(min_val_mae_idx,min_val_mae,'ro',label=f'epoch: {min_val_mae_idx}')
plt.title('Evolutia de invatare a modelului')
plt.xlabel('Epoci')
plt.ylabel('Eroare (Revenue)')
plt.legend()
plt.show()


# plt.plot(history.history['loss'], label='train')
# plt.plot(history.history['val_loss'], label='val')
# min_val_loss = min(history.history['val_loss'])
# min_val_loss_idx = np.argmin(history.history['val_loss'])
# plt.axhline(min_val_loss, color='red', linestyle='dashed')
# plt.plot(
#     min_val_loss_idx,
#     min_val_loss,
#     'ro',
#     label=f'epoch: {min_val_loss_idx}'
# )
# plt.xlabel('Epoch Number')
# plt.ylabel("Loss Magnitude")
# plt.legend()
# plt.show()

trained_model = load_model('best_model.keras')
new_df = pd.read_csv("restaurant_data_predict.csv")
restaurant_names = new_df['Name']

new_df_clean = new_df.drop(columns=['Name', 'Revenue'], errors='ignore')
new_df_numeric = pd.get_dummies(new_df_clean, columns=["Location", "Cuisine", "Parking Availability"], dtype=float)
new_df_numeric = new_df_numeric.reindex(columns=original_columns, fill_value=0)


X_new_scaled = scaler.transform(new_df_numeric)

predictions = trained_model.predict(X_new_scaled)

output_df = pd.DataFrame({
    'Name': restaurant_names,
    'Real_Revenue': new_df.Revenue,
    'Predicted_Revenue': predictions.flatten(),
    'Variance': new_df.Revenue - predictions.flatten()
})

output_df.to_csv("predictions_with_names.csv", index=False)
print("\nFisierul 'predictions_with_names.csv' cu predictii pentru noile date a fost salvat!")
print(output_df.head())

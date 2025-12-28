# -*- coding: utf-8 -*-
"""
Created on Sat Dec 27 22:16:03 2025

@author: Kaan
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam, SGD, RMSprop
from tensorflow.keras.backend import clear_session
import tensorflow as tf
import seaborn as sns

if "model_trained" not in st.session_state:
    st.session_state.model_trained = False


st.set_page_config(page_title="Cardio ANN", layout="centered")

st.title("❤️ Cardio Disease Prediction with ANN")
st.write("""
In this Streamlit app we can change:
- Optimizer
- Learning Rate
- Epoch
- Dropout
parameters to analyse ANN performance.
""")

st.sidebar.header("Model Options")

optimizer_name = st.sidebar.selectbox(
    "Optimizer",
    ("Adam", "SGD")
)

learning_rate = st.sidebar.slider(
    "Learning Rate",
    0.0001, 0.01, 0.001, 0.0001
)

epochs = st.sidebar.slider(
    "Epoch Count",
    10, 200, 100, 10
)

batch_size = st.sidebar.selectbox(
    "Batch Size",
    (8, 16, 32, 64)
)

use_dropout = st.sidebar.toggle("Use Dropout ?", value=False)

dropout_rate = st.sidebar.slider(
    "Dropout Rate",
    0.1, 0.5, 0.3, 0.1,
    disabled=not use_dropout
)
@st.cache_data
def load_data():
    data = pd.read_csv("cardio.csv", sep=';')

    data.drop("id", axis=1, inplace=True)
    data["gender"] = data["gender"].replace(2, 0)

    data["bmi"] = data.weight / (data.height / 100) ** 2
    data.drop(["height", "weight"], axis=1, inplace=True)
    
    data.age = np.round(data.age/365.25,decimals=1)
    
    X = data.drop("cardio", axis=1)
    y = data["cardio"]

    X = pd.get_dummies(
        X,
        columns=["gender", "cholesterol", "gluc", "smoke", "alco", "active"],
        drop_first=True
    )

    return X, y


X, y = load_data()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=1903
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

def get_optimizer(name, lr):
    if name == "Adam":
        return Adam(learning_rate=lr)
    elif name == "SGD":
        return SGD(learning_rate=lr)
    else:
        return 0

def build_model(input_dim, optimizer, use_dropout=False, dropout_rate=0.3):
    model = Sequential()

    model.add(Dense(16, input_dim=input_dim, activation="relu"))
    if use_dropout:
        model.add(Dropout(dropout_rate))

    model.add(Dense(8, activation="relu"))
    if use_dropout:
        model.add(Dropout(dropout_rate))
        
        model.add(Dense(8, activation="relu"))
        if use_dropout:
            model.add(Dropout(dropout_rate))


    model.add(Dense(1, activation="sigmoid"))

    model.compile(
        optimizer=optimizer,
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model

if st.button("Train the model"): 

    optimizer = get_optimizer(optimizer_name, learning_rate)

    model = build_model(
        X_train.shape[1],
        optimizer,
        use_dropout,
        dropout_rate
    )

    with st.spinner("Model is training..."):
        history = model.fit(
            X_train, y_train,
            validation_split=0.2,
            epochs=epochs,
            batch_size=batch_size,
            verbose=0
        )

    # 🔹 Test değerlendirme
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    st.success(f"✅ Test Accuracy: {acc:.4f}")

    # 🔹 Prediction (BU OLMADAN CM OLMAZ)
    y_prob = model.predict(X_test)
    y_pred = (y_prob > 0.5).astype(int)

    # 🔹 Loss / Accuracy grafikleri
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))

    ax[0].plot(history.history["loss"], label="Train")
    ax[0].plot(history.history["val_loss"], label="Validation")
    ax[0].set_title("Loss")
    ax[0].legend()

    ax[1].plot(history.history["accuracy"], label="Train")
    ax[1].plot(history.history["val_accuracy"], label="Validation")
    ax[1].set_title("Accuracy")
    ax[1].legend()

    st.pyplot(fig)

    # 🔹 Confusion Matrix (tablo)
    st.subheader("📊 Confusion Matrix")
    st.write(confusion_matrix(y_test, y_pred))

    # 🔹 Confusion Matrix Heatmap
    st.subheader("🔥 Confusion Matrix Heatmap")

    cm = confusion_matrix(y_test, y_pred)

    fig_cm, ax_cm = plt.subplots(figsize=(4, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        ax=ax_cm
    )

    ax_cm.set_xlabel("Predicted")
    ax_cm.set_ylabel("Actual")
    ax_cm.set_title("Confusion Matrix")

    st.pyplot(fig_cm)

    # 🔹 Classification Report
    st.subheader("📋 Classification Report")
    report = classification_report(y_test, y_pred, output_dict=True)
    st.dataframe(pd.DataFrame(report).transpose())

    st.session_state.model_trained = True


if st.session_state.model_trained:

    st.divider()
    st.subheader("⚖️ Optimizer Comprasion")

    if "opt_results" not in st.session_state:
        st.session_state.opt_results = None

    if st.button("Run the optimizer comprasion"):

        results = []

        for opt_name in ["Adam", "SGD"]:
            tf.keras.backend.clear_session()

            opt = get_optimizer(opt_name, learning_rate)

            model_cmp = build_model(
                X_train.shape[1],
                opt,
                use_dropout,
                dropout_rate
            )

            model_cmp.fit(
                X_train, y_train,
                epochs=epochs,
                batch_size=batch_size,
                verbose=0
            )

            _, acc_cmp = model_cmp.evaluate(X_test, y_test, verbose=0)

            results.append({
                "Optimizer": opt_name,
                "Learning Rate": learning_rate,
                "Epoch": epochs,
                "Batch Size": batch_size,
                "Dropout": use_dropout,
                "Accuracy": round(acc_cmp, 4)
            })

        st.session_state.opt_results = pd.DataFrame(results)

    if st.session_state.opt_results is not None:
        st.success("✅ Optimizer comprasion completed !")
        st.table(st.session_state.opt_results)






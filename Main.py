from tkinter import messagebox
from tkinter import *
from tkinter import simpledialog
import tkinter
from tkinter import ttk
from tkinter import filedialog
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import AdaBoostRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.utils import resample
from sklearn.model_selection import train_test_split

global folder, algorithm_names, MAE_list, MSE_list, RMSE_list, R2_list, Accuracy_list

algorithm_names = []
MAE_list = []
MSE_list = []
RMSE_list = []
R2_list = []
Accuracy_list = []

folder = "models"
if not os.path.exists(folder):
    os.makedirs(folder)


global filename
model_folder = "model"

def uploadDataset(): 
    global dataset, df
    filename = filedialog.askopenfilename(initialdir = "Dataset")
    text.delete('1.0', END)
    text.insert(END,filename+' Loaded\n')
    df = pd.read_csv(filename)
    text.insert(END,str(df.head())+"\n\n")

def preprocess_df_features(df, target_col="Revenue(billions US$)"):
    text.delete('1.0', END)
    global X, y, scaler, encoders
    df = df.copy()
    
    X = df.drop(columns=[target_col])
    y = df[target_col]  
    
    num_cols = X.select_dtypes(include=["int64", "float64"]).columns
    cat_cols = X.select_dtypes(include=["object"]).columns
    
    scaler = StandardScaler()
    X[num_cols] = scaler.fit_transform(X[num_cols])
    
    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        encoders[col] = le

    text.insert(END,str(X.head())+"\n\n")
    
    
    

def EDA(df):
    if df is None:
        messagebox.showerror("Error", "Please upload dataset first")
        return
    
    plt.figure(figsize=(10,6))
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(6,4))
    sns.histplot(df["Revenue(billions US$)"], kde=True)
    plt.title("Revenue Distribution")
    plt.tight_layout()
    plt.show()



def Data_splitting():
    text.delete('1.0', END)
    global  x_train, x_test, y_train, y_test
    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    text.insert(END, "-----Dataset Splitting-----\n\n")
    text.insert(END,str(x_train.head())+"\n\n")
    text.insert(END,str(y_train.head())+"\n\n")

def calculateRegressionMetrics(algorithm, preds, y_test, tolerance=0.1):
    global mae, mse, rmse, r2, mask, accuracy
    mae = mean_absolute_error(y_test, preds)
    mse = mean_squared_error(y_test, preds)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, preds)

    mask = y_test != 0
    accuracy = np.mean(
        np.abs(y_test[mask] - preds[mask]) <= tolerance * y_test[mask]
    ) * 100

    algorithm_names.append(algorithm)
    MAE_list.append(mae)
    MSE_list.append(mse)
    RMSE_list.append(rmse)
    R2_list.append(r2)
    Accuracy_list.append(accuracy)

    text.insert(END, f"{algorithm} Accuracy (±{int(tolerance*100)}%): {accuracy:.2f}%")

    os.makedirs("results", exist_ok=True)

    plt.figure(figsize=(7,7))
    plt.scatter(y_test, preds, alpha=0.6)
    plt.plot([y_test.min(), y_test.max()],
             [y_test.min(), y_test.max()],
             linestyle="--")
    plt.xlabel("Actual Values")
    plt.ylabel("Predicted Values")
    plt.title(f"{algorithm} : Actual vs Predicted")
    plt.tight_layout()
    plt.savefig(f"results/{algorithm.replace(' ', '_').lower()}_actual_vs_pred.png")
    plt.show()

def show_metrics_and_plot(name, y_test, preds):
    text.insert(END, name)
    text.insert(END, f"R2  : {r2_score(y_test, preds):.4f}\n")
    text.insert(END, f"MSE : {mean_squared_error(y_test, preds):.4f}\n")
    text.insert(END, f"RMSE: {np.sqrt(mean_squared_error(y_test, preds)):.4f}\n")
    text.insert(END, "-" * 40 + "\n")


    os.makedirs("results", exist_ok=True)

    plt.figure(figsize=(6,6))
    plt.scatter(y_test, preds, alpha=0.6)
    plt.plot([y_test.min(), y_test.max()],
             [y_test.min(), y_test.max()],
             linestyle="--")
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.title(f"{name} : Actual vs Predicted")
    plt.tight_layout()
    plt.savefig(f"results/{name.replace(' ', '_').lower()}_actual_vs_pred.png")
    plt.show()

def Model1():
    global path, lr, preds

    path = f"{folder}/linear_regressor.pkl"
    
    if os.path.exists(path):
        lr = joblib.load(path)
    else:
        lr = LinearRegression()
        lr.fit(x_train, y_train)
        joblib.dump(lr, path) 
    
    preds = lr.predict(x_test)
    show_metrics_and_plot("Linear Regression", y_test, preds)

def Model2():
    global path
    path = f"{folder}/decision_tree_regressor1.pkl"

    try:
        if os.path.exists(path):
            dt = joblib.load(path)
        else:
            raise FileNotFoundError
    except Exception as e:
        text.insert(END, "Failed to load saved model. Retraining...\nReason:", e)

        dt = DecisionTreeRegressor(
            max_depth=1,
            min_samples_split=20,
            min_samples_leaf=15,
            random_state=42
        )
        dt.fit(x_train, y_train)
        joblib.dump(dt, path)

    preds = dt.predict(x_test)
    show_metrics_and_plot("Decision Tree Regression", y_test, preds)


def Model3():
    path = f"{folder}/knn_regressor2.pkl"

    try:
        if os.path.exists(path):
            knn = joblib.load(path)
        else:
            raise FileNotFoundError
    except Exception as e:
        print("Failed to load saved KNN model. Retraining...\nReason:", e)

        knn = KNeighborsRegressor(n_neighbors=30)
        knn.fit(x_train, y_train)
        joblib.dump(knn, path)

    preds = knn.predict(x_test)
    show_metrics_and_plot("KNN Regression", y_test, preds)

def Model4():
    global adadt, preds
    path = f"{folder}/ADTBR.pkl"

    try:
        if os.path.exists(path):
            adadt = joblib.load(path)
        else:
            raise FileNotFoundError
    except Exception as e:
        print("Failed to load AdaBoost model. Retraining...\nReason:", e)

        adadt = AdaBoostRegressor(
            
            n_estimators=800,
            learning_rate=0.05,
            random_state=42
        )
        adadt.fit(x_train, y_train)
        joblib.dump(adadt, path)

    preds = adadt.predict(x_test)
    show_metrics_and_plot(
        "AdaBoost model Regressor",
        y_test,
        preds
    )


def uploadTestdata(): 
    global testdata
    filename = filedialog.askopenfilename(initialdir="Dataset")
    
    if not filename:
        return
    
    text.delete('1.0', END)
    text.insert(END, filename + ' Loaded\n')
    
    testdata = pd.read_csv(filename)
    text.insert(END, str(testdata.head()) + "\n\n")


def preprocess_test(test):
    global scaler, encoders, num_cols, cat_cols, scaler
    
    test = test.copy()
    
    num_cols = test.select_dtypes(include=["int64", "float64"]).columns
    cat_cols = test.select_dtypes(include=["object"]).columns
    
    # Use EXISTING scaler
    scaler = StandardScaler()
    test[num_cols] = scaler.fit_transform(test[num_cols])
    
    # Use EXISTING encoders
    for col in cat_cols:
        if col in encoders:
            test[col] = encoders[col].transform(test[col])
    
    text.insert(END, "Pre-processe completed.....")
    
    return test


def predict_test_data():
    global testdata, adadt
    
    processed_test = preprocess_test(testdata)
    preds = adadt.predict(processed_test)
    
    testdata["Predictions"] = preds
    
    text.delete('1.0', END)
    text.insert(END, str(testdata.head()))


main = Tk()

# Get the screen width and height
screen_width = main.winfo_screenwidth()
screen_height = main.winfo_screenheight()

# Set the window size to the screen dimensions
main.geometry(f"{screen_width}x{screen_height}")


font = ('times', 15, 'bold')
title = Label(main, text='Revenue Forecasting')
title.config(bg='gold2', fg='thistle1')  
title.config(font=font)           
title.config(height=3, width=130)       
title.place(x=0,y=5)

font1 = ('times', 13, 'bold')
ff = ('times', 12, 'bold')

uploadButton = Button(main, text="Dataset", command=uploadDataset)
uploadButton.place(x=20,y=100)
uploadButton.config(font=ff)

processButton = Button(main, text="Preprocessing", command= lambda:preprocess_df_features(df))
processButton.place(x=20,y=150)
processButton.config(font=ff)

EDAButton = Button(main, text="EDA", command=lambda: EDA(df))
EDAButton.place(x=20,y=200)
EDAButton.config(font=ff)

EDAButton = Button(main, text="Data Splitting", command= Data_splitting)
EDAButton.place(x=20,y=250)
EDAButton.config(font=ff)

EDAButton = Button(main, text="Linear Regression", command= Model1)
EDAButton.place(x=20,y=300)
EDAButton.config(font=ff)

EDAButton = Button(main, text="Decision Tree", command= Model2)
EDAButton.place(x=20,y=350)
EDAButton.config(font=ff)

EDAButton = Button(main, text="KNN Regression", command= Model3)
EDAButton.place(x=20,y=400)
EDAButton.config(font=ff)

EDAButton = Button(main, text="AdaBoost model", command= Model4)
EDAButton.place(x=20,y=450)
EDAButton.config(font=ff)

# Upload Test Data Button
uploadTestButton = Button(main, text="Upload Test Data", command=uploadTestdata)
uploadTestButton.place(x=20, y=500)
uploadTestButton.config(font=ff)

# Preprocess Test Data Button
preprocessTestButton = Button(main, text="Preprocess Test Data", command=lambda: preprocess_test(testdata))
preprocessTestButton.place(x=20, y=550)
preprocessTestButton.config(font=ff)

# Predict Button
predictButton = Button(main, text="Predict", command=predict_test_data)
predictButton.place(x=20, y=600)
predictButton.config(font=ff)

font1 = ('times', 12, 'bold')
text=Text(main,height=30,width=145)
scroll=Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=330,y=100)
text.config(font=font1)

main.config(bg='DarkSlateGray1')
main.mainloop()

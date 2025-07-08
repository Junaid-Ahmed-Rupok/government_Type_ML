import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import OrdinalEncoder


def preprocessing(read_csv):
    df = pd.read_csv(read_csv)  # converting the csv file into a dataframe

    for cols in df.columns:
        if df[cols].isna().sum() >= df.shape[0] * 0.6:
            df = df.drop(columns=[cols])  # dropping the unexpected column

    if df.isna().sum().sum():
        df = df.apply(
            lambda cols: cols.fillna(cols.mean()) if np.issubdtype(cols.dtype, np.number)
            else cols.fillna(cols.mode()[0])
        )  # dealing with the null values

    if df.duplicated().sum() > 0:
        df = df.drop_duplicates()  # dealing with duplicates
    # ['Autocracy = 0' 'Democracy = 1' 'Hybrid = 2' 'Military = 3' 'Monarchy = 4' 'Communist = 5'
    #  'Theocracy = 6']
    df['government_type'] = df['government_type'].apply(lambda x: 0 if x == 'Autocracy' else 1 if x == 'Democracy'
    else 2 if x == 'Hybrid' else 3 if x == 'Military' else 4 if x == 'Monarchy'
    else 5 if x == 'Communist' else 6)

    encoder = OrdinalEncoder()  # defining the encoder

    df_cats = df.select_dtypes(include=['object']).columns.tolist()  # categorical features of the dataframe
    df[df_cats] = encoder.fit_transform(df[df_cats])  # encoding the categorical values

    joblib.dump(encoder, 'encoder.pkl')  # dumping the encoder

    return df


cleaned_dataframe = preprocessing(
    r"C:\Users\JUNAID AHMED\Hello\DATASETS\government_type_dataset.csv")  # cleaing using the preprocessing function

joblib.dump(cleaned_dataframe, 'cleaned_dataframe.pkl')  # dumping the cleaned dataframe



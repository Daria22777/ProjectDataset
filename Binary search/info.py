import pandas as pd
df = pd.read_csv("flights.csv", dtype = {"ORIGIN_AIRPORT" : str, "DESTINATION_AIRPORT": str})
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)

##print(df.head(10))
##print(df.info())
##print(df.isna().sum())
print(df.describe())
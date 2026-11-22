import pandas as pd
import numpy as np

df = pd.read_csv("flights.csv", usecols = ["TAXI_OUT"])
taxi_array = df["TAXI_OUT"].to_numpy()

def check(x):
    successful_flights = np.sum(taxi_array <= x)
    fraction_successful_flights = successful_flights / len(taxi_array)
    return fraction_successful_flights >= 0.90

def search():
    l = int(df["TAXI_OUT"].min())
    r = int(df["TAXI_OUT"].max())
    result = -1
    while l <= r:
        middle = (l + r) // 2
        if check(middle):
            r = middle - 1
            result = middle
        else:
            l = middle + 1
    return result

print(f"Минимальное время для руления по ВВП: {search()} минут")
print("check(27):", check(27))
print("check(26)", check(26))


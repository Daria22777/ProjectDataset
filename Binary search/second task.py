import pandas as pd
import numpy as np

df = pd.read_csv('flights.csv', usecols = ['DISTANCE', 'FLIGHT_NUMBER'])

df['DISTANCE'] = df['DISTANCE'].fillna(0).astype(int)
df['FLIGHT_NUMBER'] = df['FLIGHT_NUMBER'].fillna('UNKNOWN')


min_distance = df['DISTANCE'].min()
max_distance = df['DISTANCE'].max()
all_flights = len(df)
distances = df['DISTANCE'].astype(int).to_numpy()

def check(X):
    count = np.sum(distances <= X)
    return count/all_flights <= 0.2

def search():
    l = min_distance
    r = max_distance
    result = -1
    while l <= r:
        middle = (l + r) // 2
        if check(middle):
            l = middle + 1
            result = middle
        else:
            r = middle - 1

    return result

print("Максимальный порог дистанции:", search())
print("check(327)=",check(327))
print("check(328)=",check(328))

print(min_distance, max_distance)
import pandas as pd
import numpy as np

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)

df = pd.read_csv('flights.csv', usecols = ['AIRLINE', "DEPARTURE_DELAY", "ELAPSED_TIME", "SCHEDULED_TIME"])

aviacompany_df = df[df["AIRLINE"] == "AA"]
aviacompany_delay = aviacompany_df["DEPARTURE_DELAY"] + aviacompany_df["ELAPSED_TIME"] - aviacompany_df["SCHEDULED_TIME"]
final_delay = aviacompany_delay.fillna(9999).to_numpy()

def check(x, delays):
    all_time = x - delays
    average_value_time_reserve = (all_time >= 45).mean()
    return average_value_time_reserve >= 0.95

def search(delays_array):
    l = 45
    r = 300
    result = -1
    while l <= r:
        middle = (l + r) // 2
        if check(middle, delays_array):
            result = middle
            r = middle - 1
        else:
            l = middle + 1
    return result

company_delays = final_delay
required_time = search(company_delays)

print(f"Минимальное время(в мин.):{required_time}")
print(f"check(133) = {check(133, company_delays)}")
print(f"check(132) = {check(132, company_delays)}")
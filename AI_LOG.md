# AI_LOG

## Інструменти

Claude Opus 5.6 (Medium efforts) для генерації коду та консультацій по предметній області (наприклад коректність координат, площі в акрах і т.д.)

## Ключові запити (3–5)

Запит
```
Check and clean the data. Check for duplicates, missing data, align data between data sets (so that same  data can be cross-referenced by datasets). 
Convert data to correct data types. Use pandas and numpy only, don't use iterrows or row loops.
```
Результат
```
import numpy as np
import pandas as pd

DATA_URL = "https://raw.githubusercontent.com/masters24-cloud/set-python-hackathon-data/main/"

parks = pd.read_csv(DATA_URL + "parks.csv")
subway = pd.read_csv(DATA_URL + "subway_stations.csv")
population = pd.read_csv(DATA_URL + "population_by_zip.csv")

print("Duplicates:", parks.duplicated().sum(), subway.duplicated().sum(), population.duplicated().sum())
print(parks.isna().sum(), subway.isna().sum(), population.isna().sum(), sep="\n\n")
print(parks.dtypes, subway.dtypes, population.dtypes, sep="\n\n")

# Parks: 61 duplicates; the first letter of park_id is the borough; areas above 3000 are in m², not acres
parks = parks.drop_duplicates().reset_index(drop=True)
parks["borough"] = parks["borough"].fillna(parks["park_id"].str[0])
parks["acres"] = np.where(parks["acres"] > 3000, parks["acres"] / 4046.8564, parks["acres"]).round(3)

# Subway: lat and lon are swapped in 19 rows
swapped = subway["lat"] < 0
subway["lat"], subway["lon"] = (
    np.where(swapped, subway["lon"], subway["lat"]),
    np.where(swapped, subway["lat"], subway["lon"]),
)

# Population: drop the dummy zip; remove commas and spaces; "unknown" becomes missing
population = population[population["zipcode"] != 99999].reset_index(drop=True)
population["population"] = pd.to_numeric(
    population["population"].str.replace(",", "").str.strip(), errors="coerce"
)

parks["zipcode"] = parks["zipcode"].astype("string")
parks["waterfront"] = parks["waterfront"].astype("boolean")
subway[["station_id", "complex_id"]] = subway[["station_id", "complex_id"]].astype("string")
population["zipcode"] = population["zipcode"].astype("string")
population["population"] = population["population"].astype("Int64")

# Same borough names in all three tables
borough_names = {
    "M": "Manhattan", "B": "Brooklyn", "Bk": "Brooklyn", "Q": "Queens",
    "X": "Bronx", "Bx": "Bronx", "R": "Staten Island", "SI": "Staten Island",
}
parks["borough"] = parks["borough"].map(borough_names)
subway["borough"] = subway["borough"].map(borough_names)

# One population zone can cover several zips, so give each park its zone
population = population.rename(columns={"zipcode": "zip_zone"})
zip_to_zone = (
    population.assign(zipcode=population["zip_label"].str.split(", "))
    .explode("zipcode")
    .set_index("zipcode")["zip_zone"]
)
parks["zip_zone"] = parks["zipcode"].map(zip_to_zone)
```

Що змінив
Окрім очевидних перевірок на дублікати і пусті комірки, Клод підсвітив проблеми з координатами та акрами які я спершу не здогадався перевірити.
Але агент просто виправив данні. Додатково, також з допомогою Клода продумали як такі данні можна перевіряти:
- для координат в межах одного міста вони не мусять радикально відрізнятися (перевіряємо мін і макс)
- для акрів звірюємо в межах одного типу медіану і максимальне


Запит
```
For each zip zone calculate distance from its center to subway nearest subway station and to nearest park with square equal to N acres. Add new columns to dataset
```

Результат
```
PARAMS = {
    "min_park_acres": 10,      # N: the smallest park that counts
    "earth_radius_km": 6371,
}

def nearest_km(zones, places):
    """Distance in km from each zone centre to the closest place (haversine)."""
    lat1 = np.radians(zones["lat"].to_numpy())[:, None]
    lon1 = np.radians(zones["lon"].to_numpy())[:, None]
    lat2 = np.radians(places["lat"].to_numpy())
    lon2 = np.radians(places["lon"].to_numpy())

    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    distances = 2 * PARAMS["earth_radius_km"] * np.arcsin(np.sqrt(a))   # rows = zones, columns = places
    return distances.min(axis=1)

big_parks = parks[parks["acres"] >= PARAMS["min_park_acres"]].dropna(subset=["lat", "lon"])

population["nearest_subway_km"] = nearest_km(population, subway).round(2)
population["nearest_park_km"] = nearest_km(population, big_parks).round(2)

display(population.head())
display(population[["nearest_subway_km", "nearest_park_km"]].describe())
```
Нічого не змінював

Запит
```
I want to create "unavailable index". It should combine population size distance to subway and distance to park into single number. Each component of this index should have weight and should be in PARAMS. Cause according to the task there is no hint about component, all components have equal weight - distance to subway should be 1/3,  1/3 for population size and 1/3  for distance to park
```

Результат
```
PARAMS["index_weights"] = {
    "nearest_subway_km": 1 / 3,
    "population": 1 / 3,
    "nearest_park_km": 1 / 3,
}

weights = pd.Series(PARAMS["index_weights"])
assert np.isclose(weights.sum(), 1)

# Share of zones with the same or a lower value: 1 = the worst zone
scaled = population[weights.index].astype("float64").rank(pct=True)

population["unavailability_index"] = (scaled * weights).sum(axis=1, skipna=False).round(3)

display(population.nlargest(10, "unavailability_index")[
    ["zip_zone", "borough", "population", "nearest_subway_km", "nearest_park_km", "unavailability_index"]
])
```

Нічого не змінював

## Де ШІ помилився

Що саме було неправильно, як ви це помітили і як виправили.

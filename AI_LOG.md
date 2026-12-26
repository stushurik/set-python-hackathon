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

Запит
```
You are EDA expert, using previously provided and cleaned dataset, answer for 2 questions:
1) How many acres per person for each zone within 1.5km
2) How many station per station per zone within 1.5km
Do vectorized calculation using pandas and numpy. 
Using previously created unavailability_index and answer to 2 questions above, find worst 25% and highlight overlaping zones in all 3
```

Результат
```
def distance_km(zones, places):
    """Distances in km: rows = zones, columns = places (haversine)."""
    lat1 = np.radians(zones["lat"].to_numpy())[:, None]
    lon1 = np.radians(zones["lon"].to_numpy())[:, None]
    lat2 = np.radians(places["lat"].to_numpy())
    lon2 = np.radians(places["lon"].to_numpy())
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * PARAMS["earth_radius_km"] * np.arcsin(np.sqrt(a))


def nearest_km(zones, places):
    """Distance in km from each zone centre to the closest place."""
    return distance_km(zones, places).min(axis=1)


def plot_worst(flag, column, ascending, title, ylabel, number_format):
    """One bar per zone in the worst quarter; orange = worst quarter on all three measures."""
    data = population[population[flag]].sort_values([column, "population"], ascending=[ascending, False])
    marked = data[data["bad_in_all_3"]]
    colors = np.where(data["bad_in_all_3"], "#f47230", "#257de0")

    fig, ax = plt.subplots(figsize=(18, 6))
    bars = ax.bar(data["zip_zone"], data[column], color=colors, width=0.75)
    ax.bar_label(bars, fmt=number_format, padding=6, fontsize=9, color="#444444")
    ax.scatter(marked["zip_zone"], np.zeros(len(marked)), color="#f47230", s=45, zorder=3, clip_on=False)   # visible even at 0
    ax.set_title(f"{title}: worst {PARAMS['worst_share']:.0%} ({len(data)} zones)", loc="left", fontweight="bold", pad=30)
    ax.set_ylabel(ylabel)
    ax.set_xlim(-0.7, len(data) - 0.3)
    ax.margins(y=0.12)
    if number_format == "{:.0f}":   # whole numbers only
        ax.set_yticks(range(data[column].max() + 1))
    ax.tick_params(axis="x", rotation=90, length=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(handles=[Patch(color="#f47230", label="Worst quarter on all three measures"),
                       Patch(color="#257de0", label="Other zones")],
              frameon=False, loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=2)
    plt.tight_layout()
    plt.show()

    real_parks = parks[~parks["type"].isin(PARAMS["non_park_types"])]
big_parks = real_parks[real_parks["acres"] >= PARAMS["min_park_acres"]].dropna(subset=["lat", "lon"])
print("Large parks:", len(big_parks))   # 184, was 210

population["nearest_subway_km"] = nearest_km(population, subway).round(2)
population["nearest_park_km"] = nearest_km(population, big_parks).round(2)

display(population.head())
display(population[["nearest_subway_km", "nearest_park_km"]].describe())


weights = pd.Series(PARAMS["unavailability_index_weights"])
assert np.isclose(weights.sum(), 1)

# Share of zones with the same or a lower value: 1 = the worst zone
scaled = population[weights.index].astype("float64").rank(pct=True)

population["unavailability_index"] = (scaled * weights).sum(axis=1, skipna=False).round(3)

display(population.nlargest(10, "unavailability_index")[
    ["zip_zone", "borough", "population", "nearest_subway_km", "nearest_park_km", "unavailability_index"]
])


# Park acres per 1,000 people and stations within walking distance
radius = PARAMS["radius_km"]
share = PARAMS["worst_share"]
people = population["population"].astype("float64")
located_parks = real_parks.dropna(subset=["lat", "lon", "acres"])
stations = subway.drop_duplicates("complex_id")   # count each station complex once

# True where the centre is within the radius; @ adds up the matching values in each row
acres_nearby = (distance_km(population, located_parks) <= radius) @ located_parks["acres"].to_numpy()
people_nearby = (distance_km(population, population) <= radius) @ people.fillna(0).to_numpy()
population["acres_per_1000"] = (acres_nearby / pd.Series(people_nearby, index=population.index) * 1000).where(people.notna())
population["stations_nearby"] = (distance_km(population, stations) <= radius).sum(axis=1)

# The worst quarter of zones by each measure
population["bad_index"] = population["unavailability_index"] >= population["unavailability_index"].quantile(1 - share)
population["bad_parks"] = population["acres_per_1000"] <= population["acres_per_1000"].quantile(share)
population["bad_stations"] = population["stations_nearby"] <= population["stations_nearby"].quantile(share)
population["bad_in_all_3"] = population[["bad_index", "bad_parks", "bad_stations"]].all(axis=1)

print(population[["bad_index", "bad_parks", "bad_stations", "bad_in_all_3"]].sum())   # 44, 44, 56, 12

plot_worst("bad_index", "unavailability_index", False,
           "Unavailability index", "Index (higher = worse)", "{:.2f}")
plot_worst("bad_parks", "acres_per_1000", True,
           f"Park space per person within {radius} km", f"Park acres per 1,000 people within {radius} km", "{:.2f}")
plot_worst("bad_stations", "stations_nearby", True,
           f"Subway stations within {radius} km", f"Number of stations within {radius} km", "{:.0f}")

# Zones in the worst quarter on all three measures
display(population[population["bad_in_all_3"]].sort_values("unavailability_index", ascending=False)[
    ["zip_zone", "borough", "population", "unavailability_index", "acres_per_1000", "stations_nearby"]
])
```

ШІ підставив буквально числа 1.5 та 25 я лише замінив на параметризовані версії


## Де ШІ помилився

Що саме було неправильно, як ви це помітили і як виправили.

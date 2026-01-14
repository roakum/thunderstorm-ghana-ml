# Station-to-zone 
station_zone = {
    # Northern Zone
    "Navrongo": "North",
    "Wa": "North",
    "Bole": "North",
    "Tamale": "North",
    "Yendi": "North",

    # Middle Zone
    "Wenchi": "Middle",
    "Sunyani": "Middle",
    "Kete_Krachi": "Middle",
    "Sefwi_Bekwai": "Middle",
    "Kumasi": "Middle",
    "Abetifi": "Middle",
    "Akim_Oda": "Middle",
    "Koforidua": "Middle",
    "Akuse": "Middle",
    "Ho": "Middle",

    # Coastal Zone
    "Axim": "Coast",
    "Takoradi": "Coast",
    "Saltpond": "Coast",
    "Accra": "Coast",
    "Tema": "Coast",
    "Ada": "Coast",
    "Akatsi": "Coast"
}


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
df = pd.read_excel("results.xlsx")
df["Residual"] = df["Observed"] - df["Predicted"]
df["Zone"] = df["Stations"].map(station_zone)

# Sort stations by zone
zone_order = ["North", "Middle", "Coast"]
df["Zone"] = pd.Categorical(df["Zone"], categories=zone_order, ordered=True)
df = df.sort_values(["Zone", "Stations"])

plt.figure(figsize=(18,7))

sns.boxplot(
    data=df,
    x="Stations",
    y="Residual",
    hue="Zone",
    palette={"North":"#4CAF50", "Middle":"#6A5ACD", "Coast":"#00ADEF"}
)

plt.xticks(rotation=45, ha="right", fontsize=15)
plt.yticks(fontsize=15)
plt.xlabel("Stations", fontsize=15)
plt.ylabel("Residual (Observed - Predicted)", fontsize=15)
#plt.title("Station-wise Residual Distribution by Climatic Zone", fontsize=14)
plt.legend(title="Zone", fontsize=15)
plt.tight_layout()

plt.savefig("station_residual_boxplot.eps", format="eps", dpi=500)




import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Make file paths relative to this script file so the script works when
# executed from any working directory.
here = Path(__file__).resolve().parent
csv_path = here / "API_SP.URB.TOTL.IN.ZS_DS2_en_csv_v2_121583.csv"
print(f"Reading CSV: {csv_path}")

# Load World Bank CSV. The first 4 rows are metadata, so skip them.
df = pd.read_csv(csv_path, skiprows=4)

# Filter Denmark
dk = df[df["Country Code"] == "DNK"]

# Convert from wide format to long format
year_cols = [col for col in dk.columns if col.isdigit()]

dk_long = dk.melt(
    id_vars=["Country Name", "Country Code", "Indicator Name", "Indicator Code"],
    value_vars=year_cols,
    var_name="year",
    value_name="urban_population_share"
)

# Clean types
dk_long["year"] = dk_long["year"].astype(int)
dk_long["urban_population_share"] = pd.to_numeric(
    dk_long["urban_population_share"],
    errors="coerce"
)

# Remove missing values
dk_long = dk_long.dropna(subset=["urban_population_share"])

# Save cleaned file
out_csv = here / "denmark_urban_population_share.csv"
dk_long.to_csv(out_csv, index=False)
print(f"Wrote cleaned CSV to {out_csv}")

# Plot (save only; avoid interactive show())
plt.figure(figsize=(10, 6))
plt.plot(dk_long["year"], dk_long["urban_population_share"], marker="o")
plt.title("Urban Population Share in Denmark")
plt.xlabel("Year")
plt.ylabel("Urban population (% of total population)")
plt.grid(True, alpha=0.3)
plt.tight_layout()
out_png = here / "denmark_urban_population_share.png"
plt.savefig(out_png, dpi=300)
plt.close()
print(f"Saved plot to {out_png}")

print(dk_long.tail())
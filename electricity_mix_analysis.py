"""
electricity_mix_analysis.py

Reads a semicolon-separated CSV `electricity_mix_raw.csv`, computes annual
domestic generation totals and percentage shares, calculates annual average
CO2 intensity, saves results to CSV, and writes two plots.

Usage: run in the folder containing `electricity_mix_raw.csv`.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def main():
    # Input / output filenames
    input_csv = "electricity_mix_raw.csv"
    output_csv = "annual_electricity_mix.csv"
    co2_plot = "annual_co2_intensity.png"
    shares_plot = "annual_electricity_mix_shares.png"

    # Read the CSV with semicolon separator and comma decimal mark
    # Many CSV exports use comma as decimal separator (e.g. 480,616575)
    df = pd.read_csv(input_csv, sep=";", decimal=",", low_memory=False)

    # Parse TimeDK column to datetime and extract year
    df["TimeDK"] = pd.to_datetime(df.get("TimeDK"), errors="coerce")
    df["Year"] = df["TimeDK"].dt.year

    # Define domestic generation columns (exclude exchange columns)
    domestic_sources = [
        "OffshoreWindPower",
        "OnshoreWindPower",
        "HydroPower",
        "SolarPower",
        "SolarPowerSelfCon",
        "Biomass",
        "Biogas",
        "Waste",
        "FossilGas",
        "FossilOil",
        "FossilHardCoal",
    ]

    # Ensure numeric conversion for domestic sources and CO2 intensity
    numeric_cols = domestic_sources + ["CO2PerkWh"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            # If a column is missing, create it filled with NaN
            df[col] = np.nan

    # Group by year (rows with missing Year will be ignored)
    grouped = df.groupby("Year")

    # Annual average CO2 per kWh (skip NaNs automatically)
    annual_avg_co2 = grouped["CO2PerkWh"].mean()

    # Annual total generation per domestic source (treat NaN as 0 for sums)
    annual_totals = grouped[domestic_sources].sum()

    # Total domestic generation per year (sum across sources)
    annual_totals["total_generation"] = annual_totals.sum(axis=1)

    # Calculate percentage shares for each source; avoid divide-by-zero
    total_gen_nonzero = annual_totals["total_generation"].replace(0, np.nan)
    annual_shares = (annual_totals[domestic_sources].div(total_gen_nonzero, axis=0)
                     .fillna(0) * 100)

    # Assemble final DataFrame
    result = pd.concat(
        [annual_avg_co2.rename("annual_avg_CO2PerkWh"),
         annual_totals.add_prefix("total_").rename(columns={"total_total_generation": "total_generation"})],
        axis=1,
    )

    # Add share columns with suffix
    share_columns = {col: f"{col}_share" for col in domestic_sources}
    annual_shares_renamed = annual_shares.rename(columns=share_columns)

    result = pd.concat([result, annual_shares_renamed], axis=1)

    # Reset index so Year becomes a column
    result = result.reset_index()

    # Save yearly results to CSV
    result.to_csv(output_csv, index=False)
    print(f"Saved annual results to {output_csv}")

    # --- Plot 1: annual average CO2 intensity (line plot) ---
    plt.figure(figsize=(8, 4.5))
    plt.plot(result["Year"], result["annual_avg_CO2PerkWh"], marker="o", linestyle="-")
    plt.xlabel("Year")
    # Treat CO2PerkWh as g CO2e/kWh
    plt.ylabel("Average CO2e (g CO2e/kWh)")
    plt.title("Annual Average CO2 Intensity")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(co2_plot, dpi=300)
    plt.close()
    print(f"Saved CO2 intensity plot to {co2_plot}")

    # --- Plot 2: stacked area plot of generation shares ---
    # Prepare shares DataFrame for plotting (years sorted)
    shares_plot_df = result[["Year"] + [f"{s}_share" for s in domestic_sources]].copy()
    shares_plot_df = shares_plot_df.sort_values("Year")

    years = shares_plot_df["Year"].values
    share_arrays = [shares_plot_df[f"{s}_share"].values for s in domestic_sources]

    plt.figure(figsize=(10, 6))
    plt.stackplot(years, share_arrays, labels=domestic_sources)
    plt.xlabel("Year")
    plt.ylabel("Percentage share of domestic generation (%)")
    plt.title("Annual Electricity Generation Shares (Domestic Sources)")
    plt.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    plt.tight_layout()
    plt.savefig(shares_plot, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved generation shares plot to {shares_plot}")

    # --- CO2 projection to 2040 ---
    # Create scenario projections for use in a transport scenario analysis.
    # Assumptions / source:
    # - CO2PerkWh is treated as grams CO2e per kWh.
    # - Historical values are the annual averages calculated above.
    # - The last observed annual value is used as the starting point (year = last_year).
    # - Projections are linear interpolations from the last observed value (at last_year)
    #   to the scenario target in 2040. Scenario years start at last_year+1 and end at 2040.
    # - Scenario source references:
    #   Social- og Boligstyrelsen / Artelia A/S, "Emissionsfaktorer for el, fjernvarme og
    #   ledningsgas for 2025-2075", 2023.
    #   Official page: https://www.sbst.dk/udgivelser/2023/emissionsfaktorer-for-el-fjernvarme-og-ledningsgas-2025-2075
    # - Context (Danish climate targets): Denmark's Climate Act (70% reduction by 2030,
    #   net zero by 2050): https://www.en.kefm.dk/Media/6/4/Climate%20act%20fact-sheet%20FINAL-a-webtilg%C3%A6ngelig.pdf

    proj_csv = "electricity_co2_projection_2040.csv"
    proj_plot = "electricity_co2_projection_2040.png"

    # Prepare historical series (drop NaN values)
    hist = result[["Year", "annual_avg_CO2PerkWh"]].dropna().copy()
    hist_years = hist["Year"].astype(int).values
    hist_values = hist["annual_avg_CO2PerkWh"].values

    if len(hist_years) == 0:
        print("No historical CO2 data available for projection.")
        return

    last_year = int(hist_years.max())
    last_value = float(hist.loc[hist["Year"] == last_year, "annual_avg_CO2PerkWh"].iloc[0])

    # Projection targets in g CO2e/kWh (converted from kg if source used kg)
    targets = {
        # slow_decarbonization uses BR18 2023 factor: 0.0403 kg CO2e/kWh -> 40.3 g CO2e/kWh
        "slow_decarbonization": 40.3,
        # expected_pathway: 0.0285 kg CO2e/kWh -> 28.5 g CO2e/kWh
        "expected_pathway": 28.5,
        # fast_renewable: counterfactual sensitivity case
        "fast_renewable": 15.0,
    }

    proj_rows = []

    # Historical rows: label as 'historical'
    for y, v in zip(hist_years, hist_values):
        proj_rows.append({"year": int(y), "scenario": "historical", "CO2PerkWh": float(v)})

    # Create projections including the last observed year so scenario lines start
    # exactly at the historical last value (removes gaps between historical and
    # scenario lines). Interpolate linearly from last_year -> 2040 inclusive.
    span = 2040 - last_year
    if span < 0:
        span = 0

    for name, target in targets.items():
        if span == 0:
            # If last_year >= 2040, produce a single-point projection at last_year
            yrs = np.array([last_year])
            vals = np.array([last_value])
        else:
            # Include last_year as the first point and 2040 as the last point
            yrs = np.arange(last_year, 2040 + 1)
            vals = np.linspace(last_value, float(target), num=span + 1)

        for y, v in zip(yrs, vals):
            proj_rows.append({"year": int(y), "scenario": name, "CO2PerkWh": float(v)})

    proj_df = pd.DataFrame(proj_rows)

    # Save projection CSV
    proj_df.to_csv(proj_csv, index=False)
    print(f"Saved CO2 projection to {proj_csv}")

    # Plot historical and scenario projections
    plt.figure(figsize=(9, 5))
    # Plot historical as solid black line
    hist_sorted = hist.sort_values("Year")
    plt.plot(hist_sorted["Year"], hist_sorted["annual_avg_CO2PerkWh"], label="historical", color="black", linewidth=2)

    # Plot each scenario
    for name in targets.keys():
        sc = proj_df[proj_df["scenario"] == name].sort_values("year")
        plt.plot(sc["year"], sc["CO2PerkWh"], label=name)

    plt.xlabel("Year")
    plt.ylabel("CO2 intensity (g CO2e/kWh)")
    plt.title("Electricity CO2 Intensity: Historical and Scenario Projection to 2040")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(proj_plot, dpi=300)
    plt.close()
    print(f"Saved CO2 projection plot to {proj_plot}")


if __name__ == "__main__":
    main()

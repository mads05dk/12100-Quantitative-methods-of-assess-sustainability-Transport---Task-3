"""
electricity_analysis/electricity_mix_analysis.py

"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def run(input_path: Path, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    # Read CSV (semicolon separated, comma as decimal mark)
    df = pd.read_csv(input_path, sep=";", decimal=",", low_memory=False)

    # Parse TimeDK as datetime and extract year
    df["TimeDK"] = pd.to_datetime(df.get("TimeDK"), errors="coerce")
    df["Year"] = df["TimeDK"].dt.year

    # Domestic generation columns (exclude exchange columns)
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

    # Convert numeric columns (coerce errors to NaN)
    numeric_cols = domestic_sources + ["CO2PerkWh"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan

    # Group by year
    grouped = df.groupby("Year")
    annual_avg_co2 = grouped["CO2PerkWh"].mean()
    annual_totals = grouped[domestic_sources].sum()
    annual_totals["total_generation"] = annual_totals.sum(axis=1)

    total_gen_nonzero = annual_totals["total_generation"].replace(0, np.nan)
    annual_shares = (annual_totals[domestic_sources].div(total_gen_nonzero, axis=0).fillna(0) * 100)

    # Assemble results
    result = pd.concat(
        [annual_avg_co2.rename("annual_avg_CO2PerkWh"), annual_totals.add_prefix("total_")], axis=1
    )
    share_columns = {col: f"{col}_share" for col in domestic_sources}
    result = pd.concat([result, annual_shares.rename(columns=share_columns)], axis=1)
    result = result.reset_index()

    # Write annual mix CSV
    annual_csv = output_dir / "annual_electricity_mix.csv"
    result.to_csv(annual_csv, index=False)
    print(f"Wrote {annual_csv}")

    # Plot CO2 intensity (historical)
    co2_plot = output_dir / "annual_co2_intensity.png"
    plt.figure(figsize=(8, 4.5))
    plt.plot(result["Year"], result["annual_avg_CO2PerkWh"], marker="o", linestyle="-")
    plt.xlabel("Year")
    plt.ylabel("Average CO2e (g CO2e/kWh)")
    plt.title("Annual Average CO2 Intensity")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(co2_plot, dpi=300)
    plt.close()
    print(f"Wrote {co2_plot}")

    # Stacked area of shares
    shares_plot = output_dir / "annual_electricity_mix_shares.png"
    shares_plot_df = result[["Year"] + [f"{s}_share" for s in domestic_sources]].sort_values("Year")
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
    print(f"Wrote {shares_plot}")

    # --- CO2 projection to 2040 (scenarios) ---
    proj_csv = output_dir / "electricity_co2_projection_2040.csv"
    proj_plot = output_dir / "electricity_co2_projection_2040.png"

    hist = result[["Year", "annual_avg_CO2PerkWh"]].dropna().copy()
    hist_years = hist["Year"].astype(int).values
    hist_values = hist["annual_avg_CO2PerkWh"].values
    if len(hist_years) == 0:
        print("No historical CO2 data available for projection.")
        return

    last_year = int(hist_years.max())
    last_value = float(hist.loc[hist["Year"] == last_year, "annual_avg_CO2PerkWh"].iloc[0])

    targets = {
        "slow_decarbonization": 40.3,
        "expected_pathway": 28.5,
        "fast_renewable": 15.0,
    }

    proj_rows = []
    for y, v in zip(hist_years, hist_values):
        proj_rows.append({"year": int(y), "scenario": "historical", "CO2PerkWh": float(v)})

    span = 2040 - last_year
    if span < 0:
        span = 0

    for name, target in targets.items():
        if span == 0:
            yrs = np.array([last_year])
            vals = np.array([last_value])
        else:
            yrs = np.arange(last_year, 2040 + 1)
            vals = np.linspace(last_value, float(target), num=span + 1)

        for y, v in zip(yrs, vals):
            proj_rows.append({"year": int(y), "scenario": name, "CO2PerkWh": float(v)})

    proj_df = pd.DataFrame(proj_rows)
    proj_df.to_csv(proj_csv, index=False)
    print(f"Wrote {proj_csv}")

    # Plot projections
    plt.figure(figsize=(9, 5))
    hist_sorted = hist.sort_values("Year")
    plt.plot(hist_sorted["Year"], hist_sorted["annual_avg_CO2PerkWh"], label="historical", color="black", linewidth=2)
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
    print(f"Wrote {proj_plot}")


def cli():
    p = argparse.ArgumentParser(description="Annual electricity mix analysis and CO2 projections")
    default_input = Path(__file__).resolve().parent.parent / "electricity_mix_raw.csv"
    p.add_argument("--input", type=Path, default=default_input, help="Path to electricity_mix_raw.csv")
    p.add_argument("--outdir", type=Path, default=Path(__file__).resolve().parent, help="Directory to write outputs")
    args = p.parse_args()
    run(args.input, args.outdir)


if __name__ == "__main__":
    cli()

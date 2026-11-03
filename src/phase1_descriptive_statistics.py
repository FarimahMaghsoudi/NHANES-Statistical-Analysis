"""Phase 1 NHANES 2021-2023: descriptive statistics and frequency tables.

Run from the repository root: python src/phase1_descriptive_statistics.py
Put original XPT files in data/raw (do not commit large raw files).
Dependencies: pandas, numpy, pyreadstat (or an equivalent SAS XPORT reader).
Outputs only aggregate statistics to outputs/.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data' / 'raw'
OUTPUT = ROOT / 'outputs'
OUTPUT.mkdir(parents=True, exist_ok=True)

files = {name: pd.read_sas(DATA / f'{name}_L.xpt', format='xport')
         for name in ['DEMO', 'BMX', 'SMQ', 'DIQ', 'BPXO']}

adults = files['DEMO'].loc[files['DEMO']['RIDAGEYR'] >= 20].copy()
for name in ['BMX', 'SMQ', 'DIQ', 'BPXO']:
    adults = adults.merge(files[name], on='SEQN', how='left', validate='one_to_one')

# Provisional response: average of available nonmissing oscillometric readings.
# This definition should be checked against the cycle's BPXO documentation.
readings = ['BPXOSY1', 'BPXOSY2', 'BPXOSY3']
adults['SBP_mean'] = adults[readings].mean(axis=1, skipna=True)

adults['Smoking_Status'] = np.select(
    [adults['SMQ020'].eq(2),
     adults['SMQ020'].eq(1) & adults['SMQ040'].eq(3),
     adults['SMQ020'].eq(1) & adults['SMQ040'].isin([1, 2])],
    ['Never', 'Former', 'Current'], default='Unknown')
adults['Diabetes_Status'] = np.select(
    [adults['DIQ010'].eq(1), adults['DIQ010'].eq(2)],
    ['Yes', 'No'], default='Unknown')

eligible = (
    adults['BMXBMI'].notna() & adults['SBP_mean'].notna()
    & adults['Smoking_Status'].ne('Unknown')
    & adults['Diabetes_Status'].ne('Unknown')
    & adults['WTMEC2YR'].gt(0)
    & adults['SDMVSTRA'].notna() & adults['SDMVPSU'].notna()
)
sample = adults.loc[eligible].copy()
assert len(sample) == 5588, f'Unexpected sample size: {len(sample)}; recheck data and rules'

continuous = {'RIDAGEYR': 'Age (years)',
              'BMXBMI': 'BMI (kg/m^2)',
              'SBP_mean': 'Systolic BP (mmHg)'}
rows = []
for col, label in continuous.items():
    x = sample[col].dropna()
    q1, q3 = x.quantile([0.25, 0.75])
    rows.append({'Variable': label, 'N': len(x), 'Mean': x.mean(),
                 'Median': x.median(), 'SD': x.std(ddof=1),
                 'Q1': q1, 'Q3': q3, 'IQR': q3-q1,
                 'Minimum': x.min(), 'Maximum': x.max()})
descriptives = pd.DataFrame(rows)
descriptives.to_csv(OUTPUT / 'phase1_continuous_summary.csv', index=False, float_format='%.4f')

frequencies = []
for variable, values in [('Smoking_Status', ['Never', 'Former', 'Current']),
                         ('Diabetes_Status', ['No', 'Yes']),
                         ('RIAGENDR', [1, 2])]:
    for category in values:
        count = int(sample[variable].eq(category).sum())
        frequencies.append({'Variable': variable, 'Category': category,
                            'N': count, 'Percent': count / len(sample) * 100})
pd.DataFrame(frequencies).to_csv(
    OUTPUT / 'phase1_frequency_tables.csv', index=False, float_format='%.4f')

groups = sample.groupby('Diabetes_Status')['SBP_mean'].agg(['count', 'mean', 'median', 'std'])
groups.to_csv(OUTPUT / 'phase1_sbp_by_diabetes.csv', float_format='%.4f')

# Weighted point estimate is not a design-based standard error or confidence interval.
weighted_sbp = np.average(sample['SBP_mean'], weights=sample['WTMEC2YR'])
print('Complete-case N:', len(sample))
print('\nQuantitative summary (unweighted):\n', descriptives.round(2).to_string(index=False))
print('\nCategorical frequency table (unweighted):')
print(pd.DataFrame(frequencies).round(2).to_string(index=False))
print('\nMean SBP by diabetes (unweighted):\n', groups.round(2))

# Descriptive statistics of SBP by smoking status
smoking_summary = (
    sample.groupby("Smoking_Status")["SBP_mean"]
    .agg(
        N="count",
        Mean="mean",
        Median="median",
        SD="std"
    )
    .reindex(["Never", "Former", "Current"])
)

# Save the results as a CSV file
smoking_summary.to_csv(
    OUTPUT / "phase1_sbp_by_smoking.csv",
    float_format="%.4f"
)

print(
    "\nSBP by smoking status (unweighted):\n",
    smoking_summary.round(2).to_string()
)

print(f'\nMEC-weighted mean SBP in the complete-case sample: {weighted_sbp:.2f} mmHg')
print('Caution: weighted mean above is a descriptive point estimate only; inference needs survey design.')
print('Saved aggregate tables under outputs/.')

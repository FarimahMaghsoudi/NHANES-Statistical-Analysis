"""NHANES 2021-2023 quality audit, phase 1.
Place script in src/ and XPT files in data/raw/; run from repository root.
The fallback also supports keeping all files together for an initial local run.
Requirements: pandas, numpy, pyreadstat (or pandas SAS support).
No individual participant records are written by this script.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT.parent / "data" / "raw" if (ROOT.parent / "data" / "raw").exists() else ROOT
files = ('DEMO', 'BMX', 'SMQ', 'DIQ', 'BPXO')
data = {k: pd.read_sas(DATA_DIR / f'{k}_L.xpt', format='xport') for k in files}
print('RAW FILE RECORDS AND DUPLICATE IDs')
for name, frame in data.items():
    print(f'{name}_L: {len(frame):,} rows; duplicate SEQN: {frame.SEQN.duplicated().sum():,}')

# A left join preserves all people in DEMO and permits transparent missing-data auditing.
adults = data['DEMO'].loc[data['DEMO'].RIDAGEYR >= 20].copy()
for name in ('BMX', 'SMQ', 'DIQ', 'BPXO'):
    adults = adults.merge(data[name], on='SEQN', how='left', validate='one_to_one')

# One or more nonmissing oscillometric systolic readings form the provisional SBP.
sbp_cols = ['BPXOSY1', 'BPXOSY2', 'BPXOSY3']
adults['SBP_mean'] = adults[sbp_cols].mean(axis=1, skipna=True)
# Check for invalid BMI values
print('\nBMI VALIDITY CHECK')

invalid_bmi = adults['BMXBMI'].notna() & (adults['BMXBMI'] <= 0)

print(f'Nonpositive BMI values: {invalid_bmi.sum():,}')
# Check for invalid systolic blood pressure readings
print('\nSYSTOLIC BLOOD PRESSURE VALIDITY CHECK')

invalid_sbp = adults[sbp_cols].notna() & adults[sbp_cols].le(0)

print(
    f'Nonpositive SBP readings: '
    f'{int(invalid_sbp.sum().sum()):,}'
)

print(
    f'Participants with nonpositive SBP readings: '
    f'{int(invalid_sbp.any(axis=1).sum()):,}'
)
# Check consistency between systolic and diastolic BP
print('\nSYSTOLIC-DIASTOLIC CONSISTENCY CHECK')

diastolic_cols = ['BPXODI1', 'BPXODI2', 'BPXODI3']

invalid_pairs = pd.DataFrame({
    f'Reading {i}':
        adults[sbp].notna()
        & adults[dbp].notna()
        & (adults[sbp] <= adults[dbp])
    for i, (sbp, dbp) in enumerate(
        zip(sbp_cols, diastolic_cols), start=1
    )
})

print(
    f'Inconsistent BP pairs: '
    f'{int(invalid_pairs.sum().sum()):,}'
)

print(
    f'Participants with inconsistent BP pairs: '
    f'{int(invalid_pairs.any(axis=1).sum()):,}'
)
adults['Smoking_Status'] = np.select(
    [adults.SMQ020.eq(2),
     adults.SMQ020.eq(1) & adults.SMQ040.eq(3),
     adults.SMQ020.eq(1) & adults.SMQ040.isin([1, 2])],
    ['never', 'former', 'current'], default='unknown')
adults['Diabetes_Status'] = np.select(
    [adults.DIQ010.eq(1), adults.DIQ010.eq(2)],
    ['yes', 'no'], default='unknown')

valid = {
    'BMI': adults.BMXBMI.notna(),
    'SBP': adults.SBP_mean.notna(),
    'Smoking': adults.Smoking_Status.ne('unknown'),
    'Diabetes': adults.Diabetes_Status.ne('unknown'),
}
print('\nALL ADULTS (N=7,809): missing/unknown marginally')
for name, mask in valid.items():
    print(f'{name}: {int((~mask).sum()):,} excluded/unknown; {int(mask.sum()):,} valid')
print('\nSEQUENTIAL ELIGIBILITY')
mask = pd.Series(True, index=adults.index)
print(f'Age >=20: {int(mask.sum()):,}')
for name, condition in valid.items():
    old = int(mask.sum())
    mask &= condition
    print(f'After {name}: {int(mask.sum()):,} (removed {old-int(mask.sum()):,})')

design_ok = adults.WTMEC2YR.gt(0) & adults.SDMVSTRA.notna() & adults.SDMVPSU.notna()
old = int(mask.sum())
mask &= design_ok
print(f'After positive MEC weights and design variables: {int(mask.sum()):,} (removed {old-int(mask.sum()):,})')

# Compare included and excluded adults
selection_comparison = pd.DataFrame({
    "Group": np.where(mask, "Included", "Excluded"),
    "Age": adults["RIDAGEYR"],
    "Female": adults["RIAGENDR"].eq(2).astype(float)
})

selection_summary = (
    selection_comparison
    .groupby("Group")
    .agg(
        N=("Age", "count"),
        Mean_Age=("Age", "mean"),
        Female_Percent=("Female", lambda x: x.mean() * 100)
    )
)

print("\nINCLUDED VS EXCLUDED ADULTS (UNWEIGHTED)")
print(selection_summary.round(2).to_string())

print('\nMEASUREMENT COUNTS IN COMPLETE CASES')
print(adults.loc[mask, sbp_cols].notna().sum(axis=1).value_counts().sort_index().to_string())
print('\nSMOKING CATEGORIES')
print(adults.loc[mask, 'Smoking_Status'].value_counts().to_string())
print('\nDIABETES CATEGORIES')
print(adults.loc[mask, 'Diabetes_Status'].value_counts().to_string())
print('\nBORDERLINE DIABETES AMONG ALL ADULTS:', int(adults.DIQ010.eq(3).sum()))

# Check the number of participants common to all five files.
common = data['DEMO'][['SEQN', 'RIDAGEYR']].copy()

for name in ('BMX', 'SMQ', 'DIQ', 'BPXO'):
    common = common.merge(
        data[name][['SEQN']],
        on='SEQN',
        how='inner',
        validate='one_to_one'
    )

print('\nINNER JOIN VALIDATION')
print(f'Participants in all five files: {len(common):,}')
print(
    f'Adults aged 20+ in all five files: '
    f'{(common["RIDAGEYR"] >= 20).sum():,}'
)

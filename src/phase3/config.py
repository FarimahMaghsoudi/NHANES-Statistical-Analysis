"""Shared configuration for Phase 3 statistical analyses."""

from pathlib import Path


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = PROJECT_ROOT / "figures"


# Analytical sample settings
MIN_AGE = 20
AGE_THRESHOLD = 50
HIGH_SBP_THRESHOLD = 130

EXPECTED_SAMPLE_SIZE = 5588


# Statistical settings
ALPHA = 0.05
CONFIDENCE_LEVEL = 1 - ALPHA


# Simulation settings
RANDOM_SEED = 42
N_REPLICATIONS = 5000
SAMPLE_SIZES = (10, 30, 100, 500)


# NHANES survey design
WEIGHT_COLUMN = "WTMEC2YR"
STRATA_COLUMN = "SDMVSTRA"
PSU_COLUMN = "SDMVPSU"

EXPECTED_DESIGN_DF = 15

# Bootstrap configuration

BOOTSTRAP_REPLICATIONS = 5000

BOOTSTRAP_SEED = 42


def create_output_directories():
    """Create directories required for analysis outputs."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
"""
preprocessing.py — Text cleaning and combined_text creation for topic modelling pipeline.
"""

import re
import pandas as pd
from typing import Optional


def clean_text(text: str) -> str:
    """
    Clean a single text string:
    - Lowercase
    - Remove extra whitespace
    - Preserve domain-specific terms (e.g., keep hyphens in multi-word terms, acronyms)
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    # Preserve hyphenated domain terms and slashes common in science (e.g., "covid-19", "RNA/DNA")
    text = re.sub(r"[^\w\s\-/]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_and_preprocess(filepath: str) -> pd.DataFrame:
    """
    Load a Scopus-format CSV and return a cleaned DataFrame with:
    - 'combined_text': cleaned Title + Abstract
    - 'Title', 'Abstract', 'DOI' columns preserved (DOI auto-generated if missing)

    Raises ValueError if required columns are missing or if resulting dataset is too small.
    """
    df = pd.read_csv(filepath)

    # Normalize column names
    df.columns = [c.strip() for c in df.columns]

    # Check required columns
    required = {"Title", "Abstract"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")

    # Drop rows where Title is missing
    df = df.dropna(subset=["Title"]).copy()
    df["Abstract"] = df["Abstract"].fillna("")

    # If DOI column doesn't exist, create one using index
    if "DOI" not in df.columns:
        df["DOI"] = df.index.astype(str)
        print("[Preprocessing] DOI column not found in CSV. Using row index as identifier.")

    # Create combined_text
    df["combined_text"] = df["Title"].apply(clean_text) + " " + df["Abstract"].apply(clean_text)
    df["combined_text"] = df["combined_text"].str.strip()

    # Remove rows with empty combined_text
    df = df[df["combined_text"].str.len() > 10].reset_index(drop=True)

    if len(df) < 50:
        raise ValueError(
            f"Dataset too small after preprocessing: {len(df)} papers. Need at least 50."
        )

    print(f"[Preprocessing] Loaded {len(df)} papers after cleaning.")
    return df[["DOI", "Title", "Abstract", "combined_text"]]

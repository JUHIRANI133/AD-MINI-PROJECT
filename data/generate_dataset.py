"""
generate_dataset.py  —  Synthetic Placement Data Generator
Run: python data/generate_dataset.py
Generates 1,000 student records and saves to data/placement_data.csv
"""
import pandas as pd
import numpy as np

np.random.seed(42)
N = 1000

cgpa           = np.round(np.random.uniform(4.0, 10.0, N), 2)
aptitude_score = np.random.randint(30, 101, N)
communication  = np.random.randint(1, 11, N)
programming    = np.random.randint(1, 11, N)
projects       = np.random.randint(0, 16, N)
internships    = np.random.choice([0, 1, 2], N, p=[0.45, 0.35, 0.20])

score = (
    (cgpa / 10.0)                    * 0.30 +
    (aptitude_score / 100)           * 0.25 +
    (communication / 10)             * 0.15 +
    (programming / 10)               * 0.20 +
    np.clip(projects / 10, 0, 1)     * 0.05 +
    np.clip(internships / 2, 0, 1)   * 0.05
) + np.random.normal(0, 0.05, N)

placed = (score >= 0.58).astype(int)

df = pd.DataFrame({
    "cgpa": cgpa, "aptitude_score": aptitude_score,
    "communication": communication, "programming": programming,
    "projects": projects, "internships": internships, "placed": placed,
})
df.to_csv("data/placement_data.csv", index=False)
print(f"✅ Saved {len(df)} records  |  Placement rate: {placed.mean()*100:.1f}%")

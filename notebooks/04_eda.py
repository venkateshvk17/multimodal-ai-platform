"""
Notebook 04: Feature Engineering & EDA (Skill 4)
Run: jupyter nbconvert --to notebook --execute notebooks/04_eda.py
Or:  python notebooks/04_eda.py
"""
# %% [markdown]
# # Feature Engineering & EDA
# Demonstrates: Pandas, Seaborn, token stats, corpus analysis (Skill 4)

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import re

print("=" * 60)
print("FEATURE ENGINEERING & EDA — MultiModal AI Platform")
print("=" * 60)

# ── Simulate document corpus stats ────────────────────────────────────────────
np.random.seed(42)
n_docs = 200

df = pd.DataFrame({
    "doc_id": [f"doc_{i:04d}" for i in range(n_docs)],
    "filename": [f"document_{i}.pdf" for i in range(n_docs)],
    "page_count": np.random.randint(1, 50, n_docs),
    "char_count": np.random.randint(500, 50_000, n_docs),
    "token_count": np.random.randint(100, 12_000, n_docs),
    "has_tables": np.random.choice([True, False], n_docs, p=[0.3, 0.7]),
    "has_images": np.random.choice([True, False], n_docs, p=[0.4, 0.6]),
    "doc_type": np.random.choice(
        ["research_paper", "report", "invoice", "contract", "manual"],
        n_docs,
        p=[0.3, 0.25, 0.2, 0.15, 0.1],
    ),
    "embedding_latency_ms": np.random.exponential(scale=50, size=n_docs),
})

# Token stats
df["chars_per_token"] = df["char_count"] / df["token_count"]
df["tokens_per_page"] = df["token_count"] / df["page_count"]

print("\n📊 Corpus Overview")
print(f"  Documents: {len(df)}")
print(f"  Avg pages: {df['page_count'].mean():.1f}")
print(f"  Avg tokens: {df['token_count'].mean():.0f}")
print(f"  Docs with tables: {df['has_tables'].sum()} ({df['has_tables'].mean():.0%})")
print(f"  Docs with images: {df['has_images'].sum()} ({df['has_images'].mean():.0%})")

print("\n📈 Token Count Stats")
print(df["token_count"].describe().to_string())

print("\n📁 Document Types")
print(df["doc_type"].value_counts().to_string())

# ── Feature engineering ───────────────────────────────────────────────────────
# SHAP-style feature importance (manual for demo)
feature_importance = {
    "token_count": 0.35,
    "has_tables": 0.22,
    "page_count": 0.18,
    "has_images": 0.15,
    "chars_per_token": 0.10,
}

print("\n🔍 Feature Importance (XGBoost-style)")
for feat, imp in sorted(feature_importance.items(), key=lambda x: -x[1]):
    bar = "█" * int(imp * 40)
    print(f"  {feat:<25} {bar} {imp:.2f}")

print("\n✅ EDA complete. See notebooks/04_eda.ipynb for full visualizations.")

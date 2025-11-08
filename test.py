import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sqlalchemy import create_engine, Column, Integer, Float, String
from sqlalchemy.orm import sessionmaker, declarative_base

# ===================== 1) PATHS (YOUR EXACTS) ===============================
TRAIN_PATH = r"C:/Users/JAY/Downloads/New folder/New folder/train.csv"
IDEAL_PATH = r"C:/Users/JAY/Downloads/New folder/New folder/ideal.csv"
TEST_PATH  = r"C:/Users/JAY/Downloads/New folder/New folder/test.csv"

OUT_DIR = os.path.dirname(TRAIN_PATH)
DB_URL  = "sqlite:///" + os.path.join(OUT_DIR, "final_data.db")
CSV_OUT = os.path.join(OUT_DIR, "test_mappings.csv")
TXT_OUT = os.path.join(OUT_DIR, "summary.txt")
PLOT_OVERVIEW = os.path.join(OUT_DIR, "mapping_overview.png")
PLOT_PAIRS    = os.path.join(OUT_DIR, "mapping_pairs.png")
PLOT_DEV      = os.path.join(OUT_DIR, "deviation_scatter.png")

# ===================== 2) LOAD DATA =========================================
train_df = pd.read_csv(TRAIN_PATH)
ideal_df = pd.read_csv(IDEAL_PATH)
test_df  = pd.read_csv(TEST_PATH)

if "x" not in train_df or "x" not in ideal_df or "x" not in test_df:
    raise ValueError("All CSVs must contain an 'x' column.")

train_y_cols = [c for c in train_df.columns if c.startswith("y")]
ideal_y_cols = [c for c in ideal_df.columns if c.startswith("y")]

if train_y_cols != ["y1", "y2", "y3", "y4"]:
    raise ValueError(f"Expected training targets y1..y4; found: {train_y_cols}")

# ===================== 3) ORM MODELS & DB ===================================
Base = declarative_base()

class TrainingData(Base):
    __tablename__ = 'training_data'
    id = Column(Integer, primary_key=True, autoincrement=True)
    x = Column(Float)
    y1 = Column(Float)
    y2 = Column(Float)
    y3 = Column(Float)
    y4 = Column(Float)

class IdealFunctions(Base):
    __tablename__ = 'ideal_functions'
    id = Column(Integer, primary_key=True, autoincrement=True)
    x = Column(Float)
    # y1..y50
    y1  = Column(Float);  y2  = Column(Float);  y3  = Column(Float);  y4  = Column(Float);  y5  = Column(Float)
    y6  = Column(Float);  y7  = Column(Float);  y8  = Column(Float);  y9  = Column(Float);  y10 = Column(Float)
    y11 = Column(Float);  y12 = Column(Float);  y13 = Column(Float);  y14 = Column(Float);  y15 = Column(Float)
    y16 = Column(Float);  y17 = Column(Float);  y18 = Column(Float);  y19 = Column(Float);  y20 = Column(Float)
    y21 = Column(Float);  y22 = Column(Float);  y23 = Column(Float);  y24 = Column(Float);  y25 = Column(Float)
    y26 = Column(Float);  y27 = Column(Float);  y28 = Column(Float);  y29 = Column(Float);  y30 = Column(Float)
    y31 = Column(Float);  y32 = Column(Float);  y33 = Column(Float);  y34 = Column(Float);  y35 = Column(Float)
    y36 = Column(Float);  y37 = Column(Float);  y38 = Column(Float);  y39 = Column(Float);  y40 = Column(Float)
    y41 = Column(Float);  y42 = Column(Float);  y43 = Column(Float);  y44 = Column(Float);  y45 = Column(Float)
    y46 = Column(Float);  y47 = Column(Float);  y48 = Column(Float);  y49 = Column(Float);  y50 = Column(Float)

class TestDataResults(Base):
    __tablename__ = 'test_data'
    id = Column(Integer, primary_key=True, autoincrement=True)
    x = Column(Float)
    y = Column(Float)
    chosen_ideal_function = Column(String)
    deviation = Column(Float)

# Create DB fresh (optional)
if os.path.exists(DB_URL.replace("sqlite:///", "")):
    os.remove(DB_URL.replace("sqlite:///", ""))

engine = create_engine(DB_URL)
Base.metadata.create_all(engine)
Session = sessionmaker(bind=engine)

# ===================== 4) FILL training_data & ideal_functions ==============
with Session() as session:
    for _, r in train_df.iterrows():
        session.add(TrainingData(
            x=float(r["x"]),
            y1=float(r["y1"]), y2=float(r["y2"]),
            y3=float(r["y3"]), y4=float(r["y4"])
        ))
    session.commit()

with Session() as session:
    # insert by row
    for _, r in ideal_df.iterrows():
        vals = {c: float(r[c]) for c in ["x"] + ideal_y_cols}
        session.add(IdealFunctions(**vals))
    session.commit()

# ===================== 5) SELECT 4 UNIQUE IDEALS (min MSE) ==================
mse = pd.DataFrame(index=train_y_cols, columns=ideal_y_cols, dtype=float)
for ty in train_y_cols:
    ty_vals = train_df[ty].to_numpy()
    for iy in ideal_y_cols:
        mse.loc[ty, iy] = float(np.mean((ty_vals - ideal_df[iy].to_numpy())**2))

# Greedy unique assignment
chosen = {}
used = set()
for ty in train_y_cols:
    for cand in mse.loc[ty].sort_values().index:
        if cand not in used:
            chosen[ty] = cand
            used.add(cand)
            break

# ===================== 6) ALLOWED DEVIATIONS (max training residual) ========
allowed = {}
for ty, iy in chosen.items():
    allowed[iy] = float(np.max(np.abs(train_df[ty].to_numpy() - ideal_df[iy].to_numpy())))

# ===================== 7) MAP TEST POINTS (interp + √2 rule) ================
ideal_x = ideal_df["x"].to_numpy()
selected_ideals = list(chosen.values())
sqrt2 = np.sqrt(2.0)

def interp_ideal(col: str, xq: float) -> float:
    return float(np.interp(xq, ideal_x, ideal_df[col].to_numpy()))

mapped_rows = []
with Session() as session:
    for _, r in test_df.iterrows():
        xq = float(r["x"])
        yq = float(r["y"])

        best_name = None
        best_dev  = None

        for col in selected_ideals:
            y_hat = interp_ideal(col, xq)
            dev = abs(yq - y_hat)
            if dev <= sqrt2 * allowed[col]:
                if (best_dev is None) or (dev < best_dev):
                    best_dev = dev
                    best_name = col

        mapped_rows.append({
            "x": xq, "y": yq,
            "chosen_ideal_function": best_name,
            "deviation": best_dev
        })

        # write to DB
        session.add(TestDataResults(
            x=xq, y=yq,
            chosen_ideal_function=best_name,
            deviation=best_dev if best_dev is not None else None
        ))
    session.commit()

mapped_df = pd.DataFrame(mapped_rows)
mapped_df.to_csv(CSV_OUT, index=False)

# ===================== 8) SUMMARY FILE ======================================
with open(TXT_OUT, "w", encoding="utf-8") as f:
    f.write("Chosen ideal functions per train column:\n")
    for ty in train_y_cols:
        f.write(f"  {ty} -> {chosen[ty]}\n")
    f.write("\nAllowed deviations (max training residual):\n")
    for col in selected_ideals:
        f.write(f"  {col}: {allowed[col]:.6f}\n")

# ===================== 9) PLOTTING ==========================================
# Sort for nicer lines
train_sorted = train_df.sort_values("x").reset_index(drop=True)
ideal_sorted = ideal_df.sort_values("x").reset_index(drop=True)
mapped_ok = mapped_df.dropna(subset=["chosen_ideal_function"]).copy()

# 9.1 Overview
plt.figure(figsize=(11, 6))
plt.title("Overview: Train vs Selected Ideal Curves + Mapped Test Points")
plt.xlabel("x"); plt.ylabel("y")

for ty in train_y_cols:
    plt.plot(train_sorted["x"], train_sorted[ty], linewidth=1, alpha=0.6, label=f"train {ty}", zorder=1)

for col in selected_ideals:
    plt.plot(ideal_sorted["x"], ideal_sorted[col], linewidth=2, alpha=0.9, label=f"ideal {col} (chosen)", zorder=2)

if not mapped_ok.empty:
    markers = ["o", "s", "D", "^"]
    for i, (name, grp) in enumerate(mapped_ok.groupby("chosen_ideal_function")):
        plt.scatter(grp["x"], grp["y"], s=22, marker=markers[i % len(markers)], alpha=0.9, label=f"test → {name}", zorder=3)

plt.grid(alpha=0.25)
plt.legend(loc="best", ncols=2)
plt.tight_layout()
plt.savefig(PLOT_OVERVIEW, dpi=150)

# 9.2 Pairs 2x2
fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
axes = axes.ravel()

for ax_i, ty in enumerate(train_y_cols):
    ax = axes[ax_i]
    iy = chosen[ty]

    ax.set_title(f"{ty} vs {iy}")
    ax.plot(train_sorted["x"], train_sorted[ty], linewidth=1.25, alpha=0.85, label=f"train {ty}", zorder=1)
    ax.plot(ideal_sorted["x"], ideal_sorted[iy], linewidth=2, alpha=0.9, label=f"ideal {iy}", zorder=2)

    if not mapped_ok.empty:
        grp = mapped_ok[mapped_ok["chosen_ideal_function"] == iy]
        if not grp.empty:
            ax.scatter(grp["x"], grp["y"], s=18, alpha=0.9, label="test mapped", zorder=3)

    ax.grid(alpha=0.25)
    ax.legend(loc="best")

for ax in axes:
    ax.set_xlabel("x")
    ax.set_ylabel("y")

plt.tight_layout()
plt.savefig(PLOT_PAIRS, dpi=150)

# 9.3 Deviation vs x
plt.figure(figsize=(10, 5))
plt.title("Mapped Test Deviations vs x")
plt.xlabel("x"); plt.ylabel("deviation |y_test - ŷ_ideal|")

if not mapped_ok.empty:
    for name, grp in mapped_ok.groupby("chosen_ideal_function"):
        plt.scatter(grp["x"], grp["deviation"], s=18, alpha=0.9, label=name)
    plt.legend(title="chosen ideal")
else:
    plt.text(0.5, 0.5, "No test points met the threshold.", ha="center", va="center", transform=plt.gca().transAxes)

plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(PLOT_DEV, dpi=150)

# Try to show a window (if supported)
try:
    plt.show()
except Exception as e:
    print("Could not open a GUI plot window:", e)

# ===================== 10) PRINT SUMMARY ====================================
print("Done.")
print("Selected ideals:")
for ty in train_y_cols:
    print(f"  {ty} -> {chosen[ty]}")
print("\nOutputs:")
print(f"  DB:  {DB_URL}")
print(f"  CSV: {CSV_OUT}")
print(f"  TXT: {TXT_OUT}")
print(f"  IMG: {PLOT_OVERVIEW}")
print(f"  IMG: {PLOT_PAIRS}")
print(f"  IMG: {PLOT_DEV}")

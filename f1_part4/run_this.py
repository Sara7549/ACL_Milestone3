import pandas as pd, prediction as P
ft = pd.read_csv(P._find_model_dir() + "/feature_table.csv.gz")
cols = ["drv_n_prior", "drv_career_starts_prior", "tmlin_n_prior"]
print(ft[cols].describe().round(1))
print("equal share:", round((ft.drv_n_prior == ft.drv_career_starts_prior).mean(), 3))
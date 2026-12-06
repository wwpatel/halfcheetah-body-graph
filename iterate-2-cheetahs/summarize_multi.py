"""Average return on new cheetahs, split by how unlike training they are."""
import pandas as pd
df = pd.read_csv("test_results.csv").drop_duplicates(["model", "seed", "test_cheetah"], keep="last")
df["how_different"] = pd.qcut(df["distance_from_training"], 3, labels=["similar", "medium", "very different"])
t = df.groupby(["model", "how_different"], observed=True)["return"].mean().unstack().round(0)
t["overall"] = df.groupby("model")["return"].mean().round(0)
t["seeds"] = df.groupby("model")["seed"].nunique()
print(t)

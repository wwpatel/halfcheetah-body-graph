"""Average results.csv across seeds for each of the 4 variants."""
import pandas as pd
df = pd.read_csv("results.csv")
g = df.groupby(["model", "contact"])["mean_return"]
out = pd.DataFrame({"seeds": g.count(), "avg_return": g.mean().round(0), "spread_across_seeds": g.std().round(0)})
print(out)

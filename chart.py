import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/kawaguchiko_daily.csv", parse_dates=["time"])
share = (df["cloud_cover_mean"] < 30).groupby(df["time"].dt.month).mean()

ax = share.plot.bar(color="#3b6ea5", figsize=(7, 3.5))
ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], rotation=0)
ax.set(title="Clear days at Lake Kawaguchiko, 2016–2025",
       xlabel="", ylabel="share of clear days")
plt.tight_layout()
plt.savefig("docs/clear_by_month.png", dpi=150)

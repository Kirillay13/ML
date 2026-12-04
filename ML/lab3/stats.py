import pandas as pd, numpy as np
df=pd.read_excel("Concrete_Data.xls")
df.columns=["cement","slag","fly_ash","water","superplasticizer","coarse_agg","fine_agg","age","strength"]
d=df.describe().T
for i,row in d.iterrows():
    print(i, "count",int(row["count"]),"mean",round(row["mean"],2),"std",round(row["std"],2),"min",round(row["min"],2),"25",round(row["25%"],2),"50",round(row["50%"],2),"75",round(row["75%"],2),"max",round(row["max"],2))
print("corr")
print(df.corr()["strength"].round(3))
print("age unique", sorted(df.age.unique())[:20], "n", df.age.nunique())

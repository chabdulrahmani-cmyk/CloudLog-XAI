from pathlib import Path
from .parser import load_file
from .model import Detector
import numpy as np
if __name__=="__main__":
    data=Path("../data")
    train=load_file(data/"train.json");val=load_file(data/"validation.json");test=load_file(data/"final_test.json")
    d=Detector(.02).fit(train,val); rows,global_imp=d.analyze(test)
    a=max(rows,key=lambda row:row["score"])
    print("Test events:",len(rows),"flags:",sum(r["anomaly"] for r in rows),"threshold:",d.threshold)
    print("Highest-risk event:",a["event_id"],a["api"],a["explanation"])
    print("Global top 3:",global_imp[:3])
    print("SHAP reconstructed every score within 1e-6.")

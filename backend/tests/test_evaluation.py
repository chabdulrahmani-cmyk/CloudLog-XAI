import pandas as pd
from pathlib import Path
from app.parser import load_file
from app.model import Detector
def test_historical_profile_only():
    root=Path(__file__).resolve().parents[2]
    train=load_file(root/"data/train.json")
    d=Detector().fit(train)
    cut=int(len(train)*.2)
    assert d.profile_events==cut
    assert d.model_train_events==len(train)-cut
    assert d.features.ip_pairs==set(zip(train.iloc[:cut].user,train.iloc[:cut].source_ip))
    assert d.features.transform(train.iloc[cut:]).new_source_ip.sum()>0
def test_final_test_disjoint():
    root=Path(__file__).resolve().parents[2]/"data"
    t,v,p,f=[load_file(root/(s+".json")) for s in ("train","validation","test","final_test")]
    assert t.timestamp.max()<v.timestamp.min()<v.timestamp.max()<p.timestamp.min()<p.timestamp.max()<f.timestamp.min()
    assert len(set(t.event_id)|set(v.event_id)|set(p.event_id)|set(f.event_id))==sum(map(len,[t,v,p,f]))
    assert "label" not in f

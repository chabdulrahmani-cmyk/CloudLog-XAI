import numpy as np
import pandas as pd
from pipeline_v2.run import split, extract, events, intervals, calibrate, evaluate

def test_disjoint_and_stratified():
    y=np.array([0]*900+[1]*100)
    a,b,c=split(y)
    assert len(a)==700 and len(b)==150 and len(c)==150
    assert not (set(a)&set(b) or set(a)&set(c) or set(b)&set(c))
    assert y[a].sum()==70 and y[b].sum()==15 and y[c].sum()==15

def test_features_ignore_type_and_label():
    d=pd.DataFrame({"Features":["[E1,E2,E2]","[E2,E1]"],"TimeInterval":["[0,1,2]","[0,3]"],"Latency":[5,6],"Label":["Success","Fail"],"Type":[None,21]})
    X,n=extract(d,["E1","E2"])
    d["Type"]=[99,None];d["Label"]=["Fail","Success"]
    Z,_=extract(d,["E1","E2"])
    np.testing.assert_array_equal(X,Z)
    assert X[0,n.index("count_E2")]==2

def test_metrics():
    y=np.array([0,0,1,1]);s=np.array([.1,.2,.8,.9])
    m=evaluate(y,s,.5)
    assert m["tp"]==2 and m["fp"]==0 and m["f1_anomaly"]==1
    assert calibrate(np.array([0,1,2,3]),.25)==3


def test_pilot_never_in_final_validation_or_test():
    y=np.zeros(100000,dtype=int);y[::20]=1
    a,b,c=split(y,50000)
    old=set(np.concatenate((a,b,c)))
    tr,va,te=split(y,reserve_pilot=True)
    assert old.issubset(set(tr))
    assert not(old & set(va) or old & set(te))
    assert len(tr)==70000 and len(va)==15000 and len(te)==15000

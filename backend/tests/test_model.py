import json
import numpy as np
from app.parser import CloudTrailParser
from app.model import Detector
def test_sign_and_reconstruction():
    rows=[{"eventID":str(i),"eventTime":f"2025-01-{i//24+1:02d}T{i%24:02d}:00:00Z","eventName":"GetObject" if i%5 else "ListBuckets","user":"user","sourceIPAddress":"192.0.2.1"} for i in range(120)]
    p=CloudTrailParser(); train=p.parse(json.dumps(rows).encode(),"x.json")
    d=Detector(.05).fit(train)
    x=d.features.transform(train); values,risk=d.explain(x)
    assert np.allclose(np.exp2(risk/d.c),d.score(x))
    assert np.corrcoef(risk,d.score(x))[0,1]>.99
    data,imp=d.analyze(train.iloc[:2])
    assert abs(data[0]["risk"]-data[0]["base_risk"]-sum(c["shap"] for c in data[0]["contributions"]))<1e-6

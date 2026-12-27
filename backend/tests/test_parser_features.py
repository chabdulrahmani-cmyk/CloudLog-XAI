import json,gzip
import numpy as np
import pytest
from app.parser import CloudTrailParser
from app.features import FeatureEngineer,FEATURES
def payload():
    return [{"eventID":str(i),"eventTime":f"2025-01-01T12:00:0{i}Z","eventName":"ConsoleLogin","sourceIPAddress":"192.0.2.1","userIdentity":{"userName":"demo"},"errorCode":"Denied" if i==2 else "", "label":"attack"} for i in range(3)]
def test_formats_and_no_label():
    p=CloudTrailParser(); data=json.dumps({"Records":payload()}).encode()
    a=p.parse(data,"x.json"); b=p.parse(gzip.compress(data),"x.json.gz")
    assert a.equals(b) and "label" not in a and a.failed_login.tolist()==[0,0,1]
    c=p.parse(a.to_csv(index=False).encode(),"x.csv")
    assert a.equals(c)
def test_features_past_only():
    p=CloudTrailParser(); a=p.parse(json.dumps(payload()).encode(),"x.json")
    f=FeatureEngineer().fit(a.iloc[:1]); x=f.transform(a)
    assert list(x)==FEATURES and x.failed_logins_5m.tolist()==[0,0,1]
    assert x.requests_per_user_5m.tolist()==[1,2,3]
    assert np.array_equal(x.iloc[:2].values,f.transform(a.iloc[:2]).values)
def test_bad():
    with pytest.raises(ValueError): CloudTrailParser().parse(b'[{"eventName":"X"}]',"x.json")
    with pytest.raises(ValueError): CloudTrailParser().parse(b'[]',"x.json")

"""Deterministic synthetic CloudTrail-like records. Labels are separate and never parsed."""
import json, gzip, random
from datetime import datetime,timedelta,timezone
from pathlib import Path
import pandas as pd
from .parser import load_file
USERS=[f"analyst-{i:02d}" for i in range(16)]
APIS=[("DescribeInstances","ec2.amazonaws.com"),("ListBuckets","s3.amazonaws.com"),("GetObject","s3.amazonaws.com"),("ConsoleLogin","signin.amazonaws.com"),("ListRoles","iam.amazonaws.com"),("DescribeLogGroups","logs.amazonaws.com"),("AttachUserPolicy","iam.amazonaws.com")]
def generate(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    rng=random.Random(42);seq=0
    def event(t,u,api,service,ip=None,err=""):
        nonlocal seq
        seq+=1
        return {"eventID":f"syn-{seq:08d}","eventTime":t.isoformat(),"userIdentity":{"type":"IAMUser","userName":u},"eventName":api,"eventSource":service,"sourceIPAddress":ip or f"192.0.2.{USERS.index(u)+1}","awsRegion":"us-east-1","readOnly":api.startswith(("Get","Describe","List")),**({"errorCode":err} if err else {}),**({"responseElements":{"ConsoleLogin":"Failure" if err else "Success"}} if api=="ConsoleLogin" else {})}
    for split,day,days in [("train",1,14),("validation",15,4),("test",19,5),("final_test",24,5)]:
        if split=="final_test": rng=random.Random(73)
        rows=[]; labels=[]
        def add(r,attack="normal"):
            rows.append(r);labels.append({"event_id":r["eventID"],"label":int(attack!="normal"),"scenario":attack})
        for d in range(day,day+days):
            start=datetime(2025,1,d,tzinfo=timezone.utc)
            for u in USERS:
                for _ in range(rng.randint(35,65)):
                    t=start+timedelta(seconds=rng.randrange(7*3600,20*3600))
                    api,svc=rng.choices(APIS,weights=[24,15,20,10,12,18,1])[0]
                    ip=f"192.0.2.{USERS.index(u)+1}" if rng.random()>.025 else f"198.51.100.{rng.randint(1,30)}"
                    add(event(t,u,api,svc,ip,"AccessDenied" if rng.random()<.015 else ""))
            if split in {"test","final_test"}:
                for typ,n,hh in [("brute_force",12,13),("privilege_escalation",5,11),("unusual_hour",8,2),("data_exfiltration",25,15)]:
                    u=rng.choice(USERS);t=start+timedelta(hours=hh,minutes=rng.randrange(40))
                    for j in range(n):
                        api,svc,err={"brute_force":("ConsoleLogin","signin.amazonaws.com","FailedAuthentication"),"privilege_escalation":("AttachRolePolicy","iam.amazonaws.com",""),"unusual_hour":("DescribeInstances","ec2.amazonaws.com",""),"data_exfiltration":("GetObject","s3.amazonaws.com","")}[typ]
                        add(event(t+timedelta(seconds=j*4),u,api,svc,f"203.0.113.{d}",err),typ)
        path=root/f"{split}.json"; path.write_text(json.dumps({"Records":rows}),encoding="utf-8")
        pd.DataFrame(labels).to_csv(root/f"{split}_labels.csv",index=False)
        if split in {"test","final_test"}:
            (root/"sample.json.gz").write_bytes(gzip.compress(path.read_bytes()))
            load_file(path).to_csv(root/"sample.csv",index=False)
        print(split,len(rows),sum(r["label"] for r in labels))
if __name__=="__main__":
    import sys
    generate(sys.argv[1] if len(sys.argv)>1 else "data")

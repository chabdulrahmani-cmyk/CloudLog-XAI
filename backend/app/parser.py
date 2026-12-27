"""Strict normalized CloudTrail ingestion; adapters implement parse()."""
import csv, gzip, io, json, hashlib
from pathlib import Path
import pandas as pd

MAX_BYTES = 60 * 1024 * 1024
MAX_ROWS = 100000
COLUMNS = ["event_id","timestamp","user","source_ip","api","service","region","error","failed_login","privilege_change","read_only"]
PRIVILEGE = {"AttachUserPolicy","AttachRolePolicy","PutUserPolicy","PutRolePolicy","CreateAccessKey","UpdateAssumeRolePolicy","AddUserToGroup","CreatePolicyVersion","SetDefaultPolicyVersion"}
def string(value, default="unknown"):
    return str(value)[:512] if value not in (None, "") else default
def normalize(record, i):
    if not isinstance(record, dict): raise ValueError(f"Record {i+1} is not an object")
    identity = record.get("userIdentity") or {}
    if not isinstance(identity, dict): identity = {}
    name = record.get("eventName") or record.get("api")
    timestamp = record.get("eventTime") or record.get("timestamp")
    if not name or not timestamp: raise ValueError(f"Record {i+1}: eventName/api and eventTime/timestamp required")
    if not isinstance(name,str): raise ValueError(f"Record {i+1}: invalid API name")
    stamp = pd.to_datetime(timestamp, utc=True, errors="coerce")
    if pd.isna(stamp): raise ValueError(f"Record {i+1}: invalid timestamp")
    user = record.get("user") or identity.get("arn") or identity.get("principalId") or identity.get("userName")
    error = record.get("errorCode") or record.get("error") or ""
    response = record.get("responseElements") or {}
    login_failed = name == "ConsoleLogin" and (bool(error) or isinstance(response,dict) and response.get("ConsoleLogin") == "Failure")
    if name == "ConsoleLogin" and str(record.get("failed_login","")).lower() in {"true","1"}: login_failed = True
    raw_id = record.get("eventID") or record.get("event_id")
    event_id = string(raw_id, f"generated-{i:07d}")
    ro = record.get("readOnly",record.get("read_only",False))
    return dict(zip(COLUMNS,[event_id,stamp,string(user),string(record.get("sourceIPAddress") or record.get("source_ip")),name[:512],string(record.get("eventSource") or record.get("service")),string(record.get("awsRegion") or record.get("region")),string(error,""),int(login_failed),int(name in PRIVILEGE),int(str(ro).lower() in {"true","1"})]))
class CloudTrailParser:
    def parse(self, payload: bytes, filename: str):
        if not payload or len(payload)>MAX_BYTES: raise ValueError("Empty file or file exceeds 60 MiB")
        name=filename.lower()
        if name.endswith(".json.gz"):
            with gzip.GzipFile(fileobj=io.BytesIO(payload)) as stream: payload=stream.read(MAX_BYTES+1)
            if len(payload)>MAX_BYTES: raise ValueError("Uncompressed file exceeds 60 MiB")
            name=name[:-3]
        text=payload.decode("utf-8-sig")
        if name.endswith(".csv"):
            records=list(csv.DictReader(io.StringIO(text)))
        elif name.endswith(".json"):
            obj=json.loads(text)
            records=obj.get("Records",[obj]) if isinstance(obj,dict) else obj
        else: raise ValueError("Supported formats: .json, .json.gz and .csv")
        if not isinstance(records,list) or not 1<=len(records)<=MAX_ROWS: raise ValueError("Expected 1–100,000 log events")
        frame=pd.DataFrame([normalize(r,i) for i,r in enumerate(records)],columns=COLUMNS)
        if frame.event_id.duplicated().any(): raise ValueError("Duplicate event IDs; deduplicate before upload")
        return frame.sort_values(["timestamp","event_id"],kind="stable").reset_index(drop=True)
PARSERS={"aws":CloudTrailParser()}
def load_file(path):
    path=Path(path);return PARSERS["aws"].parse(path.read_bytes(),path.name)

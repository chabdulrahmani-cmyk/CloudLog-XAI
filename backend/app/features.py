"""Leakage-free profiles fit only on the reference warm-up; windows use past/current events."""
from collections import defaultdict, deque
import numpy as np
import pandas as pd
FEATURES=["hour_sin","hour_cos","error","error_rate_5m","requests_per_user_5m","new_source_ip","rare_api","failed_login","failed_logins_5m","privilege_change","read_only","seconds_since_prior","data_reads_5m","unusual_hour"]
READ_APIS={"GetObject","GetSecretValue","GetParameter","DownloadDBLogFilePortion"}
class FeatureEngineer:
    def fit(self, events):
        if events.empty: raise ValueError("Empty reference")
        self.ip_pairs=set(zip(events.user,events.source_ip))
        self.freq=events.api.value_counts(normalize=True).to_dict()
        self.hours=events.assign(hour=events.timestamp.dt.hour).groupby("user").hour.agg(set).to_dict()
        return self
    def transform(self, events):
        histories=defaultdict(deque); last={}; result=[]; stats=defaultdict(lambda:[0,0,0])
        for r in events.itertuples(index=False):
            t=r.timestamp.timestamp(); q=histories[r.user]; sums=stats[r.user]
            while q and q[0][0]<t-300:
                _,e,f,d=q.popleft();sums[0]-=e;sums[1]-=f;sums[2]-=d
            e=int(bool(r.error));f=r.failed_login;d=int(r.api in READ_APIS)
            q.append((t,e,f,d));sums[0]+=e;sums[1]+=f;sums[2]+=d
            gap=min(86400,t-last[r.user]) if r.user in last else 86400
            last[r.user]=t
            hour=r.timestamp.hour+r.timestamp.minute/60
            result.append([np.sin(hour*2*np.pi/24),np.cos(hour*2*np.pi/24),e,sums[0]/len(q),len(q),int((r.user,r.source_ip) not in self.ip_pairs),1-self.freq.get(r.api,0),f,sums[1],r.privilege_change,r.read_only,np.log1p(gap),sums[2],int(r.timestamp.hour not in self.hours.get(r.user,set()))])
        return pd.DataFrame(result,columns=FEATURES,index=events.index)
    def fit_transform(self,events): return self.fit(events).transform(events)

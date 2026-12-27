import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.ensemble._iforest import _average_path_length
import shap
from .features import FeatureEngineer,FEATURES
DISPLAY={"hour_sin":"hour of day (sine)","hour_cos":"hour of day (cosine)","error":"error indicator","error_rate_5m":"five-minute error rate","requests_per_user_5m":"five-minute request count","new_source_ip":"IP not seen for this user in reference","rare_api":"API rarity (1 minus reference frequency)","failed_login":"failed login indicator","failed_logins_5m":"five-minute failed login count","privilege_change":"privilege-changing API indicator","read_only":"read-only API indicator","seconds_since_prior":"log(1 + seconds since previous event)","data_reads_5m":"five-minute data-read count","unusual_hour":"hour not observed for this user in reference"}
class Detector:
    def __init__(self, contamination=.02):
        if not .001 <= contamination <= .25: raise ValueError("Contamination must be 0.001–0.25")
        self.contamination=contamination
    def fit(self,train,validation=None):
        self.features=FeatureEngineer()
        if len(train)<20: raise ValueError("Need at least 20 reference training events")
        cut=max(1,int(len(train)*.2))
        self.profile_events=cut
        self.features.fit(train.iloc[:cut])
        x=self.features.transform(train.iloc[cut:])
        self.model_train_events=len(x)
        self.model=IsolationForest(n_estimators=100,max_samples=min(256,len(x)),contamination=self.contamination,random_state=42,n_jobs=2).fit(x)
        self.explainer=shap.TreeExplainer(self.model)
        self.c=float(_average_path_length(np.array([self.model.max_samples_]))[0])
        self.base=-float(np.asarray(self.explainer.expected_value).reshape(-1)[0])
        self.threshold=float(-self.model.offset_)
        if validation is not None and len(validation):
            self.threshold=float(np.quantile(self.score(self.features.transform(validation)),1-self.contamination,method="higher"))
        return self
    def score(self,x): return -self.model.score_samples(x)
    def explain(self,x):
        values=-np.asarray(self.explainer.shap_values(x,check_additivity=False))
        risk=self.base+values.sum(axis=1)
        reconstructed=np.exp2(risk/self.c)
        direct=self.score(x)
        if not np.allclose(reconstructed,direct,atol=1e-6):
            raise RuntimeError(f"SHAP score reconstruction failed: {np.max(abs(reconstructed-direct))}")
        return values,risk
    def analyze(self,events):
        x=self.features.transform(events); score=self.score(x); flags=score>self.threshold
        values,risk=self.explain(x)
        out=[]
        for i,r in enumerate(events.itertuples(index=False)):
            row=r._asdict(); row["timestamp"]=r.timestamp.isoformat()
            contributions=[{"feature":f,"name":DISPLAY[f],"value":float(x.iloc[i,j]),"shap":float(values[i,j])} for j,f in enumerate(FEATURES)]
            ranked=sorted(contributions,key=lambda c:abs(c["shap"]),reverse=True)
            pushes=[c for c in ranked if c["shap"]>0][:3]
            pulls=[c for c in ranked if c["shap"]<0][:2]
            def describe(c):
                f,v=c["feature"],c["value"]
                if f=="error_rate_5m": observed=f"{v:.1%} of this user's events in the last 5 minutes had errors"
                elif f=="requests_per_user_5m": observed=f"{v:.0f} requests in the last 5 minutes"
                elif f=="failed_logins_5m": observed=f"{v:.0f} failed logins in the last 5 minutes"
                elif f=="data_reads_5m": observed=f"{v:.0f} data-read API calls in the last 5 minutes"
                elif f=="rare_api": observed=f"API reference frequency was {1-v:.1%}"
                elif f=="new_source_ip": observed="source IP was not observed for this user in the reference" if v else "source IP was observed for this user"
                elif f=="unusual_hour": observed="hour was not observed for this user in the reference" if v else "hour was observed for this user"
                elif f=="seconds_since_prior": observed=f"{np.expm1(v):.0f} seconds since prior event (capped at 24 hours)"
                elif f in {"hour_sin","hour_cos"}: observed=f"UTC time {r.timestamp:%H:%M} ({DISPLAY[f]} = {v:.2f})"
                else: observed=f'{c["name"]} = {"yes" if v else "no"}'
                return f'{observed} (risk contribution {c["shap"]:+.3f})'
            explanation=("Flagged as unusual" if flags[i] else "Not flagged")+f" (score {score[i]:.3f}, threshold {self.threshold:.3f})."
            if pushes: explanation+=" Factors increasing anomaly risk: "+"; ".join(map(describe,pushes))+"."
            if pulls: explanation+=" Factors decreasing risk: "+"; ".join(map(describe,pulls))+"."
            row.update(score=float(score[i]),anomaly=bool(flags[i]),base_risk=self.base,risk=float(risk[i]),contributions=ranked,explanation=explanation)
            out.append(row)
        importance=[{"feature":f,"name":DISPLAY[f],"importance":float(np.abs(values[:,j]).mean())} for j,f in enumerate(FEATURES)]
        return out,sorted(importance,key=lambda a:a["importance"],reverse=True)

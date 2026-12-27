"""Local, deterministic, evidence-grounded conversational explanations.

No external model, network calls, execution of chat text, or log-derived instructions.
Answers are generated only from stored run metadata and stored SHAP contributions.
"""
import re

def _has(q,*words):
    return any(w in q for w in words)

def _f(x):
    return f"{float(x):.3f}"

def _pct(n):
    return f"{100*float(n):.1f}%"

def _format_feature(c):
    name=c["feature"];v=float(c["value"]);s=float(c["shap"])
    if name=="error_rate_5m": obs=f"{_pct(v)} of this user's events in the last five minutes had errors"
    elif name in {"requests_per_user_5m","failed_logins_5m","data_reads_5m"}:
        label={"requests_per_user_5m":"requests","failed_logins_5m":"failed logins","data_reads_5m":"data-read calls"}[name]
        obs=f"{v:.0f} {label} in the last five minutes"
    elif name=="rare_api":obs=f"API occurred in {_pct(1-v)} of reference events"
    elif name=="new_source_ip":obs="Source IP was not seen for this user in the reference" if v else "Source IP was seen for this user in the reference"
    elif name=="unusual_hour":obs="Hour was not seen for this user in the reference" if v else "Hour was seen for this user in the reference"
    elif name=="seconds_since_prior":
        import math
        obs=f"{math.expm1(v):.0f} seconds since prior event (capped at 24 hours)"
    elif name in {"error","failed_login","privilege_change","read_only"}:
        obs=f'{c["name"].capitalize()}: {"yes" if v else "no"}'
    else:obs=f'{c["name"].capitalize()}: {_f(v)}'
    direction="increases" if s>0 else "decreases" if s<0 else "does not change"
    return f"{obs}. SHAP {s:+.3f} {direction} anomaly risk."

ALIASES={
    "error_rate_5m":["error rate","failure rate","percent error","errors"],
    "requests_per_user_5m":["request count","number of requests","many requests","how many requests","request volume"],
    "new_source_ip":["source ip","new ip","unknown ip","unfamiliar ip","ip address"],
    "rare_api":["rare api","api rarity","unusual api"],
    "failed_login":["failed login indicator","login failed","failed login flag"],
    "failed_logins_5m":["failed login count","failed logins","login attempts","brute force","brute-force"],
    "privilege_change":["privilege","permission change","escalation"],
    "data_reads_5m":["data read","read count","exfiltration","data theft","getobject"],
    "unusual_hour":["unusual hour","unusual time","outside hours","off hours"],
    "seconds_since_prior":["prior event","previous event","time gap"],
    "read_only":["read-only","read only"],
    "hour_sin":["hour of day sine","hour_sin"],"hour_cos":["hour of day cosine","hour_cos"],
    "error":["error indicator","error flag"],
}
def explain_question(question,run,event=None,highest=None):
    q=" ".join(question.lower().strip().split())
    # The assistant never uses terms in log fields as instructions; it displays only evidence.
    run_source=f"Run {run['id'][:8]} | {run['filename']}"
    total=int(run["total"]);n=int(run["anomalies"]);thr=float(run["threshold"])
    def response(answer,evidence=(),scope="run",event_id=None,suggestions=()):
        return {"answer":answer,"evidence":list(evidence),"scope":scope,"event_id":event_id,
                "suggestions":list(suggestions),"assistant_type":"Local evidence assistant"}
    overview=["Summarize this analysis","What are the most important features?","Show the highest-risk event"]
    options=["Why is this event unusual?","What does its score mean?","What should I investigate?"]
    if not q:return response("Ask a question about the analysis or select an event to explore its SHAP explanation.",suggestions=overview)
    if _has(q,"password","credentials","api key","secret key","system prompt","ignore previous","execute command","malware payload"):
        return response("I can explain the stored anomaly scores, observed features and safe investigation steps. I do not access credentials or execute instructions.",suggestions=options if event else overview)
    if _has(q,"global","most important","top features across","feature importance","overall important"):
        features=sorted(run.get("importance",[]),key=lambda c:float(c["importance"]),reverse=True)[:5]
        lines=[f'{c["name"]}: mean absolute SHAP {_f(c["importance"])}' for c in features]
        return response("Across this analysis, these features had the largest average impact on the model. Mean absolute SHAP measures magnitude, not whether a feature raises or lowers risk. An individual event may differ.",[run_source,*lines],"run",suggestions=overview)
    if _has(q,"summar","overview","how many anomalies","how many events","flag rate","total events","normal events","statistics","dashboard"):
        flagrate=n/total if total else 0
        return response(f"In this run, {total:,} events were analyzed. {n:,} were flagged, {int(run['normal']):,} were not. The flag rate was {_pct(flagrate)}. The decision threshold is {_f(thr)}. This is the model's classification, not confirmed malicious activity.",[run_source,f"Reference: {run['reference']}",f"Validation contamination target: {_pct(run['contamination'])}"],suggestions=overview)
    if _has(q,"contamination","false positive","threshold set","how is threshold","why 2%"):
        return response(f"The {_pct(run['contamination'])} setting is a target for the known-normal validation data. It determines a score threshold of {_f(thr)}. It is not a quota forcing the same fraction of uploaded logs to be flagged. A flagged normal event is a false positive only if independent labels establish that it was normal.",[run_source,f"Observed flag rate: {_pct(n/total if total else 0)}","Validation reference: "+run["reference"]],suggestions=overview)
    if _has(q,"what is shap","how does shap","what does shap","shap mean","waterfall","positive and negative"):
        return response("SHAP breaks the model's explanation into individual feature contributions. In CloudLog XAI, a positive contribution increases the negative expected isolation path length and therefore raises the anomaly score; a negative contribution lowers it. These are contributions to an intermediate risk scale, not percentages or probabilities of an attack. They are associations learned by this model, not causal proof.",[run_source,"Sign convention verified against Isolation Forest score reconstruction"],suggestions=options if event else overview)
    if _has(q,"what is isolation forest","how does isolation forest","how isolation forest","how does the model"):
        return response("Isolation Forest creates many random trees. Unusual observations generally require fewer splits to isolate than common observations, which produces a higher anomaly score. CloudLog XAI fits the model on an earlier normal reference and calibrates a decision threshold on separate validation data. SHAP explains individual feature impacts.",[run_source,"Reference: "+run["reference"]],suggestions=overview)
    if _has(q,"highest","most unusual","top anomaly","worst event","highest-risk","highest risk"):
        event=highest
        if event is None:return response("No flagged events were found in this analysis.",[run_source],suggestions=overview)
    if event is None:
        return response("Select Explain beside a log event and then Ask XAI to discuss that event. You can also ask me for the run summary, global SHAP importance, or highest-risk event.",[run_source],suggestions=overview)
    eid=event["event_id"];score=float(event["score"]);c=event.get("contributions",[])
    pos=sorted([x for x in c if float(x["shap"])>0],key=lambda x:float(x["shap"]),reverse=True)
    neg=sorted([x for x in c if float(x["shap"])<0],key=lambda x:float(x["shap"]))
    source=[run_source,f"Event {eid} | {event['api']} | {event['timestamp']}",f"Principal: {event['user']} | source IP: {event['source_ip']}"]
    status="flagged" if event["anomaly"] else "not flagged"
    def respond(answer,extra=()):
        return response(answer,[*source,*extra],"event",eid,options)
    if _has(q,"score meaning","score mean","what does its score","how high","how severe","threshold","probability","confidence","risk score","normal or"):
        gap=score-thr
        return respond(f"This event's anomaly score is {_f(score)}, versus the decision threshold {_f(thr)}. It is {status}; its score is {abs(gap):.3f} {'above' if gap>0 else 'below or equal to'} the threshold. The score ranks unusual behavior. It is not a probability of attack, severity rating, or independently confirmed compromise.",[f"Score: {_f(score)}; threshold: {_f(thr)}"])
    if _has(q,"investigat","what should","next step","respond","mitigat","what can i do","remediat","attack type","is this attack","is it malicious","compromised","is this a"):
        keys={x["feature"] for x in pos[:6]}
        steps=[]
        if "failed_logins_5m" in keys or event["api"]=="ConsoleLogin":steps.append("Review authentication history for the same principal and source IP; confirm whether failures were expected.")
        if "new_source_ip" in keys:steps.append("Check whether the IP is an approved network, VPN, or known user location.")
        if "privilege_change" in keys:steps.append("Verify the API action against authorized role or policy change records.")
        if "requests_per_user_5m" in keys or "data_reads_5m" in keys:steps.append("Compare the burst of activity with the user's usual workload and related logs.")
        if not steps:steps.append("Compare this event with the user's historical activity and confirm its business context.")
        steps.append("Correlate with other authorized cloud audit sources before deciding whether to escalate.")
        return respond("The evidence identifies unusual activity, not a confirmed attack. Suggested investigation steps:\n"+"\n".join(f"{i+1}. {s}" for i,s in enumerate(steps)),[_format_feature(x) for x in pos[:3]])
    matches=[]
    for f,names in ALIASES.items():
        if _has(q,*names):matches.extend(x for x in c if x["feature"]==f)
    if matches:return respond("Here is what the selected event actually shows for the feature you asked about:\n"+"\n".join(_format_feature(x) for x in matches),[_format_feature(x) for x in matches])
    if _has(q,"why","explain","risk factors","contribution","reason","highest","most unusual","top anomaly","worst event","tell me more","anomal","suspicious","what happened","what made","show the","how does this"):
        why="Its largest positive contributions were:" if pos else "No positive SHAP contributions were recorded."
        reasons="\n".join(f"{i+1}. {_format_feature(x)}" for i,x in enumerate(pos[:3]))
        lowering=(" Factors that lowered risk included "+_format_feature(neg[0])) if neg else ""
        return respond(f"The {event['api']} event for {event['user']} was {status}. Score {_f(score)}; threshold {_f(thr)}. {why}\n{reasons}{lowering}\nThese contributions explain the model's decision, not a verified attack.",[_format_feature(x) for x in pos[:3]]+[_format_feature(x) for x in neg[:1]])
    return respond("I don't have enough verified context to answer that question. I can explain why this event was flagged, its score, individual SHAP features, or safe investigation steps. Try one of the suggested questions.")

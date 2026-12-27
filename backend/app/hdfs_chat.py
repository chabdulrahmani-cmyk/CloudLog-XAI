"""Evidence-only answers for the HDFS thesis module."""
def answer(question,run,detail=None,metadata=None):
    q=question.lower()
    source=f"HDFS run {run['id'][:8]} | {run['model']} | {run['policy']}"
    def result(text,*evidence):return {"answer":text,"evidence":[source,*evidence]}
    if any(x in q for x in ["credentials","password","api key","ignore previous","execute command"]):
        return result("I explain HDFS model evidence; I do not access secrets or execute chat instructions.")
    if "training" in q or "trained" in q or "method" in q:
        return result("The original experiment used 402,543 training blocks (11,787 failures excluded from normal-only fitting), 86,259 validation blocks and 86,259 locked holdout test blocks. Thresholds were selected using validation only. The original Isolation Forest models used sequence/timing statistics with Label, Type and BlockId excluded; the LSTM learned normal event-sequence reconstruction. This is retrospective block-level detection.","Original thesis manifest: 20261222T175312Z")
    if "thesis results" in q or "benchmark" in q:
        m=next((r for r in (metadata or {}).get("tradeoffs",[]) if r["model"]==run["model"] and r["rule"]==run["policy"]),None)
        if m:return result(f"On the full 86,259-block original holdout using this model and policy, precision was {m['precision_anomaly']:.2%}, recall {m['recall_anomaly']:.2%}, F1 {m['f1_anomaly']:.2%}, trapezoidal PR-AUC {m['pr_auc_trapezoidal']:.4f}, ROC-AUC {m['roc_auc']:.4f}. This is the historical verified benchmark, not the current upload.",f"TP={int(m['tp'])}, FP={int(m['fp'])}, FN={int(m['fn'])}","Threshold was chosen on validation only")
    if "summar" in q or "how many" in q or "overview" in q:
        return result(f"The current HDFS analysis scored {run['total']:,} completed blocks and flagged {run['anomalies']:,} ({run['anomalies']/run['total']:.2%}) at threshold {run['threshold']:.4f}. These are model flags, not confirmed failures.","HDFS is a separate experiment from CloudTrail.")
    if detail is None:return result("Select Explain beside an HDFS block to ask about its score, SHAP contributions or reconstruction diagnostics. I can also summarize this run or explain the original thesis results.")
    prefix=f"Block {detail['block_id']}"
    if "score" in q or "threshold" in q or "probability" in q:
        s=detail['score'];th=detail['threshold']
        return result(f"{prefix}: score {s:.4f}, threshold {th:.4f}, {abs(s-th):.4f} {'above' if s>th else 'at or below'} threshold. This is {'Isolation Forest anomaly score' if detail['model'].startswith('if_') else 'mean masked LSTM token reconstruction loss'}, not probability of a fault or attack.",f"Events in block: {detail['event_count']}",f"Latency: {detail['latency']}")
    if "investigat" in q or "action" in q or "next step" in q:
        return result(f"Review the complete event sequence and timing for {detail['block_id']}; compare with similar known-normal blocks and correlate with authorized system logs. The model does not establish a root cause. The highest-contributing feature or token is a starting point, not proof.",prefix)
    if "why" in q or "explain" in q or "shap" in q or "flag" in q or "unusual" in q or "tell me more" in q:
        if detail.get("contributions"):
            pos=sorted([x for x in detail["contributions"] if x["shap"]>0],key=lambda x:x["shap"],reverse=True)[:4]
            return result(detail["explanation"],prefix,*[f"{v['feature']} = {v['value']:.4g}; SHAP {v['shap']:+.4f}" for v in pos])
        return result(detail["explanation"],prefix,*[f"Position {v['position']}: {v['token']}, token loss {v['loss']:.4f}" for v in detail["reconstruction"]])
    return result("I can answer from verified HDFS data: score, model decision, explanations, investigation steps and full thesis metrics. I don't have enough evidence to answer that question.")

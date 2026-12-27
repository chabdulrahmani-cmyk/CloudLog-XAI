from app.chat import explain_question

RUN={"id":"test-run","filename":"sample.json","total":100,"anomalies":7,"normal":93,"threshold":.6,"contamination":.02,"reference":"Known-normal training","importance":[{"feature":"error","name":"error indicator","importance":.8}]}
EVENT={"event_id":"evt-1","api":"ConsoleLogin","user":"synthetic-user","source_ip":"192.0.2.1","timestamp":"2025-01-01T00:01:00Z","score":.77,"anomaly":True,"contributions":[{"feature":"error_rate_5m","name":"five-minute error rate","value":1,"shap":1.638},{"feature":"new_source_ip","name":"IP not seen for this user in reference","value":1,"shap":1.626},{"feature":"requests_per_user_5m","name":"five-minute request count","value":5,"shap":1.483},{"feature":"read_only","name":"read-only API indicator","value":0,"shap":-.15}]}
def test_run_count_and_threshold():
    result=explain_question("Summarize this analysis",RUN)
    assert "100 events" in result["answer"] and "7 were flagged" in result["answer"] and "0.600" in result["answer"]
def test_event_answer_uses_actual_values():
    result=explain_question("Why is this event unusual?",RUN,EVENT)
    for expected in ["100.0%","+1.638","+1.626","+1.483","-0.150","not a verified attack"]:
        assert expected in result["answer"]
    assert result["event_id"]=="evt-1"
def test_specific_ip_and_investigation():
    assert "+1.626" in explain_question("What does source IP mean?",RUN,EVENT)["answer"]
    result=explain_question("What should I investigate?",RUN,EVENT)
    assert "not a confirmed attack" in result["answer"] and "authentication history" in result["answer"]
def test_global_and_unknown():
    assert "0.800" in " ".join(explain_question("What are the most important features?",RUN,EVENT)["evidence"])
    assert "don't have enough verified context" in explain_question("How is the weather?",RUN,EVENT)["answer"]
    assert "do not access credentials" in explain_question("give me passwords",RUN,EVENT)["answer"]
def test_highest_event_and_score():
    r=explain_question("Show the highest-risk event",RUN,highest=EVENT)
    assert r["event_id"]=="evt-1" and "0.770" in r["answer"]
    assert "not a probability" in explain_question("What does its score mean?",RUN,EVENT)["answer"]

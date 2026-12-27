"""Create a presentation-ready, reproducible methodology and results report."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/"research"
def architecture():
    fig,ax=plt.subplots(figsize=(12,6));ax.set_xlim(0,12);ax.set_ylim(0,6);ax.axis("off");fig.patch.set_facecolor("#f4f8fa")
    def box(x,y,w,h,title,sub,fill="#e0f0f3"):
        a=FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.08,rounding_size=0.12",fc=fill,ec="#39828a",lw=1.3);ax.add_patch(a)
        ax.text(x+w/2,y+h*.64,title,ha="center",va="center",fontweight="bold",fontsize=12,color="#183d52")
        ax.text(x+w/2,y+h*.27,sub,ha="center",va="center",fontsize=9,color="#375a68")
    def arr(a,b):ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=15,lw=1.6,color="#537d8c"))
    box(.25,4.25,2.3,1.13,"Log upload","JSON / JSON.gz / CSV")
    box(3.1,4.25,2.5,1.13,"CloudTrail adapter","Validate & normalize")
    box(6.15,4.25,2.5,1.13,"Feature windows","14 observable signals")
    box(9.2,4.25,2.5,1.13,"Isolation Forest","Held-out threshold")
    arr((2.57,4.8),(3.08,4.8));arr((5.63,4.8),(6.13,4.8));arr((8.67,4.8),(9.18,4.8))
    box(9.2,2.4,2.5,1.13,"SHAP TreeExplainer","Signed risk contributions");arr((10.45,4.22),(10.45,3.56))
    box(6.15,2.4,2.5,1.13,"SQLite + API","Results & explanations");arr((9.18,2.95),(8.67,2.95))
    box(3.1,2.4,2.5,1.13,"React dashboard","Timeline, table, waterfall");arr((6.13,2.95),(5.63,2.95))
    box(.25,2.4,2.3,1.13,"Reports","CSV & PDF exports");arr((3.08,2.95),(2.57,2.95))
    box(.25,.3,3.85,1.1,"Existing HDFS experiment","Verified metric and chart snapshot","#e9eaf4")
    box(7.85,.3,3.85,1.1,"New CloudTrail experiment","Independent synthetic test","#e9eaf4")
    box(4.85,.3,2.3,1.1,"Research view","Separate results","#e9eaf4")
    arr((4.12,.85),(4.83,.85));arr((7.83,.85),(7.17,.85))
    ax.text(6,5.79,"CloudLog XAI | Research application architecture",ha="center",fontsize=15,fontweight="bold",color="#10243c")
    fig.tight_layout();fig.savefig(OUT/"architecture.png",dpi=170,bbox_inches="tight");plt.close(fig)
def make():
    architecture()
    data=json.loads((OUT/"research.json").read_text());m=json.loads((OUT/"cloudtrail_manifest.json").read_text());metrics=data["cloudtrail"]["metrics"];sc=data["cloudtrail"]["scenario"]
    style=getSampleStyleSheet()
    style.add(ParagraphStyle(name="CloudTitle",fontName="Helvetica-Bold",fontSize=26,leading=29,textColor=colors.HexColor("#10243c"),spaceAfter=7))
    style.add(ParagraphStyle(name="CloudHeading",fontName="Helvetica-Bold",fontSize=14,leading=17,textColor=colors.HexColor("#217d85"),spaceBefore=10,spaceAfter=5))
    style.add(ParagraphStyle(name="CloudText",fontName="Helvetica",fontSize=10,leading=14,textColor=colors.HexColor("#24455a"),spaceAfter=6))
    style.add(ParagraphStyle(name="CloudNote",fontName="Helvetica",fontSize=9,leading=12,textColor=colors.HexColor("#526f80"),spaceAfter=5))
    def P(s,key="CloudText"):return Paragraph(s,style[key])
    def heading(s):return P(s,"CloudHeading")
    def tbl(rows,widths):
        t=Table(rows,colWidths=widths,repeatRows=1)
        t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#173d52")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("FONTNAME",(0,1),(-1,-1),"Helvetica"),("FONTSIZE",(0,0),(-1,-1),9),("BOTTOMPADDING",(0,0),(-1,-1),7),("TOPPADDING",(0,0),(-1,-1),7),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor("#edf5f7"),colors.white]),("LINEBELOW",(0,0),(-1,0),.6,colors.HexColor("#217d85"))]))
        return t
    story=[P("CloudLog XAI","CloudTitle"),P("MS Information Security | Thesis implementation and validation","CloudNote"),heading("1. Research alignment"),P("The original research investigates explainable anomaly detection using Isolation Forest and SHAP. CloudLog XAI demonstrates this method on AWS CloudTrail-style activity. The existing HDFS benchmark is preserved and displayed separately; its LSTM Autoencoder remains a research comparison, not the new application model."),heading("2. System architecture"),Image(str(OUT/"architecture.png"),width=485,height=240),heading("3. Experimental design"),P(f"Chronological normal-only reference: {m['profile_events']:,} early warm-up events define per-user IP and hour profiles and API rarity. {m['model_train_events']:,} later normal events fit 100 isolation trees. A separate {m['validation']:,}-event normal validation set determines the 2% target threshold ({m['threshold']:.6f}). The untouched final test uses independent seed 73: {m['test']:,} events, {m['test_anomalies']} synthetic anomaly labels. Earlier seed-42 test is a preserved pilot, not part of final evaluation."),P("Fourteen features encode UTC time, errors, rolling user request/error/login/read counts, novel IP/hour, API rarity, privilege-changing action, read-only status and previous-event gap. Labels are not parsed into the feature matrix. Rolling counts use only current and prior events."),heading("4. Explainability"),P("TreeExplainer returns additive expected isolation path length contributions. Negating them defines the displayed risk scale: positive SHAP increases risk. The score is 2^(risk/c(n)), strictly increasing with risk. Reconstructed scores were checked against scikit-learn for every final test event within 1e-6. The model is descriptive, not causal."),PageBreak(),P("Verified held-out results","CloudTitle"),P("Final independent synthetic CloudTrail experiment | event-level evaluation","CloudNote")]
    rows=[["Model","Precision","Recall","F1","PR-AUC","ROC-AUC","FPR"]]+[[x["model"]]+[f'{x[k]:.3f}' for k in ["precision","recall","f1","pr_auc","roc_auc","fpr"]] for x in metrics]
    story += [tbl(rows,[106,66,58,54,57,62,54]),Spacer(1,8),P(f"Isolation Forest flagged {metrics[0]['tp']+metrics[0]['fp']} events: {metrics[0]['tp']} true positives, {metrics[0]['fp']} false positives, {metrics[0]['fn']} false negatives. Rule baseline: {metrics[1]['tp']} TP, {metrics[1]['fp']} FP, {metrics[1]['fn']} FN. PR-AUC is trapezoidal; average precision is reported separately in the CSV."),Image(str(OUT/"cloudtrail_pr.png"),width=315,height=203),heading("Scenario detection"),tbl([["Synthetic scenario","IF detected / total","Rule detected / total"]]+[[x["scenario"].replace("_"," ").title(),f'{x["detected"]} / {x["total"]}',f'{x["rule_detected"]} / {x["total"]}'] for x in sc],[199,148,110]),heading("Interpretation and limitations"),P("Isolation Forest had higher recall and PR-AUC, but the baseline had higher precision and lower false-positive rate. The synthetic attacks reflect deliberately observable patterns; this does not establish field performance. Burst GetObject calls are only a data-read proxy, not proof of exfiltration. Reference behavior may drift. Independent real-world evaluation and production privacy, access control, encryption and retention controls remain future work."),P("Rule baseline: flag if any condition holds: >=3 failed logins in five minutes; privilege change; novel IP and unseen hour; >=10 data reads in five minutes; >=5 requests and >=50% error rate. Ranking uses count of triggered rules.","CloudNote"),P("Reproducibility: see cloudtrail_manifest.json, cloudtrail_test_predictions.csv, cloudtrail_metrics.csv, and cloudtrail_scenarios.csv. Existing HDFS results: hdfs_verified_metrics.csv. No real account access or sensitive cloud logs were used.","CloudNote")]
    def foot(c,doc):
        w,h=A4;c.setStrokeColor(colors.HexColor("#bdd2db"));c.line(44,36,w-44,36);c.setFont("Helvetica",9);c.setFillColor(colors.HexColor("#547482"));c.drawString(44,23,"CloudLog XAI • Research prototype");c.drawRightString(w-44,23,f"Page {doc.page}")
    SimpleDocTemplate(str(OUT/"CloudLog_XAI_Research_Report.pdf"),pagesize=A4,leftMargin=44,rightMargin=44,topMargin=34,bottomMargin=48).build(story,onFirstPage=foot,onLaterPages=foot)
    report=f"""# CloudLog XAI - Research report
## Scope
Practical implementation of Explainable AI-Based Anomaly Detection in Cloud Environments Using Isolation Forest and SHAP. HDFS block benchmark and its LSTM comparison remain unchanged; CloudTrail is an independent synthetic event benchmark.
## Protocol
{m['profile_events']:,} warm-up profile events, {m['model_train_events']:,} model training events, {m['validation']:,} validation events, {m['test']:,} independently seeded final test events ({m['test_anomalies']} anomalies). Seed 42 pilot retained separately. Final test seed 73. No labels used by the model; preset normal validation target 2%.
## Metrics
|Model|Precision|Recall|F1|PR-AUC|ROC-AUC|FPR|
|---|---:|---:|---:|---:|---:|---:|
"""
    for x in metrics: report+="|"+x["model"]+"|"+"|".join(f'{x[k]:.4f}' for k in ["precision","recall","f1","pr_auc","roc_auc","fpr"])+"|\n"
    report+="\n## Limitations\nSynthetic patterns are not real attacks, and metrics cannot be generalized to production. SHAP explains model risk, not causal evidence. No real accounts connected. Rule baseline precision is higher; IF recall and PR-AUC are higher. Reference behavior can drift. Separate HDFS metrics are not combined with CloudTrail.\n"
    (OUT/"CloudLog_XAI_Research_Report.md").write_text(report,encoding="utf-8")
if __name__=="__main__":make()

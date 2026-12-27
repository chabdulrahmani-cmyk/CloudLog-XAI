"""Finalize chapter tables and figures from saved held-out predictions, never retrain."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve,auc,confusion_matrix,accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,average_precision_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser();p.add_argument("--experiment",required=True,type=Path);a=p.parse_args()
    out=a.experiment.resolve();b=out.parent
    pred=pd.read_csv(out/"combined_test_predictions.csv",float_precision="round_trip")
    m=pd.read_csv(out/"combined_metrics.csv",index_col=0,float_precision="round_trip")
    trade=pd.read_csv(out/"combined_threshold_tradeoffs.csv")
    manifest=json.loads((b/"manifest.json").read_text())
    lm=json.loads((out/"lstm_manifest.json").read_text())
    assert lm["dataset_sha256"]==manifest["dataset_sha256"]
    y=pred.true_label.to_numpy()
    assert len(y)==manifest["partitions"]["test"]["rows"] and y.sum()==manifest["partitions"]["test"]["fail"]
    area={}; ties={}
    for name,row in m.iterrows():
        scores=np.zeros(len(y)) if name=="always_normal" else pred[name+"_score"].to_numpy()
        labels=(scores>row.threshold).astype(int)
        if name!="always_normal":
            saved=pred[name+"_prediction"].to_numpy()
            diff=labels!=saved
            ties[name]=int(diff.sum())
            if diff.any() and not np.allclose(scores[diff],row.threshold,rtol=0,atol=float(np.spacing(np.float32(row.threshold))) if name=="latency_baseline" else 1e-12):
                raise ValueError(f"Non-rounding prediction disagreement: {name}")
            # Stored binary predictions were generated before CSV decimal round-trip.
            labels=saved
        tn,fp,fn,tp=confusion_matrix(y,labels,labels=[0,1]).ravel()
        assert [tn,fp,fn,tp]==[int(row.tn),int(row.fp),int(row.fn),int(row.tp)]
        actual=[accuracy_score(y,labels),precision_score(y,labels,zero_division=0),recall_score(y,labels,zero_division=0),f1_score(y,labels,zero_division=0),roc_auc_score(y,scores),average_precision_score(y,scores)]
        np.testing.assert_allclose(actual,[row.accuracy,row.precision_anomaly,row.recall_anomaly,row.f1_anomaly,row.roc_auc,row.pr_auc_average_precision],rtol=1e-8,atol=1e-10)
        # An all-tied no-skill score has a degenerate two-point PR curve; use AP/prevalence
        # as its baseline and do not report misleading trapezoidal interpolation.
        pr,rc,_=precision_recall_curve(y,scores)
        area[name]=float(auc(rc,pr)) if name!="always_normal" else np.nan
    (out/"verification.json").write_text(json.dumps({"test_rows":len(y),"threshold_roundtrip_ties":ties,"binary_predictions_and_reported_metrics_verified":True},indent=2))
    m["pr_auc_trapezoidal"]=[area[n] for n in m.index]
    trade["pr_auc_trapezoidal"]=trade.model.map(area)
    m.to_csv(out/"final_verified_metrics.csv")
    trade.to_csv(out/"final_verified_threshold_tradeoffs.csv",index=False)
    fig,axes=plt.subplots(2,2,figsize=(10,8))
    for ax,name in zip(axes.flat,["if_sequence","if_sequence_timing","latency_baseline","lstm_sequence"]):
        r=m.loc[name];cm=np.array([[r.tn,r.fp],[r.fn,r.tp]],dtype=int)
        colors=cm/cm.sum(axis=1,keepdims=True)
        ax.imshow(colors,cmap="Blues",vmin=0,vmax=1)
        for i in range(2):
            for j in range(2): ax.text(j,i,f"{cm[i,j]:,}",ha="center",va="center",color="white" if colors[i,j]>.55 else "black",fontsize=13)
        ax.set_xticks([0,1],["Normal","Anomaly"]);ax.set_yticks([0,1],["Normal","Anomaly"])
        ax.set(xlabel="Predicted",ylabel="Actual",title=name.replace("_"," "))
    fig.suptitle("Held-out confusion matrices (1% validation normal FPR)")
    fig.tight_layout();fig.savefig(out/"confusion_matrices.png",dpi=180);plt.close(fig)
    primary=m.loc["lstm_sequence"]
    vf=trade[trade.rule.eq("max_f1_on_validation")].set_index("model")
    best=vf.loc["lstm_sequence"]
    shap=pd.read_csv(b/"shap_summary.csv").head(5)
    titles={"if_sequence":"IF: sequence","if_sequence_timing":"IF: sequence + timing","latency_baseline":"Latency baseline","always_normal":"Always normal","lstm_sequence":"LSTM autoencoder"}
    def f(x):return "N/A" if pd.isna(x) else f"{x:.4f}"
    cols=["accuracy","precision_anomaly","recall_anomaly","f1_anomaly","pr_auc_average_precision","pr_auc_trapezoidal","roc_auc","fpr"]
    headers=["Model","Accuracy","Precision","Recall","F1","AP","PR-AUC","ROC-AUC","FPR"]
    def rows(frame):return [[titles[n]]+[f(r[c]) for c in cols] for n,r in frame.iterrows()]
    def md_table(h,r):return "| "+" | ".join(h)+" |\n|"+"---|"*len(h)+"\n"+"\n".join("| "+" | ".join(row)+" |" for row in r)
    intro="The experiment was re-run from the original HDFS event-trace CSV with 575,061 unique blocks (558,223 successful; 16,838 failed). The outcome-dependent Type field is excluded; Label and BlockId are used only for evaluation and provenance. All 50,000 earlier pilot blocks were assigned to the training partition, ensuring that neither final validation nor test includes an already examined pilot block."
    protocol="The split contains 402,543 training blocks, 86,259 validation blocks and 86,259 test blocks. The final test contains 2,525 anomalies and 83,734 normal records. Models learn only from normal training examples; thresholds are determined from validation predictions and never from test labels. The primary operating point targets 1% false positives on normal validation blocks. A separate validation-max-F1 operating point uses labelled validation data and is reported separately."
    interpretation=f"At the primary operating point, the LSTM autoencoder achieved accuracy {primary.accuracy:.2%}, precision {primary.precision_anomaly:.2%}, recall {primary.recall_anomaly:.2%}, F1 {primary.f1_anomaly:.2%}, AP {primary.pr_auc_average_precision:.4f}, trapezoidal PR-AUC {primary.pr_auc_trapezoidal:.4f}, and ROC-AUC {primary.roc_auc:.4f}. It detected {int(primary.tp):,} anomalies, missed {int(primary.fn):,}, and generated {int(primary.fp):,} false alarms (test FPR {primary.fpr:.2%}). At the separate threshold chosen to maximize validation F1, held-out LSTM precision was {best.precision_anomaly:.2%}, recall {best.recall_anomaly:.2%}, F1 {best.f1_anomaly:.2%} and FPR {best.fpr:.2%}. The latter comparison is not test-tuned. Isolation Forest ranked anomalies above normals reasonably well (ROC-AUC above 0.91), but had weak recall at the strict 1% operating point. The latency-only baseline outperformed both forests on F1 at that threshold. An always-normal model achieves 97.07% accuracy while detecting no anomalies. Thus accuracy alone is not adequate."
    explain="SHAP TreeExplainer used 1,000 held-out blocks and explains raw expected isolation path-length, not calibrated scores or probability. The five leading features were "+", ".join(f"{r.iloc[0]} ({float(r.iloc[1]):.4f})" for _,r in shap.iterrows())+". Attributions are associations, not causal proof. SHAP is applied to Isolation Forest; the LSTM is a separate detection comparator and no LSTM SHAP claim is made."
    limitations="The LSTM uses an embedding, a recurrent encoder, a learned latent vector repeated through the recurrent decoder, and masked cross-entropy on event tokens. Its CPU experiment trained for five epochs on 10,000 randomly selected normal training blocks. Sequences longer than 128 tokens retain the first and last 64. The design is retrospective: full-block events and timing cannot establish real-time early-warning performance. A random block split is not temporal/external validation. No unmeasured cross-validation, runtime scaling, causal feature importance, or GPU claims are included. AP and trapezoidal PR-AUC are distinct; PR-AUC is not reported for all-tied no-skill scores. No original thesis figures were used."
    text=["# Chapter 5: Results and Discussion (Corrected experiments)","## 5.1 Dataset and experimental protocol",intro,protocol,"## 5.2 Primary held-out comparison",md_table(headers,rows(m)),interpretation,"## 5.3 Validation-selected maximum F1",md_table(headers,rows(vf)),"## 5.4 Explainability",explain,"## 5.5 Model and study limitations",limitations,"## 5.6 Reproducibility","Dataset SHA-256: "+manifest["dataset_sha256"],"Figures: heldout_curves.png; model_comparison.png; confusion_matrices.png; lstm_learning_curve.png; ../shap_importance.png. Metrics and per-block predictions are included alongside the report."]
    (out/"THESIS_RESULTS_FINAL.md").write_text("\n\n".join(text)+"\n",encoding="utf-8")
    from docx import Document
    from docx.shared import Inches,Pt,RGBColor
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT
    doc=Document(); sec=doc.sections[0]
    sec.top_margin=sec.bottom_margin=Inches(.8);sec.left_margin=sec.right_margin=Inches(.7)
    sec.page_width=Inches(8.5);sec.page_height=Inches(11)
    normal=doc.styles["Normal"]; normal.font.name="Times New Roman";normal.font.size=Pt(11)
    normal.paragraph_format.space_after=Pt(5)
    for sty,sz in (("Title",18),("Heading 1",14),("Heading 2",12)):
        style=doc.styles[sty]
        style.font.name="Times New Roman";style.font.size=Pt(sz);style.font.color.rgb=RGBColor(0,0,0)
        for border in style.element.xpath("./w:pPr/w:pBdr"):border.getparent().remove(border)
    doc.add_heading("Chapter 5: Results and Discussion",0)
    doc.add_paragraph("Corrected experimental benchmark: HDFS block anomaly detection")
    doc.add_heading("5.1 Dataset and experimental protocol",level=1);doc.add_paragraph(intro);doc.add_paragraph(protocol)
    def table(h,rs):
        t=doc.add_table(rows=1,cols=len(h));t.style="Table Grid";t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
        widths=[1.5]+[.70]*8
        for j,w in enumerate(widths):t.columns[j].width=Inches(w)
        for i,x in enumerate(h):t.rows[0].cells[i].text=x
        for row in rs:
            cells=t.add_row().cells
            for i,x in enumerate(row):cells[i].text=x
        for i,row in enumerate(t.rows):
            trpr=row._tr.get_or_add_trPr();trpr.append(OxmlElement("w:cantSplit"))
            if i==0:trpr.append(OxmlElement("w:tblHeader"))
            for j,cell in enumerate(row.cells):
                cell.width=Inches(widths[j])
                if i==0:
                    sh=OxmlElement("w:shd");sh.set(qn("w:fill"),"E6E6E6");cell._tc.get_or_add_tcPr().append(sh)
                for pp in cell.paragraphs:
                    pp.paragraph_format.space_after=Pt(2);pp.paragraph_format.keep_with_next=(i<len(t.rows)-1);pp.alignment=WD_ALIGN_PARAGRAPH.LEFT if j==0 else WD_ALIGN_PARAGRAPH.RIGHT
                    for run in pp.runs:run.font.name="Times New Roman";run.font.size=Pt(9);run.bold=(i==0)
    doc.add_heading("5.2 Primary held-out comparison",level=1);table(headers,rows(m));doc.add_paragraph(interpretation)
    doc.add_heading("5.3 Validation-selected maximum F1",level=1);table(headers,rows(vf))
    def figure(path,caption,width=6.7):
        pp=doc.add_paragraph();pp.alignment=WD_ALIGN_PARAGRAPH.CENTER;pp.paragraph_format.keep_with_next=True;pp.add_run().add_picture(str(path),width=Inches(width))
        pp=doc.add_paragraph(caption);pp.alignment=WD_ALIGN_PARAGRAPH.CENTER
        for run in pp.runs:run.font.italic=True
    figure(out/"heldout_curves.png","Figure 5.1. Held-out precision-recall and ROC curves.")
    figure(out/"confusion_matrices.png","Figure 5.2. Actual confusion matrices at the primary operating point.",5.7)
    doc.add_heading("5.4 Explainability",level=1);doc.add_paragraph(explain)
    figure(b/"shap_importance.png","Figure 5.3. Isolation Forest feature impact on raw expected path length.",5.8)
    figure(out/"lstm_learning_curve.png","Figure 5.4. Measured LSTM reconstruction training loss.",5.8)
    doc.add_heading("5.5 Model and study limitations",level=1);doc.add_paragraph(limitations)
    doc.add_heading("5.6 Reproducibility",level=1);doc.add_paragraph("Evidence: final_verified_metrics.csv, final_verified_threshold_tradeoffs.csv, combined_test_predictions.csv, baseline and LSTM manifests, split manifest, saved fitted models and generated plots. Dataset SHA-256: "+manifest["dataset_sha256"])
    doc.save(out/"THESIS_RESULTS_FINAL.docx")
    print(m.to_string());print("Verified metrics and report saved to",out)
if __name__=="__main__":main()

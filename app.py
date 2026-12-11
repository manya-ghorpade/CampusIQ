import json
import pandas as pd
import plotly.express as px
import streamlit as st
from database.db import initialize, connect, frame
from services.upload_service import read_upload, validate_frame
from agents.supervisor import run_workflow
from config.settings import DATABASE_PATH, MAX_UPLOAD_MB

st.set_page_config(page_title="Placement Intelligence",page_icon="🎓",layout="wide")
initialize()
st.markdown("<style>.block-container{padding-top:1.5rem}.metric-card{background:#f3f6fb;border-radius:12px;padding:16px}</style>",unsafe_allow_html=True)
st.sidebar.title("🎓 Placement Intelligence")
page=st.sidebar.radio("Workspace",["Overview","Data Upload","Autonomous Analytics","Student Search","Placement Prediction","Historical Analytics","Reports"])
st.sidebar.caption("Campus placement intelligence · SQLite + schema-aware analytics")
df=frame();

def snapshots():
    with connect() as c: return pd.read_sql_query("SELECT * FROM daily_analytics ORDER BY snapshot_date",c)
def uploads():
    with connect() as c: return pd.read_sql_query("SELECT * FROM upload_history ORDER BY uploaded_at DESC LIMIT 30",c)

def show_analytics_facts(facts):
    placement=facts.get("placement",{}); salary=facts.get("salary",{})
    a,b,c,d=st.columns(4)
    a.metric("Students in analysis",facts.get("row_count",0))
    b.metric("Placed",placement.get("placed","—"))
    c.metric("Placement rate",f"{placement['rate_percent']:.1f}%" if "rate_percent" in placement else "—")
    d.metric("Mean recorded salary",f"{salary['mean']:,.0f}" if salary.get("mean") is not None else "—")
    if facts.get("by_specialisation"):
        st.markdown("**Placement by specialisation**")
        st.dataframe(pd.DataFrame(facts["by_specialisation"]),use_container_width=True,hide_index=True)
    if facts.get("work_experience"):
        st.markdown("**Placement by work experience**")
        st.dataframe(pd.DataFrame([{"Work experience":k,**v} for k,v in facts["work_experience"].items()]),use_container_width=True,hide_index=True)
    if facts.get("previous_snapshot"):
        st.caption(f"Previous snapshot: {facts['previous_snapshot']['total_students']} students · {facts['previous_snapshot']['placement_rate']:.1f}% placed · change {facts.get('placement_change_pp',0):+.1f} percentage points")

def show_report(report):
    st.caption(f"Trigger: {report.get('trigger','')} · {report.get('planner_note','')}")
    st.subheader("Calculated results")
    show_analytics_facts(report.get("calculated_facts",{}))
    for heading,key in (("Key findings","findings"),("Investigations performed","investigations"),("Recommendations","recommendations"),("Data limitations","limitations")):
        values=report.get(key,[])
        st.subheader(heading)
        if key=="investigations" and values:
            for item in values:
                with st.expander(item.get("tool","Investigation").replace("_"," ").title()):
                    result=item.get("result")
                    if isinstance(result,dict): st.dataframe(pd.DataFrame([{"Measure":k,"Result":str(v)} for k,v in result.items()]),hide_index=True,use_container_width=True)
                    elif isinstance(result,list): st.dataframe(pd.DataFrame(result),hide_index=True,use_container_width=True)
                    else: st.write(result if result is not None else "No matching field was available.")
        elif values:
            for value in values: st.markdown(f"- {value}")
        else: st.caption("None recorded.")

if page=="Overview":
    st.title("Placement overview")
    if df.empty: st.info("No student data is loaded yet. Import the Kaggle CSV or an institutional file on Data Upload.")
    else:
        status=next((c for c in df.columns if str(c).lower() in ("status","placement_status")),None); salary=next((c for c in df.columns if str(c).lower()=="salary"),None)
        placed=int(df[status].astype(str).str.lower().eq("placed").sum()) if status else 0
        snap=snapshots(); latest= snap.iloc[-1] if not snap.empty else None
        a,b,c,d,e=st.columns(5); a.metric("Students",len(df)); b.metric("Placed",placed); c.metric("Unplaced",len(df)-placed); d.metric("Placement rate",f"{placed/len(df):.1%}" if len(df) and status else "—"); e.metric("Average salary",f"{pd.to_numeric(df[salary],errors='coerce').dropna().mean():,.0f}" if salary and pd.to_numeric(df[salary],errors='coerce').notna().any() else "—")
        left,right=st.columns(2)
        if status: left.plotly_chart(px.pie(df,names=status,title="Placement distribution",color_discrete_sequence=["#234a78","#77a6d2"]),use_container_width=True)
        group=next((x for x in df.columns if str(x).lower() in ("specialisation","specialization","degree_t","branch")),None)
        if group and status:
            z=df.assign(_placed=df[status].astype(str).str.lower().eq("placed")).groupby(group)._placed.mean().mul(100).reset_index(name="Placement rate (%)"); right.plotly_chart(px.bar(z,x=group,y="Placement rate (%)",title="Placement rate by available specialisation",color_discrete_sequence=["#234a78"]),use_container_width=True)
        if salary: st.plotly_chart(px.histogram(df,x=salary,title="Recorded salary distribution",color_discrete_sequence=["#426f9e"]),use_container_width=True)
        if not snap.empty: st.plotly_chart(px.line(snap,x="snapshot_date",y="placement_rate",markers=True,title="Historical placement rate"),use_container_width=True)
        st.caption("Charts use records currently stored in the local database. Unavailable fields are omitted.")
elif page=="Data Upload":
    st.title("Data upload")
    st.write("Incremental updates insert new IDs and revise matching records. Full snapshot treats the upload as the complete set for analysis, but missing students are retained in the database.")
    mode=st.radio("Import mode",["incremental","full_snapshot"],horizontal=True,format_func=lambda x:"Incremental update" if x=="incremental" else "Full snapshot (no deletion)")
    file=st.file_uploader("Choose CSV or Excel",type=["csv","xlsx"])
    if file:
        st.caption(f"{file.name} · {file.size/1024:.1f} KB")
        if file.size>MAX_UPLOAD_MB*1024*1024: st.error(f"Files must be {MAX_UPLOAD_MB} MB or smaller.")
        else:
            try:
                preview=read_upload(file.name,file); st.dataframe(preview.head(20),use_container_width=True); errs,mapping=validate_frame(preview); st.write("Detected fields:",mapping)
                if errs:
                    for err in errs: st.error(err)
                if st.button("Validate and import",type="primary",disabled=bool(errs)):
                    workflow=run_workflow("upload",dataframe=preview,filename=file.name,file_size=file.size,mode=mode)
                    result=workflow.get("agent_output",{}).get("upload",{})
                    if result.get("ok"):
                        st.success(f"Import complete · {result['inserted']} inserted · {result['updated']} updated.")
                        if workflow.get("workflow_status")=="partial_failure":
                            st.error("The upload was saved, but automatic analytics failed.")
                            st.caption(workflow.get("analytics_error") or workflow.get("agent_output",{}).get("analytics_error",""))
                        else: st.info("Automatic analytics completed.")
                        report=workflow.get("agent_output",{}).get("analytics_report")
                        if report: show_report(report)
                    else:
                        st.error("Import failed; database changes were not applied.")
                        st.write(result.get("errors",[workflow.get("error_message","Workflow failed.")]))
            except Exception as e: st.error(f"Could not read file: {e}")
    st.subheader("Recent uploads"); st.dataframe(uploads(),use_container_width=True,hide_index=True)
elif page=="Autonomous Analytics":
    st.title("Autonomous analytics agent")
    if st.button("Run a fresh analysis"):
        state=run_workflow("analytics")
        st.session_state["manual_report"]=state.get("agent_output",{}).get("analytics_report")
        st.session_state["manual_analytics_error"]=state.get("error_message") or state.get("analytics_error")
    latest_state=run_workflow("latest_report")
    report=st.session_state.get("manual_report") or latest_state.get("agent_output",{}).get("analytics_report")
    if st.session_state.get("manual_analytics_error"):
        st.error("Analytics could not be completed: " + st.session_state["manual_analytics_error"])
    if report:
        show_report(report)
        st.info("Facts are calculated from stored records. LLM planning is optional; if Ollama is offline, deterministic schema-aware analyses remain available.")
    else: st.info("An automatic report will appear after the first successful upload.")
elif page=="Student Search":
    st.title("Student search")
    st.caption("Llama 3.2 interprets natural-language searches as validated filters when Ollama responds; local rules are the offline fallback.")
    query=st.text_input("Describe the students you want to find",placeholder="Find students with work experience who are placed")
    if st.button("Search",type="primary"):
        try:
            state=run_workflow("search",query=query)
            if state.get("workflow_status")=="completed": st.session_state["search_results"]=state.get("agent_output",{}).get("search_results",[])
            else: st.error(state.get("error_message","Search workflow failed."))
        except Exception as e: st.error(str(e))
    results=st.session_state.get("search_results")
    if results is not None: st.dataframe(pd.DataFrame(results).drop(columns=["payload"],errors="ignore"),use_container_width=True,hide_index=True)
    with st.expander("Structured filters"):
        if not df.empty:
            fields=list(df.columns); field=st.selectbox("Field",fields); op=st.selectbox("Operator",["eq","contains","gt","gte"]); value=st.text_input("Value")
            if st.button("Apply filter"):
                try:
                    state=run_workflow("search",filters=[{"field":field,"op":op,"value":float(value) if op in ("gt","gte") else value}])
                    if state.get("workflow_status")=="completed": st.dataframe(pd.DataFrame(state.get("agent_output",{}).get("search_results",[])).drop(columns=["payload"],errors="ignore"),use_container_width=True)
                    else: st.error(state.get("error_message","Search workflow failed."))
                except Exception as e: st.error(str(e))
elif page=="Placement Prediction":
    st.title("Placement prediction")
    if st.button("Train / evaluate Random Forest",type="primary"):
        try:
            state=run_workflow("prediction",action="train")
            if state.get("workflow_status")=="completed": st.session_state["model_metrics"]=state.get("agent_output",{}).get("prediction_result")
            else: st.error(state.get("error_message","Training workflow failed."))
        except Exception as e: st.error(f"Training unavailable: {e}")
    m=st.session_state.get("model_metrics")
    if m:
        st.caption(f"Holdout evaluation · {m['test_size']} test records · majority-class baseline {m['baseline_accuracy']:.1%}")
        metric_cols=st.columns(5)
        for col,label,key in zip(metric_cols,["Accuracy","Balanced accuracy","Macro precision","Macro recall","Macro F1"],["accuracy","balanced_accuracy","precision_macro","recall_macro","f1_macro"]):
            col.metric(label,f"{m[key]:.1%}")
        with st.expander("Training class distribution"):
            st.dataframe(pd.DataFrame([{"Outcome":label,"Records":count} for label,count in m["class_distribution"].items()]),hide_index=True,use_container_width=True)
        st.subheader("Confusion matrix")
        matrix=pd.DataFrame(m["confusion_matrix"],index=m["labels"],columns=m["labels"]); matrix.index.name="Actual outcome"; matrix.columns.name="Predicted outcome"
        st.dataframe(matrix,use_container_width=True)
        st.caption("Rows are actual outcomes; columns are model predictions.")
        st.subheader("Feature importance")
        importance=pd.DataFrame([{"Feature":k.replace("num__","").replace("cat__","").replace("_"," "),"Importance":v} for k,v in m.get("feature_importance",{}).items()]).sort_values("Importance")
        if not importance.empty: st.plotly_chart(px.bar(importance,x="Importance",y="Feature",orientation="h",title="Relative contribution used by the fitted forest",color_discrete_sequence=["#315A82"]),use_container_width=True)
        st.caption("Importance describes how the model used each input; it does not show that a feature causes placement. Holdout scores are estimates and may vary with another split.")
    if not df.empty:
        model_path="data/models/placement_model.joblib"
        try:
            import os
            if os.path.exists(model_path):
                import joblib; features=joblib.load(model_path)["features"]
                with st.form("predict"):
                    vals={}
                    for col in features:
                        if pd.api.types.is_numeric_dtype(df[col]): vals[col]=st.number_input(col,value=float(pd.to_numeric(df[col],errors="coerce").median()))
                        else: vals[col]=st.selectbox(col,sorted(df[col].dropna().astype(str).unique()))
                    go=st.form_submit_button("Estimate placement outcome")
                if go:
                    state=run_workflow("prediction",action="predict",features=vals)
                    if state.get("workflow_status")!="completed":
                        st.error(state.get("error_message","Prediction workflow failed.")); st.stop()
                    result=state.get("agent_output",{}).get("prediction_result",{})
                    st.success(f"Estimated outcome: {result['prediction']}")
                    if result.get("probabilities"):
                        prob_cols=st.columns(len(result["probabilities"]))
                        for col,(outcome,probability) in zip(prob_cols,result["probabilities"].items()): col.metric(f"Estimated {outcome.lower()} probability",f"{probability:.1%}")
                    st.caption(result["note"])
        except Exception as e: st.warning(f"Prediction form unavailable: {e}")
elif page=="Historical Analytics":
    st.title("Historical analytics")
    s=snapshots()
    if s.empty: st.info("No snapshots recorded yet.")
    else:
        st.plotly_chart(px.line(s,x="snapshot_date",y="placement_rate",markers=True,title="Placement rate by successful upload"),use_container_width=True)
        st.dataframe(s,hide_index=True,use_container_width=True)
        with connect() as c: h=pd.read_sql_query("SELECT upload_id,filename,uploaded_at,upload_status,inserted_count,updated_count FROM upload_history ORDER BY uploaded_at DESC",c)
        st.subheader("Upload timeline"); st.dataframe(h,hide_index=True,use_container_width=True)
elif page=="Reports":
    st.title("Analytics reports")
    with connect() as c: reports=pd.read_sql_query("SELECT report_id,upload_id,generated_at,status,report_content FROM analytics_reports ORDER BY generated_at DESC",c)
    if reports.empty: st.info("No reports available yet.")
    else:
        for _,r in reports.iterrows():
            with st.expander(f"Report #{r.report_id} · upload {r.upload_id} · {r.generated_at}"):
                obj=json.loads(r.report_content); show_report(obj); st.download_button("Download report JSON",r.report_content,file_name=f"placement_report_{r.report_id}.json",mime="application/json",key=f"rep{r.report_id}")

import json
import pandas as pd
import plotly.express as px
import streamlit as st
from database.db import initialize, connect, frame
from services.upload_service import read_upload, validate_frame
from agents.supervisor import run_workflow
from config.settings import DATABASE_PATH, MAX_UPLOAD_MB
from ml.train_model import (
    activate_model_version,
    adopt_legacy_model,
    load_model_management_info,
    load_pinned_feature_metadata,
    rollback_active_model,
)
from utils.analytics_display import analytics_status_label
from utils.search_ui_state import run_student_search_attempt
from utils.student_search_display import format_student_search_results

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

def _flatten_result(value,prefix=""):
    rows=[]
    if isinstance(value,dict):
        for key,item in value.items(): rows.extend(_flatten_result(item,f"{prefix} / {key}" if prefix else str(key)))
    elif isinstance(value,list):
        if value and all(isinstance(item,dict) for item in value):
            for index,item in enumerate(value): rows.extend(_flatten_result(item,f"{prefix} [{index+1}]"))
        else:
            rows.append((prefix,"; ".join(map(str,value))))
    else:
        rows.append((prefix,str(value)))
    return rows

def show_analytics_facts(facts,analyses=None):
    placement=facts.get("placement",{}); salary=facts.get("salary",{})
    analyses=analyses or []
    if salary.get("mean") is None:
        salary_result=next((x.get("calculated_values",{}) for x in analyses if x.get("tool")=="analyse_salary" and x.get("execution_status")=="completed"),{})
        salary={"mean":salary_result.get("mean")}
    a,b,c,d=st.columns(4)
    a.metric("Students in analysis",facts.get("row_count",0))
    b.metric("Placed",placement.get("placed","—"))
    c.metric("Placement rate",f"{placement['rate_percent']:.1f}%" if placement.get("rate_percent") is not None else "—")
    d.metric("Mean recorded salary",f"{salary['mean']:,.0f}" if salary.get("mean") is not None else "—")
    if facts.get("previous_snapshot"):
        st.caption(f"Previous snapshot: {facts['previous_snapshot']['total_students']} students · {facts['previous_snapshot']['placement_rate']:.1f}% placed · change {facts.get('placement_change_pp',0):+.1f} percentage points")

def show_report(report):
    llm=report.get("llm",{})
    status_label=analytics_status_label(report)
    if report.get("status") in {"failed","error"}: st.error(status_label)
    elif report.get("status")=="completed_with_warnings": st.warning(status_label)
    else: st.success(status_label)
    st.caption(f"Trigger: {report.get('trigger','')}")
    if llm:
        planning="Ollama planning" if llm.get("planning_used") else "deterministic planning fallback"
        review="Ollama review" if llm.get("review_used") else "deterministic or unavailable review"
        st.caption(f"Configured model: {llm.get('configured_model','unknown')} · {planning} · {review}")
        for reason in llm.get("fallback_reasons",[]): st.caption(reason)
    if report.get("executive_summary"): st.write(report["executive_summary"])
    st.subheader("Calculated results")
    analyses=report.get("executed_analyses",report.get("investigations",[]))
    show_analytics_facts(report.get("calculated_facts",{}),analyses)
    plan=report.get("analysis_plan",[])
    st.subheader("Planned analyses")
    if plan:
        if isinstance(plan[0],dict):
            st.dataframe(pd.DataFrame([{k:item.get(k) for k in ("tool","question","reason","priority","selected_by","round")} for item in plan]),use_container_width=True,hide_index=True)
        else:
            for item in plan: st.markdown(f"- {item}")
    else: st.caption("No additional analyses were selected.")
    st.subheader("Executed analyses")
    if analyses:
        for item in analyses:
            label=item.get("tool","Analysis").replace("_"," ").title()
            with st.expander(f"{label} · {item.get('execution_status','completed').replace('_',' ').title()} · n={item.get('sample_size',0)}"):
                st.write(item.get("question",""))
                if item.get("reason"): st.caption(f"Selection reason: {item['reason']} · selected by {item.get('selected_by','unknown')} · round {item.get('round',0)}")
                values=item.get("calculated_values",item.get("result"))
                if isinstance(values,(dict,list)):
                    rows=_flatten_result(values)
                    if rows: st.dataframe(pd.DataFrame(rows,columns=["Measure","Calculated value"]),use_container_width=True,hide_index=True)
                elif values is not None: st.write(values)
                else: st.caption("No calculated values were returned.")
                if item.get("group_sizes"): st.caption("Group sizes: " + ", ".join(f"{k}: {v}" for k,v in item["group_sizes"].items()))
                for limit in item.get("limitations",[]): st.caption(f"Limitation: {limit}")
    else: st.caption("No analyses were executed.")
    followups=report.get("follow_up_investigations",[x for x in analyses if x.get("round",0)>0])
    st.subheader("Follow-up investigations")
    if followups:
        for item in followups: st.markdown(f"- **{item.get('tool','Investigation').replace('_',' ').title()}** — {item.get('reason','No reason recorded.')}")
    else: st.caption("No follow-up investigations were selected.")
    reviews=report.get("review_history",[])
    if reviews:
        st.subheader("Result review")
        for review in reviews:
            st.markdown(f"- **Round {review.get('round',0)} · {review.get('review_status','reviewed').replace('_',' ').title()}** — {review.get('reason','')}")
            if review.get("unanswered_questions"): st.caption("Open questions: " + "; ".join(review["unanswered_questions"]))
    st.subheader("Key findings")
    findings=report.get("findings",[])
    for finding in findings:
        if isinstance(finding,dict):
            st.markdown(f"- **{finding.get('finding','Finding')}** {finding.get('evidence','')}")
            st.caption(f"Interpretation: {finding.get('interpretation','')} · Limitation: {finding.get('limitation','')}")
        else: st.markdown(f"- {finding}")
    if not findings: st.caption("No findings could be generated from the available calculations.")
    st.subheader("Recommendations")
    for item in report.get("recommendations",[]):
        if isinstance(item,dict): st.markdown(f"- {item.get('recommendation','')}  \n  Evidence: {item.get('evidence','')}")
        else: st.markdown(f"- {item}")
    if not report.get("recommendations"): st.caption("No targeted recommendations were supported by the completed analyses.")
    st.subheader("Data limitations")
    for item in report.get("limitations",[]): st.markdown(f"- {item}")
    if report.get("execution_summary"): st.caption(f"Execution: {report['execution_summary'].get('completed',0)} completed · {report['execution_summary'].get('failed',0)} failed · {report['execution_summary'].get('follow_up_rounds',0)} review round(s)")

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
                        if workflow.get("workflow_status") in {"partial_failure","failed"}:
                            st.error("The upload was saved, but automatic analytics failed.")
                            st.caption(workflow.get("analytics_error") or workflow.get("agent_output",{}).get("analytics_error",""))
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
        st.caption("The status above identifies whether Ollama planning and review ran or deterministic fallback handled either step.")
    else: st.info("An automatic report will appear after the first successful upload.")
elif page=="Student Search":
    st.title("Student search")
    st.caption("Llama 3.2 interprets natural-language searches as validated filters when Ollama responds; local rules are the offline fallback.")
    query=st.text_input("Describe the students you want to find",placeholder="Find students with work experience who are placed")
    if st.button("Search",type="primary"):
        try:
            state=run_student_search_attempt(st.session_state,run_workflow,"search",query=query)
            if state.get("workflow_status")=="completed":
                output=state.get("agent_output",{})
                st.session_state["search_results"]=output.get("search_results",[])
                st.session_state["search_metadata"]=output.get("search_metadata",{})
            else: st.error(state.get("error_message","Search workflow failed."))
        except Exception as e: st.error(str(e))
    results=st.session_state.get("search_results")
    metadata=st.session_state.get("search_metadata",{})
    if results is not None:
        if metadata.get("action")=="count": st.metric("Matching students",metadata.get("total",0))
        else:
            st.caption(f"{metadata.get('total',len(results))} matching student(s) · interpretation: {metadata.get('interpretation_source','legacy')}")
            if metadata.get("filters"): st.caption("Validated filters: " + json.dumps(metadata["filters"],ensure_ascii=False))
            display_results=format_student_search_results(results)
            if display_results.empty: st.info("No students matched this search.")
            else: st.dataframe(display_results,use_container_width=True,hide_index=True)
    with st.expander("Structured filters"):
        if not df.empty:
            fields=list(df.columns); field=st.selectbox("Field",fields); op=st.selectbox("Operator",["eq","contains","gt","gte"]); value=st.text_input("Value")
            if st.button("Apply filter"):
                try:
                    state=run_student_search_attempt(st.session_state,run_workflow,"search",filters=[{"field":field,"op":op,"value":float(value) if op in ("gt","gte") else value}])
                    if state.get("workflow_status")=="completed":
                        output=state.get("agent_output",{})
                        st.session_state["search_results"]=output.get("search_results",[])
                        st.session_state["search_metadata"]=output.get("search_metadata",{})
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
        if m.get("model_status")=="candidate":
            st.info(f"Validated model candidate {m.get('model_id')} was saved. Activate it in Model Management before it becomes the active prediction model.")
        st.caption(f"Holdout evaluation · {m['test_size']} test records · test-set majority-class baseline {m['baseline_accuracy']:.1%}")
        metric_cols=st.columns(5)
        for col,label,key in zip(metric_cols,["Accuracy","Balanced accuracy","Macro precision","Macro recall","Macro F1"],["accuracy","balanced_accuracy","precision_macro","recall_macro","f1_macro"]):
            col.metric(label,f"{m[key]:.1%}")
        with st.expander("Eligible dataset class distribution"):
            distribution=m.get("eligible_class_distribution",m.get("class_distribution",{}))
            st.dataframe(pd.DataFrame([{"Outcome":label,"Records":count} for label,count in distribution.items()]),hide_index=True,use_container_width=True)
            if m.get("training_class_distribution") or m.get("test_class_distribution"):
                st.caption("Training and holdout partitions")
                st.dataframe(pd.DataFrame([
                    {"Outcome":label,"Training records":m.get("training_class_distribution",{}).get(label,0),"Test records":m.get("test_class_distribution",{}).get(label,0)}
                    for label in m.get("labels",[])
                ]),hide_index=True,use_container_width=True)
        if m.get("per_class_metrics"):
            st.subheader("Per-class holdout metrics")
            st.dataframe(pd.DataFrame([
                {"Outcome":label,"Precision":values["precision"],"Recall":values["recall"],"F1":values["f1"],"Test support":values["support"]}
                for label,values in m["per_class_metrics"].items()
            ]),hide_index=True,use_container_width=True)
        st.subheader("Confusion matrix")
        matrix=pd.DataFrame(m["confusion_matrix"],index=m["labels"],columns=m["labels"]); matrix.index.name="Actual outcome"; matrix.columns.name="Predicted outcome"
        st.dataframe(matrix,use_container_width=True)
        st.caption("Rows are actual outcomes; columns are model predictions.")
        st.subheader("Exploratory impurity-based feature importance")
        importance=pd.DataFrame([{"Feature":k.replace("num__","").replace("cat__",""),"Importance":v} for k,v in m.get("feature_importance",{}).items()]).sort_values("Importance")
        if not importance.empty: st.plotly_chart(px.bar(importance,x="Importance",y="Feature",orientation="h",title="Exploratory Random Forest impurity importance",color_discrete_sequence=["#315A82"]),use_container_width=True)
        if m.get("feature_importance_error"):
            st.warning(m["feature_importance_error"])
        st.caption(m.get("feature_importance_note","Importance is exploratory and does not establish causation."))
        st.caption("Holdout metrics are estimates from records kept separate during evaluation. The deployment model is fitted afterward on all eligible records; its training fit is not test performance.")
    st.subheader("Model Management")
    management={"active":None,"versions":[]}
    active_info=None
    active_id=None
    try:
        management=load_model_management_info()
        active_info=management.get("active")
        active_id=active_info.get("active_model_id") if active_info and active_info.get("ok") else None
        if active_info:
            active_columns=st.columns(4)
            active_columns[0].metric("Active model ID",active_info.get("active_model_id","unknown"))
            active_columns[1].metric("Integrity", "Valid" if active_info.get("ok") else "Failed")
            metadata=active_info.get("metadata") or {}
            active_columns[2].metric("Training rows",metadata.get("training_rows","unknown"))
            active_columns[3].metric("Model type",metadata.get("model_type","unknown"))
            st.caption(f"Trained: {metadata.get('trained_at_utc','unknown')} · Activated: {active_info.get('activated_at_utc','unknown')}")
            if not active_info.get("ok"):
                st.error(active_info.get("message","Active model integrity check failed."))
            if metadata.get("evaluation_metrics"):
                em=metadata["evaluation_metrics"]
                st.caption(f"Saved holdout metrics · accuracy {em.get('accuracy',0):.1%} · balanced accuracy {em.get('balanced_accuracy',0):.1%} · macro F1 {em.get('f1_macro',0):.1%}")
        versions=management.get("versions",[])
        if versions:
            st.dataframe(pd.DataFrame([
                {"Model ID":item["model_id"],"Status":item["status"],"Active":item["active"],"Integrity":item["integrity"],"Trained UTC":item["trained_at_utc"],"Type":item["model_type"],"Training rows":item["training_rows"]}
                for item in versions
            ]),hide_index=True,use_container_width=True)
        legacy_pending=next((item for item in versions if item["model_id"]=="legacy-unregistered"),None)
        if legacy_pending:
            st.warning("A legacy model is present but has not been read or enrolled. Enrollment copies it to a version file, verifies its checksum, then validates it as a trusted local joblib artifact; the original file is preserved.")
            trust_legacy=st.checkbox("I trust this existing local model artifact and want to enroll it",key="trust_legacy_model")
            if st.button("Validate and migrate legacy model",disabled=not trust_legacy,key="migrate_legacy_model"):
                try:
                    migrated_id=adopt_legacy_model()
                    if migrated_id:
                        st.session_state["prediction_model_id"]=migrated_id
                        st.success(f"Legacy model enrolled as {migrated_id}.")
                        st.rerun()
                    else:
                        st.error("No legacy model artifact was found.")
                except Exception as migration_error:
                    st.error(f"Legacy model validation failed: {migration_error}. The original artifact was left untouched.")
        candidates=[item for item in versions if item["status"]=="available" and item["integrity"]=="valid" and not item["active"]]
        if candidates:
            candidate_ids=[item["model_id"] for item in candidates]
            selected=st.selectbox("Model version to activate",candidate_ids,key="activate_model_id")
            confirm_activate=st.checkbox("I confirm activation of this model version",key="confirm_model_activation")
            if st.button("Activate selected model",disabled=not confirm_activate,key="activate_model_button"):
                manifest=activate_model_version(selected)
                st.session_state["prediction_model_id"]=manifest["model_id"]
                st.success(f"Activated model {manifest['model_id']}.")
                st.rerun()
        if active_info and active_info.get("previous_model_id"):
            confirm_rollback=st.checkbox("I confirm rollback to the previous active model",key="confirm_model_rollback")
            if st.button("Roll back active model",disabled=not confirm_rollback,key="rollback_model_button"):
                manifest=rollback_active_model()
                st.session_state["prediction_model_id"]=manifest["model_id"]
                st.success(f"Rolled back to model {manifest['model_id']}.")
                st.rerun()
    except Exception as e:
        st.error(f"Model management could not read the registry: {e}")

    if active_id and active_info and active_info.get("ok"):
        try:
            if "prediction_model_id" not in st.session_state:
                st.session_state["prediction_model_id"]=active_id
            pinned_model_id=st.session_state["prediction_model_id"]
            if pinned_model_id!=active_id:
                st.warning(f"This prediction form is pinned to model {pinned_model_id}; active model is now {active_id}.")
                if st.button("Use current active model for a new prediction",key="refresh_pinned_model"):
                    st.session_state["prediction_model_id"]=active_id
                    st.rerun()
            features,metadata=load_pinned_feature_metadata(pinned_model_id)
            with st.form(f"predict-{pinned_model_id}"):
                vals={}
                for name in features:
                    spec=metadata.get(name,{})
                    if spec.get("type")=="number":
                        default=float(spec.get("default",0.0))
                        options={"min_value":0.0,"max_value":100.0,"step":0.1} if name.strip().lower().endswith("_p") else {"step":0.1}
                        vals[name]=st.number_input(name,value=min(100.0,max(0.0,default)) if name.strip().lower().endswith("_p") else default,**options)
                    else:
                        categories=spec.get("categories",[])
                        if categories:
                            vals[name]=st.selectbox(name,categories,index=categories.index(spec["default"]) if spec.get("default") in categories else 0)
                        else:
                            vals[name]=st.text_input(name)
                go=st.form_submit_button("Estimate placement outcome")
            if go:
                state=run_workflow("prediction",action="predict",features=vals,model_id=pinned_model_id)
                if state.get("workflow_status")!="completed":
                    st.error(state.get("error_message","Prediction workflow failed.")); st.stop()
                result=state.get("agent_output",{}).get("prediction_result",{})
                st.success(f"Estimated outcome: {result['prediction']}")
                for warning in result.get("warnings",[]): st.warning(warning)
                if result.get("model_scores"):
                    score_cols=st.columns(len(result["model_scores"]))
                    for col,(outcome,score) in zip(score_cols,result["model_scores"].items()): col.metric(f"Model score · {outcome}",f"{score:.1%}")
                    st.caption("Scores are uncalibrated Random Forest outputs, not actual placement chances.")
                st.caption(result["note"])
        except Exception as e: st.warning(f"Prediction form unavailable: {e}")
    elif not active_id:
        st.info("Select and activate a validated model version in Model Management to enable placement estimates.")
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

import json, re, sqlite3
from datetime import datetime, timezone
from database.db import connect, frame
from config.settings import MAX_ANALYTICS_INVESTIGATIONS, OLLAMA_BASE_URL, OLLAMA_MODEL

def analytics_tools(data, history):
    cols={str(c).lower():c for c in data.columns}; out={"schema":[str(c) for c in data.columns],"row_count":int(len(data)),"available_analyses":[]}
    status=next((cols[x] for x in ("status","placement_status") if x in cols),None)
    if status:
        placed=data[status].astype(str).str.lower().eq("placed"); out["placement"]={"placed":int(placed.sum()),"unplaced":int((~placed).sum()),"rate_percent":round(float(placed.mean()*100),2) if len(data) else 0}; out["available_analyses"].append("placement_summary")
    salary=cols.get("salary")
    if salary:
        vals=__import__('pandas').to_numeric(data[salary],errors="coerce").dropna(); out["salary"]={"count":int(len(vals)),"mean":round(float(vals.mean()),2) if len(vals) else None,"median":round(float(vals.median()),2) if len(vals) else None}
    spec=next((cols[x] for x in ("specialisation","specialization","degree_t","branch") if x in cols),None)
    if spec and status:
        t=data.assign(_placed=data[status].astype(str).str.lower().eq("placed")).groupby(spec,dropna=False)._placed.agg(["sum","count"]); out["by_specialisation"]=[{"group":str(i),"placed":int(r["sum"]),"total":int(r["count"]),"rate_percent":round(float(r["sum"]/r["count"]*100),2)} for i,r in t.iterrows()]; out["available_analyses"].append("specialisation")
    if status and any("work" in c.lower() for c in data.columns):
        w=next(c for c in data.columns if "work" in str(c).lower()); out["work_experience"]={str(k):{"total":int(len(g)),"placement_rate":round(float(g[status].astype(str).str.lower().eq("placed").mean()*100),2)} for k,g in data.groupby(w,dropna=False)}; out["available_analyses"].append("work_experience")
    if history: out["previous_snapshot"]={"placement_rate":history[-1]["placement_rate"],"total_students":history[-1]["total_students"]}; out["placement_change_pp"]=round(out.get("placement",{}).get("rate_percent",0)-history[-1]["placement_rate"],2)
    return out

def _llm_plan(context, completed=None, limit=None):
    """Ask Ollama for bounded tool names only; invalid outputs are ignored."""
    try:
        import requests
        base=OLLAMA_BASE_URL.rstrip("/")
        requests.get(base+"/api/tags",timeout=0.5).raise_for_status()
        allow={"analyse_specialisation","analyse_work_experience","analyse_salary","compare_history","detect_anomalies"}-set(completed or [])
        r=requests.post(base+"/api/generate",json={"model":OLLAMA_MODEL,"stream":False,"format":"json","prompt":"Review the calculated facts and any previous investigation results. Decide whether a further useful analysis is warranted. Return JSON {tools:[...],reason:string}. Choose only from this remaining allowlist: "+json.dumps(sorted(allow))+". Return an empty tools list when no further investigation is useful. Do not calculate facts. Context: "+json.dumps(context,default=str)},timeout=(2,20))
        r.raise_for_status(); obj=json.loads(r.json().get("response","{}")); allow={"analyse_specialisation","analyse_work_experience","analyse_salary","compare_history","detect_anomalies"}
        return [x for x in obj.get("tools",[]) if x in allow and x not in set(completed or [])][:max(0,limit if limit is not None else MAX_ANALYTICS_INVESTIGATIONS)], obj.get("reason","Ollama selected available analyses")
    except Exception as e: return [], f"Ollama unavailable; deterministic schema-aware analysis used ({type(e).__name__})."

def _available_tools(facts):
    tools=[]
    if facts.get("previous_snapshot"): tools.append("compare_history")
    if facts.get("by_specialisation"): tools.append("analyse_specialisation")
    if facts.get("work_experience"): tools.append("analyse_work_experience")
    if facts.get("salary",{}).get("count"): tools.append("analyse_salary")
    if facts.get("row_count"): tools.append("detect_anomalies")
    return tools

def _offline_plan(facts, completed, limit):
    """Choose real analyses from the fields/results already calculated locally."""
    return [name for name in _available_tools(facts) if name not in completed][:max(0,limit)]

def execute_analysis_tool(name, data, facts, history):
    """Dispatch an allowlisted, application-owned analytical operation."""
    if name=="analyse_specialisation": result=facts.get("by_specialisation")
    elif name=="analyse_work_experience": result=facts.get("work_experience")
    elif name=="analyse_salary": result=facts.get("salary")
    elif name=="compare_history": result={"previous_snapshot":facts.get("previous_snapshot"),"placement_change_pp":facts.get("placement_change_pp")}
    elif name=="detect_anomalies":
        id_col=next((c for c in data.columns if str(c).lower() in ("student_id","id","sl_no","serial_no")),None)
        dup=data.loc[data[id_col].astype(str).duplicated(keep=False),id_col].astype(str).unique().tolist() if id_col else []
        result={"missing_values":{str(c):int(n) for c,n in data.isna().sum().items() if n},"duplicate_identifiers":dup}
    else: raise ValueError("Unsupported analytics tool")
    return {"tool":name,"result":result}

def run_analytics(upload_id=None, db_path=None, automatic=False):
    data=frame(db_path)
    with connect(db_path) as conn:
        history=[dict(r) for r in conn.execute("SELECT * FROM daily_analytics ORDER BY snapshot_id")]
    facts=analytics_tools(data,history[:-1] if upload_id and history else history)
    available=_available_tools(facts)
    executed=[]; selected=[]; reasons=[]; planner_context={"calculated_facts":facts,"previous_investigations":[],"available_tools":available}
    for _ in range(MAX_ANALYTICS_INVESTIGATIONS):
        remaining=MAX_ANALYTICS_INVESTIGATIONS-len(executed)
        if remaining<=0: break
        next_tools,note=_llm_plan(planner_context,completed=selected,limit=remaining)
        reasons.append(note)
        if not next_tools and not selected:
            next_tools=_offline_plan(facts,selected,remaining)
            if next_tools:
                reasons.append("Schema-aware investigator selected: " + ", ".join(name.replace("_"," ") for name in next_tools) + ".")
        if not next_tools: break
        selected.extend(next_tools)
        for name in next_tools[:remaining]: executed.append(execute_analysis_tool(name,data,facts,history))
        planner_context={"calculated_facts":facts,"previous_investigations":executed}
    report={"kind":"Autonomous analytics","trigger":"automatic upload" if automatic else "manual","calculated_facts":facts,"analysis_plan":selected,"planner_note":" ".join(dict.fromkeys(reasons)),"investigations":executed,"findings":[],"recommendations":[],"limitations":[]}
    if facts.get("placement"):
        report["findings"].append(f"Calculated placement rate: {facts['placement']['rate_percent']}% ({facts['placement']['placed']} placed of {facts['row_count']}).")
    if "placement_change_pp" in facts: report["findings"].append(f"Change from prior snapshot: {facts['placement_change_pp']:+.2f} percentage points.")
    if facts.get("by_specialisation"):
        best=max(facts["by_specialisation"],key=lambda x:x["rate_percent"]); report["findings"].append(f"Highest observed specialisation placement rate: {best['group']} ({best['rate_percent']}%; n={best['total']}).")
    if facts.get("salary",{}).get("mean") is not None: report["findings"].append(f"Mean recorded salary among rows with salary data: {facts['salary']['mean']:,}.")
    report["recommendations"].append("Use observed subgroup differences to guide review; they describe association and do not establish causation.")
    report["limitations"].append("Results reflect only fields and records currently stored; historical comparisons depend on successful uploads.")
    with connect(db_path) as conn:
        conn.execute("INSERT INTO analytics_reports(upload_id,generated_at,report_content,status) VALUES(?,?,?,?)",(upload_id,datetime.now(timezone.utc).isoformat(),json.dumps(report),"completed"))
    return report

def latest_report(db_path=None):
    with connect(db_path) as conn: row=conn.execute("SELECT * FROM analytics_reports ORDER BY report_id DESC LIMIT 1").fetchone()
    return json.loads(row["report_content"]) if row else None

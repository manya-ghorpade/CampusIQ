import json, sqlite3
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
from database.db import connect, initialize

ALIASES = {
 "student_id": ["student_id", "id", "sl_no", "sl no", "serial no", "serial_number"],
 "student_name": ["student_name", "name", "student name"],
 "placement_status": ["placement_status", "status", "placed", "placement status"],
 "specialisation": ["specialisation", "specialization", "degree_t", "branch"],
 "work_experience": ["work_ex", "work experience", "work_experience"],
 "salary": ["salary", "package", "ctc"]
}
def canonical(value): return str(value).strip().lower().replace("-", " ").replace("_", " ")
def map_columns(df):
    lookup={canonical(c):c for c in df.columns}; result={}
    for key, aliases in ALIASES.items():
        for alias in aliases:
            if canonical(alias) in lookup: result[key]=lookup[canonical(alias)]; break
    return result
def validate_frame(df):
    if df.empty: return ["The file contains no data rows."], map_columns(df)
    mapping=map_columns(df); errors=[]
    if "student_id" not in mapping: errors.append("Required unique identifier missing. Provide student_id, id, or sl_no.")
    if "placement_status" not in mapping: errors.append("Required placement outcome missing. Provide status or placement_status.")
    if "student_id" in mapping:
        ids=df[mapping["student_id"]]
        if ids.isna().any(): errors.append(f"{int(ids.isna().sum())} row(s) have a missing student ID.")
        dup=ids.astype(str).duplicated(keep=False)
        if dup.any(): errors.append(f"Duplicate student IDs: {', '.join(ids[dup].astype(str).unique()[:10])}")
    if "placement_status" in mapping:
        vals=df[mapping["placement_status"]].dropna().astype(str).str.strip().str.lower()
        allowed={"placed","not placed","unplaced","yes","no","true","false"}
        bad=sorted(set(vals)-allowed)
        if bad: errors.append("Unrecognized placement status value(s): " + ", ".join(bad[:10]))
        if df[mapping["placement_status"]].isna().any(): errors.append("Placement status contains missing values.")
    for col in (c for c in df.columns if str(c).lower().endswith("_p") or str(c).lower()=="salary"):
        raw=df[col].dropna().astype(str).str.strip(); invalid=raw.ne("") & pd.to_numeric(raw,errors="coerce").isna()
        if invalid.any(): errors.append(f"Column '{col}' contains {int(invalid.sum())} non-numeric value(s), for example '{raw[invalid].iloc[0]}'.")
    return errors,mapping
def read_upload(name, content):
    suffix=Path(name).suffix.lower()
    if suffix==".csv": return pd.read_csv(content)
    if suffix in (".xlsx", ".xls"): return pd.read_excel(content, engine="openpyxl")
    raise ValueError("Unsupported file type. Upload CSV or XLSX.")
def process_upload(df, filename="upload.csv", mode="incremental", db_path=None, trigger_analytics=True):
    initialize(db_path); errors,mapping=validate_frame(df)
    if errors: return {"ok":False,"errors":errors,"inserted":0,"updated":0,"rejected":len(df)}
    if mode not in ("incremental","full_snapshot"): raise ValueError("Unknown import mode")
    now=datetime.now(timezone.utc).isoformat(); inserted=updated=0
    with connect(db_path) as conn:
        cur=conn.execute("INSERT INTO upload_history(filename,uploaded_at,upload_status,import_mode,rejected_count) VALUES(?,?, 'processing', ?,0)",(Path(filename).name,now,mode))
        upload_id=cur.lastrowid
        try:
            if mode=="full_snapshot":
                # Archive absent students from the current cohort without deleting history.
                conn.execute("UPDATE students SET is_active=0")
            for _, row in df.iterrows():
                payload={str(k): (None if pd.isna(v) else v.item() if hasattr(v,"item") else v) for k,v in row.to_dict().items()}
                sid=str(payload[mapping["student_id"]]).strip()
                status=str(payload[mapping["placement_status"]]).strip()
                if status.lower() in ("yes","true"): status="Placed"
                elif status.lower() in ("no","false","unplaced"): status="Not Placed"
                payload[mapping["placement_status"]]=status
                def value(key): return payload.get(mapping.get(key,"")) if mapping.get(key) else None
                old=conn.execute("SELECT payload FROM students WHERE student_id=?",(sid,)).fetchone()
                if old:
                    before=json.loads(old["payload"]); changes={k:{"from":before.get(k),"to":v} for k,v in payload.items() if before.get(k)!=v}
                    if changes:
                        conn.execute("UPDATE students SET student_name=?,placement_status=?,specialisation=?,work_experience=?,salary=?,payload=?,updated_at=?,is_active=1 WHERE student_id=?",(str(value("student_name")) if value("student_name") is not None else None,status,str(value("specialisation")) if value("specialisation") is not None else None,str(value("work_experience")) if value("work_experience") is not None else None,_number(value("salary")),json.dumps(payload,default=str),now,sid))
                        conn.execute("INSERT INTO student_history(student_id,upload_id,changed_fields,recorded_at) VALUES(?,?,?,?)",(sid,upload_id,json.dumps(changes),now)); updated+=1
                else:
                    conn.execute("INSERT INTO students(student_id,student_name,placement_status,specialisation,work_experience,salary,payload,created_at,updated_at,is_active) VALUES(?,?,?,?,?,?,?,?,?,1)",(sid,str(value("student_name")) if value("student_name") is not None else None,status,str(value("specialisation")) if value("specialisation") is not None else None,str(value("work_experience")) if value("work_experience") is not None else None,_number(value("salary")),json.dumps(payload,default=str),now,now)); inserted+=1
                    conn.execute("INSERT INTO student_history(student_id,upload_id,changed_fields,recorded_at) VALUES(?,?,?,?)",(sid,upload_id,json.dumps({"created":True}),now))
                if old:
                    conn.execute("UPDATE students SET is_active=1 WHERE student_id=?",(sid,))
            stats=conn.execute("SELECT count(*) n, sum(CASE WHEN lower(placement_status)='placed' THEN 1 ELSE 0 END) placed, avg(CASE WHEN salary>0 THEN salary END) salary FROM students WHERE is_active=1").fetchone()
            n=stats["n"] or 0; placed=stats["placed"] or 0
            conn.execute("INSERT INTO daily_analytics(upload_id,snapshot_date,total_students,placed_students,unplaced_students,placement_rate,average_salary) VALUES(?,?,?,?,?,?,?)",(upload_id,now,n,placed,n-placed,100*placed/n if n else 0,stats["salary"]))
            conn.execute("UPDATE upload_history SET upload_status='success',inserted_count=?,updated_count=?,summary=? WHERE upload_id=?",(inserted,updated,json.dumps({"rows":len(df),"schema":list(map(str,df.columns))}),upload_id))
        except Exception as exc:
            conn.rollback()
            conn.execute("INSERT INTO upload_history(filename,uploaded_at,upload_status,import_mode,rejected_count,summary) VALUES(?,?, 'failed', ?,?,?)",(Path(filename).name,now,mode,len(df),str(exc)))
            return {"ok":False,"errors":[f"Import rolled back: {exc}"],"inserted":0,"updated":0,"rejected":len(df)}
    report=None
    if trigger_analytics:
        from services.analytics_service import run_analytics
        report=run_analytics(upload_id,db_path=db_path,automatic=True)
    return {"ok":True,"upload_id":upload_id,"inserted":inserted,"updated":updated,"rejected":0,"report":report}
def _number(v):
    try: return float(v) if v not in (None,"") else None
    except (ValueError,TypeError): return None

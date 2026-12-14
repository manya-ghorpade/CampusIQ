import json
import math
import numbers
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
from database.db import connect, initialize

ALIASES = {
 "student_id": ["student_id", "id", "sl_no", "sl no", "serial no", "serial_number"],
 "student_name": ["student_name", "name", "student name"],
 "placement_status": ["placement_status", "status", "placed", "placement status"],
 "specialisation": ["specialisation", "specialization", "degree_t", "branch"],
 "work_experience": ["workex", "work_ex", "work experience", "work_experience"],
 "salary": ["salary", "package", "ctc"]
}

_STATUS_LABELS = {
 "placed": "Placed", "yes": "Placed", "true": "Placed",
 "not placed": "Not Placed", "unplaced": "Not Placed", "no": "Not Placed", "false": "Not Placed",
}

def canonical(value): return str(value).strip().lower().replace("-", " ").replace("_", " ")


def _is_missing(value):
    if value is None:
        return True
    try:
        missing = pd.isna(value)
        return bool(missing) if not hasattr(missing, "__len__") else False
    except (TypeError, ValueError):
        return False


def _is_blank(value):
    return _is_missing(value) or (isinstance(value, str) and not value.strip())


def _normalize_student_id(value):
    """Use trimmed text IDs; integral numeric IDs lose only a .0 representation."""
    if _is_blank(value):
        return None
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, numbers.Integral):
        return str(int(value))
    if isinstance(value, numbers.Real):
        number = float(value)
        if not math.isfinite(number):
            return None
        if number.is_integer():
            return str(int(number))
        return format(number, ".15g")
    result = str(value).strip()
    return result or None


def _normalize_status(value):
    if _is_blank(value):
        return None
    return _STATUS_LABELS.get(str(value).strip().lower())


def _normalize_work_experience(value):
    if _is_blank(value):
        return None
    cleaned = str(value).strip()
    return {"yes": "Yes", "true": "Yes", "1": "Yes", "no": "No", "false": "No", "0": "No"}.get(cleaned.lower(), cleaned)


def _numeric_columns(df):
    salary_names = {canonical(value) for value in ALIASES["salary"]}
    return [column for column in df.columns if str(column).strip().lower().endswith("_p") or canonical(column) in salary_names]


def _coerce_numeric(value):
    if _is_blank(value):
        return None
    number = float(pd.to_numeric(value, errors="raise"))
    if not math.isfinite(number):
        raise ValueError("value must be finite")
    return number


def _payload_value(value):
    """Explicit blank cells are represented as NULL; omitted columns are not merged."""
    if _is_blank(value):
        return None
    return value.item() if hasattr(value, "item") else value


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
        ids=df[mapping["student_id"]].map(_normalize_student_id)
        missing=ids.isna() | ids.eq("")
        if missing.any(): errors.append(f"{int(missing.sum())} row(s) have a missing, empty, or whitespace-only student ID.")
        dup=ids[~missing].duplicated(keep=False)
        if dup.any(): errors.append(f"Duplicate student IDs after trimming and normalization: {', '.join(ids[~missing][dup].unique()[:10])}")
    if "placement_status" in mapping:
        statuses=df[mapping["placement_status"]]
        missing=statuses.map(_is_blank)
        if missing.any(): errors.append(f"Placement status contains {int(missing.sum())} null, empty, or whitespace-only value(s).")
        bad=sorted({str(value).strip() for value in statuses[~missing] if _normalize_status(value) is None})
        if bad: errors.append("Unrecognized placement status value(s): " + ", ".join(bad[:10]))
    for col in _numeric_columns(df):
        invalid=[]; out_of_range=[]
        for index,value in df[col].items():
            if _is_blank(value):
                continue
            try:
                number=_coerce_numeric(value)
            except (TypeError,ValueError,OverflowError):
                invalid.append(value); continue
            if str(col).strip().lower().endswith("_p") and not 0 <= number <= 100:
                out_of_range.append(value)
        if invalid: errors.append(f"Column '{col}' contains {len(invalid)} non-numeric or non-finite value(s), for example '{invalid[0]}'.")
        if out_of_range: errors.append(f"Percentage column '{col}' must contain values from 0 to 100; found {len(out_of_range)} out-of-range value(s), for example '{out_of_range[0]}'.")
    return errors,mapping


def _prepare_upload_frame(df, mapping):
    """Normalize validated IDs, labels, aliases, and numeric columns on a copy."""
    prepared=df.copy(deep=True)
    prepared[mapping["student_id"]]=prepared[mapping["student_id"]].map(_normalize_student_id)
    prepared[mapping["placement_status"]]=prepared[mapping["placement_status"]].map(_normalize_status)
    if "work_experience" in mapping:
        column=mapping["work_experience"]
        prepared[column]=prepared[column].map(_normalize_work_experience)
    for column in _numeric_columns(prepared):
        prepared[column]=prepared[column].map(_coerce_numeric)
    return prepared
def read_upload(name, content):
    suffix=Path(name).suffix.lower()
    if suffix==".csv": return pd.read_csv(content)
    if suffix in (".xlsx", ".xls"): return pd.read_excel(content, engine="openpyxl")
    raise ValueError("Unsupported file type. Upload CSV or XLSX.")


def _upload_summary(df, *, started_at, completed_at=None, failed_at=None, errors=None, archived=0, reactivated=0):
    summary={"rows":len(df),"schema":list(map(str,df.columns)),"started_at":started_at}
    if completed_at: summary["completed_at"]=completed_at
    if failed_at: summary["failed_at"]=failed_at
    if errors: summary["errors"]=list(errors)
    if archived: summary["archived_count"]=archived
    if reactivated: summary["reactivated_count"]=reactivated
    return json.dumps(summary,default=str)


def _record_student_history(conn, sid, upload_id, changes, recorded_at):
    if changes:
        conn.execute(
            "INSERT INTO student_history(student_id,upload_id,changed_fields,recorded_at) VALUES(?,?,?,?)",
            (sid,upload_id,json.dumps(changes,default=str),recorded_at),
        )


def record_analytics_outcome(upload_id, status, error=None, db_path=None):
    """Persist analytics status without changing the already-committed import outcome."""
    with connect(db_path) as conn:
        row=conn.execute("SELECT summary FROM upload_history WHERE upload_id=?",(upload_id,)).fetchone()
        if not row:
            return False
        try:
            summary=json.loads(row["summary"] or "{}")
            if not isinstance(summary,dict):
                summary={"prior_summary":summary}
        except (TypeError,ValueError):
            summary={"prior_summary":row["summary"]}
        summary["analytics_status"]=status
        if error:
            summary["analytics_error"]=str(error)
        else:
            summary.pop("analytics_error",None)
        conn.execute("UPDATE upload_history SET summary=? WHERE upload_id=?",(json.dumps(summary,default=str),upload_id))
    return True


def process_upload(df, filename="upload.csv", mode="incremental", db_path=None, trigger_analytics=True):
    # Validate before initializing or mutating the target database.
    errors,mapping=validate_frame(df)
    if mode not in ("incremental","full_snapshot"): raise ValueError("Unknown import mode")
    prepared=_prepare_upload_frame(df,mapping) if not errors else None
    initialize(db_path)
    started_at=datetime.now(timezone.utc).isoformat()
    failed_at=datetime.now(timezone.utc).isoformat() if errors else None
    with connect(db_path) as conn:
        cur=conn.execute(
            "INSERT INTO upload_history(filename,uploaded_at,upload_status,import_mode,rejected_count,summary) VALUES(?,?, ?, ?,?,?)",
            (Path(filename).name,started_at,"failed" if errors else "processing",mode,len(df) if errors else 0,
            _upload_summary(df,started_at=started_at,failed_at=failed_at,errors=errors) if errors else _upload_summary(df,started_at=started_at)),
        )
        upload_id=cur.lastrowid
    if errors:
        return {"ok":False,"upload_id":upload_id,"errors":errors,"inserted":0,"updated":0,"rejected":len(df)}

    inserted=updated=archived=reactivated=0
    try:
        with connect(db_path) as conn:
            now=datetime.now(timezone.utc).isoformat()
            if mode=="full_snapshot":
                incoming_ids=set(prepared[mapping["student_id"]].tolist())
                active=conn.execute("SELECT student_id FROM students WHERE is_active=1").fetchall()
                absent=[row["student_id"] for row in active if row["student_id"] not in incoming_ids]
                for sid in absent:
                    conn.execute("UPDATE students SET is_active=0,updated_at=? WHERE student_id=? AND is_active=1",(now,sid))
                    _record_student_history(conn,sid,upload_id,{"_lifecycle":{"from":"active","to":"archived","reason":"absent_from_full_snapshot"}},now)
                    archived+=1
            for _, row in prepared.iterrows():
                payload={str(k): _payload_value(v) for k,v in row.to_dict().items()}
                sid=payload[mapping["student_id"]]
                status=payload[mapping["placement_status"]]
                if "salary" in mapping:
                    payload["salary"]=_payload_value(row[mapping["salary"]])
                def value(key): return payload.get(mapping[key]) if key in mapping else None
                old=conn.execute("SELECT payload,student_name,placement_status,specialisation,work_experience,salary,is_active FROM students WHERE student_id=?",(sid,)).fetchone()
                if old:
                    before=json.loads(old["payload"])
                    merged={**before,**payload}
                    changes={}
                    # Store mapped fields by canonical database name; keep other supplied dataset fields as-is.
                    mapped_sources={mapping[k]:k for k in mapping if k!="student_id"}
                    for source,new_value in payload.items():
                        if source in mapped_sources:
                            continue
                        if (source in before and before[source]!=new_value) or (source not in before and new_value is not None):
                            changes[source]={"from":before.get(source),"to":new_value}
                    old_columns={key:old[key] for key in ("student_name","placement_status","specialisation","work_experience","salary")}
                    new_columns={
                        "student_name": str(value("student_name")) if "student_name" in mapping and value("student_name") is not None else (None if "student_name" in mapping else old["student_name"]),
                        "placement_status": status,
                        "specialisation": str(value("specialisation")) if "specialisation" in mapping and value("specialisation") is not None else (None if "specialisation" in mapping else old["specialisation"]),
                        "work_experience": str(value("work_experience")) if "work_experience" in mapping and value("work_experience") is not None else (None if "work_experience" in mapping else old["work_experience"]),
                        "salary": _number(value("salary")) if "salary" in mapping else old["salary"],
                    }
                    for field,new_value in new_columns.items():
                        if old_columns[field]!=new_value:
                            changes[field]={"from":old_columns[field],"to":new_value}
                    if not old["is_active"]:
                        changes["_lifecycle"]={"from":"archived","to":"active","reason":"reappeared_in_upload"}
                        reactivated+=1
                    if changes or not old["is_active"]:
                        conn.execute("UPDATE students SET student_name=?,placement_status=?,specialisation=?,work_experience=?,salary=?,payload=?,updated_at=?,is_active=1 WHERE student_id=?",(new_columns["student_name"],new_columns["placement_status"],new_columns["specialisation"],new_columns["work_experience"],new_columns["salary"],json.dumps(merged,default=str),now,sid))
                        _record_student_history(conn,sid,upload_id,changes,now)
                        updated+=1
                else:
                    conn.execute("INSERT INTO students(student_id,student_name,placement_status,specialisation,work_experience,salary,payload,created_at,updated_at,is_active) VALUES(?,?,?,?,?,?,?,?,?,1)",(sid,str(value("student_name")) if value("student_name") is not None else None,status,str(value("specialisation")) if value("specialisation") is not None else None,str(value("work_experience")) if value("work_experience") is not None else None,_number(value("salary")),json.dumps(payload,default=str),now,now)); inserted+=1
                    _record_student_history(conn,sid,upload_id,{"_record":{"from":None,"to":"created"}},now)
            stats=conn.execute("SELECT count(*) n, sum(CASE WHEN lower(placement_status)='placed' THEN 1 ELSE 0 END) placed, avg(CASE WHEN salary>0 THEN salary END) salary FROM students WHERE is_active=1").fetchone()
            n=stats["n"] or 0; placed=stats["placed"] or 0
            conn.execute("INSERT INTO daily_analytics(upload_id,snapshot_date,total_students,placed_students,unplaced_students,placement_rate,average_salary) VALUES(?,?,?,?,?,?,?)",(upload_id,now,n,placed,n-placed,100*placed/n if n else 0,stats["salary"]))
            successful_summary=json.loads(_upload_summary(df,started_at=started_at,completed_at=datetime.now(timezone.utc).isoformat(),archived=archived,reactivated=reactivated))
            successful_summary["analytics_status"]="pending"
            conn.execute("UPDATE upload_history SET upload_status='success',inserted_count=?,updated_count=?,rejected_count=0,summary=? WHERE upload_id=?",(inserted,updated,json.dumps(successful_summary),upload_id))
    except Exception as exc:
        failed_at=datetime.now(timezone.utc).isoformat()
        failure=[f"Import rolled back: {exc}"]
        with connect(db_path) as conn:
            conn.execute("UPDATE upload_history SET upload_status='failed',rejected_count=?,summary=? WHERE upload_id=?",(len(df),_upload_summary(df,started_at=started_at,failed_at=failed_at,errors=failure),upload_id))
        return {"ok":False,"upload_id":upload_id,"errors":failure,"inserted":0,"updated":0,"rejected":len(df)}
    report=None
    analytics_status="pending" if not trigger_analytics else "not_run"; analytics_error=None
    if trigger_analytics:
        try:
            from services.analytics_service import run_analytics
            report=run_analytics(upload_id,db_path=db_path,automatic=True)
            analytics_status=report.get("status","completed") if isinstance(report,dict) else "completed"
            if analytics_status in {"failed","error"}:
                analytics_error="Analytics report execution failed after the import committed."
        except Exception as exc:
            analytics_status="failed"
            analytics_error=str(exc)
        record_analytics_outcome(upload_id,analytics_status,analytics_error,db_path)
    return {"ok":True,"upload_id":upload_id,"inserted":inserted,"updated":updated,"rejected":0,"report":report,"analytics_status":analytics_status,"analytics_error":analytics_error}
def _number(v):
    try: return float(v) if v not in (None,"") else None
    except (ValueError,TypeError): return None

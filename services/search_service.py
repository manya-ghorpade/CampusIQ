import json, re
from database.db import connect, initialize
from config.settings import OLLAMA_BASE_URL, OLLAMA_MODEL

SEARCH_OPERATORS={"eq","contains","gt","gte","lt","lte"}

def _interpret_with_llm(query, columns):
    """Return only validated structured filters. The model never supplies SQL."""
    import requests
    base=OLLAMA_BASE_URL.rstrip("/")
    requests.get(base+"/api/tags",timeout=0.5).raise_for_status()
    prompt=(
        "Interpret this student search request as structured filters. Return JSON only in the form "
        '{"filters":[{"field":"exact available field","op":"eq|contains|gt|gte|lt|lte","value":"value"}]}. '
        "Use only exact field names from this schema: "+json.dumps(sorted(columns))+". Never return SQL, code, or invented fields. "
        "Use Placed or Not Placed for placement outcomes, Yes or No for work experience, and gte/gt/lt/lte for numeric comparisons. "
        "If no supported filter applies, return an empty filters list. Return at most 8 filters. Request: "+query
    )
    response=requests.post(base+"/api/generate",json={"model":OLLAMA_MODEL,"stream":False,"format":"json","prompt":prompt},timeout=(2,20))
    response.raise_for_status()
    payload=json.loads(response.json().get("response","{}"))
    if not isinstance(payload,dict) or not isinstance(payload.get("filters"),list): return None
    filters=payload["filters"]
    if len(filters)>8: return None
    available=set(columns); validated=[]
    for item in filters:
        if not isinstance(item,dict): return None
        field,op,value=item.get("field"),item.get("op"),item.get("value")
        if not isinstance(field,str) or field not in available:
            raise ValueError(f"Requested field '{field}' is unavailable in this dataset.")
        if op not in SEARCH_OPERATORS: raise ValueError(f"Unsupported search operator: {op}")
        if value is None or isinstance(value,(dict,list)): return None
        if op in {"gt","gte","lt","lte"}:
            try: value=float(value)
            except (TypeError,ValueError): raise ValueError(f"The value for '{field}' must be numeric for {op}.")
        validated.append({"field":field,"op":op,"value":value})
    return validated

def _rules_interpret(query, columns):
    q=query.lower(); filters=[]
    status=next((c for c in columns if c.lower() in ("status","placement_status")),None)
    if status and re.search(r"not placed|unplaced|unplaced students",q): filters.append({"field":status,"op":"eq","value":"Not Placed"})
    elif status and re.search(r"\bplaced\b",q): filters.append({"field":status,"op":"eq","value":"Placed"})
    # Prefer source spellings before the normalized SQL column, which may be NULL.
    work=next((name for name in ("workex","work_ex","work_experience","work experience") if name in columns),None)
    if work and "work experience" in q: filters.append({"field":work,"op":"eq","value":"Yes"})
    spec=next((c for c in columns if c.lower() in ("specialisation","specialization","degree_t","branch")),None)
    if spec:
        m=re.search(r"(?:from|in)\s+([\w& -]+?)(?:\s+(?:who|with|and)\b|$)",query,re.I)
        if m and any(x in q for x in ("specialisation","specialization","branch","degree")): filters.append({"field":spec,"op":"contains","value":m.group(1).strip()})
    score=next((c for c in columns if c.lower() in ("etest_p","employability_test_score")),None)
    if score and "employability" in q:
        m=re.search(r"(?:above|over|greater than)\s+(\d+(?:\.\d+)?)",q); filters.append({"field":score,"op":"gte","value":float(m.group(1)) if m else 70})
    salary=next((c for c in columns if c.lower()=="salary"),None)
    if salary and "salary" in q:
        m=re.search(r"(?:above|over|greater than)\s+(\d+(?:\.\d+)?)",q)
        if m: filters.append({"field":salary,"op":"gt","value":float(m.group(1))})
    return filters

def interpret_query(query, columns):
    """Use Llama for intent parsing, with rule-based parsing if Ollama is offline."""
    try:
        interpreted=_interpret_with_llm(query,columns)
        if interpreted is not None: return interpreted
    except ValueError:
        raise
    except Exception:
        pass
    return _rules_interpret(query,columns)

def search_students(query="", filters=None, db_path=None, limit=500):
    initialize(db_path)
    filters=list(filters or []); where=[]; params=[]
    with connect(db_path) as conn:
        cols={r["name"] for r in conn.execute("PRAGMA table_info(students)")}
        rows=conn.execute("SELECT student_id,student_name,placement_status,specialisation,work_experience,salary,payload,updated_at FROM students WHERE is_active=1").fetchall()
    payloads=[]
    for r in rows:
        item=dict(r); data=json.loads(item.pop("payload")); item.update(data); payloads.append(item)
    # Stable order avoids selecting a NULL normalized field over a populated source field.
    available=set().union(*(x.keys() for x in payloads)) if payloads else set()
    if query.strip() and not filters: filters=interpret_query(query,available)
    if query.strip() and not filters:
        terms=[x.lower() for x in re.findall(r"[\w]+",query) if len(x)>2]
        payloads=[r for r in payloads if not terms or any(all(t in str(v).lower() for t in terms) for v in r.values())]
    ops={"eq":lambda a,b:str(a).lower()==str(b).lower(),"contains":lambda a,b:str(b).lower() in str(a).lower(),"gt":lambda a,b: float(a or 0)>float(b),"gte":lambda a,b:float(a or 0)>=float(b),"lt":lambda a,b:float(a or 0)<float(b),"lte":lambda a,b:float(a or 0)<=float(b)}
    for f in filters:
        field,op,val=f.get("field"),f.get("op"),f.get("value")
        if field not in available: raise ValueError(f"Field '{field}' is unavailable.")
        if op not in ops: raise ValueError(f"Unsupported filter operator: {op}")
        payloads=[r for r in payloads if ops[op](r.get(field),val)]
    return payloads[:max(1,min(int(limit),1000))]

import pandas as pd
from io import BytesIO
import pytest
from database.db import initialize, connect, frame
from services.upload_service import process_upload, validate_frame, read_upload
from services.analytics_service import run_analytics
from services.search_service import search_students
from ml.train_model import train

def data():
    return pd.DataFrame({"sl_no":[1,2,3,4,5,6,7,8,9,10,11,12],"gender":["F","M"]*6,"ssc_p":[60,70,80,65,75,85,61,71,81,66,76,86],"hsc_p":[61,71,81,66,76,86,62,72,82,67,77,87],"degree_p":[60,70,80,65,75,85,61,71,81,66,76,86],"workex":["Yes","No"]*6,"etest_p":[60,70,80,65,75,85,61,71,81,66,76,86],"specialisation":["A","B"]*6,"mba_p":[60,70,80,65,75,85,61,71,81,66,76,86],"status":["Placed","Not Placed"]*6,"salary":[300000,None]*6})
@pytest.fixture
def db(tmp_path):
    p=tmp_path/"test.db"; initialize(p); yield p
@pytest.fixture(autouse=True)
def deterministic_analytics_planner(monkeypatch):
    import services.analytics_service as analytics
    monkeypatch.setattr(analytics,"_llm_plan",lambda *args,**kwargs:([],"Ollama unavailable; deterministic test plan."))
def test_validation_and_duplicates():
    d=data(); assert validate_frame(d)[0]==[]
    assert "Duplicate" in " ".join(validate_frame(pd.concat([d,d.iloc[[0]]]))[0])
    bad=d.copy(); bad["ssc_p"]=bad["ssc_p"].astype(object); bad.loc[0,"ssc_p"]="unknown"; assert "non-numeric" in " ".join(validate_frame(bad)[0])
    assert validate_frame(pd.DataFrame({"name":["x"]}))[0]
def test_import_upsert_snapshot_and_analytics(db):
    d=data(); r=process_upload(d,"sample.csv",db_path=db); assert r["ok"] and r["inserted"]==12
    d.loc[0,"mba_p"]=95; r=process_upload(d,"update.csv",db_path=db); assert r["ok"] and r["updated"]==1
    with connect(db) as c: assert c.execute("select count(*) from daily_analytics").fetchone()[0]==2; assert c.execute("select count(*) from student_history").fetchone()[0]==13
    assert r["report"]["calculated_facts"]["placement"]["placed"]==6
@pytest.mark.parametrize("planner_note",[
    "Ollama unavailable; deterministic schema-aware analysis used (ConnectionError).",
    "No further useful analysis is warranted.",
])
def test_analytics_records_investigations_without_llm_tool_choices(db,monkeypatch,planner_note):
    import services.analytics_service as analytics
    monkeypatch.setattr(analytics,"_llm_plan",lambda *args,**kwargs:([],planner_note))
    result=process_upload(data(),"offline.csv",db_path=db)
    assert result["ok"]
    names=[item["tool"] for item in result["report"]["investigations"]]
    assert names and "analyse_specialisation" in names
    assert "Schema-aware investigator selected" in result["report"]["planner_note"]
def test_failed_upload_has_no_analytics(db):
    r=process_upload(pd.DataFrame({"x":[1]}),"bad.csv",db_path=db); assert not r["ok"]
    with connect(db) as c: assert c.execute("select count(*) from daily_analytics").fetchone()[0]==0
def test_full_snapshot_archives_absent_students(db):
    process_upload(data(),db_path=db)
    process_upload(data().iloc[:4],mode="full_snapshot",db_path=db)
    assert len(frame(db))==4
    with connect(db) as c: assert c.execute("select count(*) from students").fetchone()[0]==12
def test_excel_parsing():
    stream=BytesIO(); data().to_excel(stream,index=False); stream.seek(0)
    assert len(read_upload("sample.xlsx",stream))==12
    csv=BytesIO(data().to_csv(index=False).encode()); assert len(read_upload("sample.csv",csv))==12
def test_transaction_rolls_back_on_database_failure(db):
    with connect(db) as c: c.execute("CREATE TRIGGER force_student_failure BEFORE INSERT ON students BEGIN SELECT RAISE(ABORT,'forced failure'); END")
    result=process_upload(data(),db_path=db); assert not result["ok"] and "rolled back" in result["errors"][0]
    with connect(db) as c:
        assert c.execute("select count(*) from students").fetchone()[0]==0
        assert c.execute("select count(*) from daily_analytics").fetchone()[0]==0
        assert c.execute("select upload_status from upload_history").fetchone()[0]=="failed"
def test_search_rules_fallback_is_filtered(db,monkeypatch):
    import services.search_service as search
    matching=data(); matching.loc[0,"workex"]="Yes"
    process_upload(matching,db_path=db)
    monkeypatch.setattr(search,"_interpret_with_llm",lambda *args,**kwargs:None)
    found=search_students("Find students with work experience who are placed",db_path=db)
    assert found and all(x["status"]=="Placed" and x["workex"]=="Yes" for x in found)
    with pytest.raises(ValueError): search_students(filters=[{"field":"status","op":"raw_sql","value":"x"}],db_path=db)
def test_llm_structured_search_filters_are_validated(db,monkeypatch):
    import services.search_service as search
    process_upload(data(),db_path=db)
    monkeypatch.setattr(search,"_interpret_with_llm",lambda *args,**kwargs:[{"field":"status","op":"eq","value":"Placed"},{"field":"workex","op":"eq","value":"Yes"}])
    found=search_students("placed students with work experience",db_path=db)
    assert found and all(x["status"]=="Placed" and x["workex"]=="Yes" for x in found)
    monkeypatch.setattr(search,"_interpret_with_llm",lambda *args,**kwargs:[{"field":"status; DROP TABLE students","op":"eq","value":"Placed"}])
    with pytest.raises(ValueError,match="unavailable"): search_students("bad filter",db_path=db)
def test_random_forest_metrics(tmp_path):
    path=tmp_path/"model.joblib"; m=train(data(),path); assert 0<=m["accuracy"]<=1 and m["confusion_matrix"] and m["baseline_accuracy"]>=0.5
    from ml.train_model import predict
    assert predict(data().iloc[0].to_dict(),path)["prediction"] in m["labels"]

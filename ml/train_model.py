import json
from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from database.db import frame

MODEL_PATH=Path(__file__).resolve().parents[1]/"data"/"models"/"placement_model.joblib"
def train(data=None, model_path=MODEL_PATH):
    data=frame() if data is None else data.copy(); cols={str(c).lower():c for c in data.columns}
    target=next((cols[x] for x in ("status","placement_status") if x in cols),None)
    if not target: raise ValueError("Training data needs a status/placement_status target.")
    features=[cols[x] for x in ("ssc_p","hsc_p","degree_p","workex","etest_p","specialisation","degree_t","mba_p") if x in cols]
    if not features: raise ValueError("No supported pre-placement feature columns were found.")
    clean=data[features+[target]].dropna(subset=[target]); y=clean[target].astype(str); X=clean[features]
    if y.nunique()<2 or len(clean)<10: raise ValueError("At least 10 records with both placement outcomes are required.")
    cat=[c for c in features if not pd.api.types.is_numeric_dtype(X[c])]; num=[c for c in features if c not in cat]
    prep=ColumnTransformer([("num",Pipeline([("impute",SimpleImputer(strategy="median"))]),num),("cat",Pipeline([("impute",SimpleImputer(strategy="most_frequent")),("encode",OneHotEncoder(handle_unknown="ignore"))]),cat)],remainder="drop")
    model=Pipeline([("prep",prep),("rf",RandomForestClassifier(n_estimators=300,class_weight="balanced",random_state=42))])
    counts=y.value_counts(); strat=y if counts.min()>=2 else None
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=max(.2,1/len(y)),random_state=42,stratify=strat)
    model.fit(Xtr,ytr); pred=model.predict(Xte)
    labels=sorted(y.unique()); metrics={"accuracy":accuracy_score(yte,pred),"balanced_accuracy":balanced_accuracy_score(yte,pred),"precision_macro":precision_score(yte,pred,average="macro",zero_division=0),"recall_macro":recall_score(yte,pred,average="macro",zero_division=0),"f1_macro":f1_score(yte,pred,average="macro",zero_division=0),"confusion_matrix":confusion_matrix(yte,pred,labels=labels).tolist(),"labels":labels,"test_size":len(yte),"class_distribution":counts.to_dict(),"baseline_accuracy":float(counts.max()/counts.sum()),"features":features}
    model_path=Path(model_path); model_path.parent.mkdir(parents=True,exist_ok=True)
    import joblib; joblib.dump({"model":model,"features":features,"target":target,"metrics":metrics},model_path)
    try:
        names=model.named_steps["prep"].get_feature_names_out(); imp=model.named_steps["rf"].feature_importances_; metrics["feature_importance"]={str(n):float(v) for n,v in sorted(zip(names,imp),key=lambda x:x[1],reverse=True)[:15]}
        joblib.dump({"model":model,"features":features,"target":target,"metrics":metrics},model_path)
    except Exception: pass
    return metrics
def predict(features, model_path=MODEL_PATH):
    import joblib
    obj=joblib.load(model_path); frame=pd.DataFrame([features]); pred=obj["model"].predict(frame[obj["features"]])[0]; result={"prediction":str(pred),"note":"Estimate based on the trained model; not a guarantee."}
    if hasattr(obj["model"],"predict_proba"): result["probabilities"]={str(c):float(p) for c,p in zip(obj["model"].classes_,obj["model"].predict_proba(frame[obj["features"]])[0])}
    return result

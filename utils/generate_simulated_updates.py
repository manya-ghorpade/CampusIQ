"""Generate explicitly synthetic, labelled update rows from a supplied seed CSV."""
import argparse
from pathlib import Path
import pandas as pd

def generate(seed_path, output_dir):
    source=pd.read_csv(seed_path); output=Path(output_dir); output.mkdir(parents=True,exist_ok=True)
    if "sl_no" not in source: raise ValueError("Seed CSV must contain sl_no; IDs are reassigned in generated files.")
    sample=source.head(min(12,len(source))).copy(); id_col="sl_no"; sample[id_col]=[f"SYNTH-{i+1:04d}" for i in range(len(sample))]
    name_col=next((c for c in source if c.lower() in ("name","student_name")),None)
    if name_col: sample[name_col]="Synthetic Student"
    sample.to_csv(output/"synthetic_initial.csv",index=False)
    sample.iloc[:2].to_csv(output/"synthetic_duplicates.csv",index=False)
    bad=sample.iloc[:1].copy(); bad[id_col]=None; bad.to_csv(output/"synthetic_invalid.csv",index=False)
    update=sample.iloc[:2].copy(); update.to_csv(output/"synthetic_updates.csv",index=False)
    return [str(p) for p in output.glob("synthetic_*.csv")]
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("seed_csv"); p.add_argument("--output",default="data/sample"); a=p.parse_args(); print("\n".join(generate(a.seed_csv,a.output)))

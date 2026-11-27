"""Tạo thống kê và biểu đồ EDA từ CSV email."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--data',default='data/raw/CEAS_08.csv'); parser.add_argument('--output-dir',default='results/eda'); args=parser.parse_args()
    df=pd.read_csv(args.data,on_bad_lines='skip'); out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
    df.columns=[str(c).strip().lower() for c in df.columns]
    label=pd.to_numeric(df.get('label'),errors='coerce')
    stats={'rows_raw':int(len(df)),'columns':list(df.columns),'missing_values':{k:int(v) for k,v in df.isna().sum().items()},'duplicate_subject_body':int(df.duplicated(subset=[c for c in ['subject','body'] if c in df]).sum()) if {'subject','body'}.issubset(df.columns) else None,'label_distribution':{str(k):int(v) for k,v in label.value_counts(dropna=False).items()}}
    if 'body' in df: df['body_length']=df.body.fillna('').astype(str).str.len()
    if 'subject' in df: df['subject_length']=df.subject.fillna('').astype(str).str.len()
    if 'label' in df and label.notna().any():
        counts=label.value_counts().sort_index(); fig,ax=plt.subplots(figsize=(6,4)); counts.plot(kind='bar',ax=ax); ax.set_xticklabels(['Ham (0)' if x==0 else 'Spam (1)' for x in counts.index],rotation=0); ax.set_ylabel('Số email'); ax.set_title('Phân bố nhãn'); fig.tight_layout(); fig.savefig(out/'class_distribution.png',dpi=160); plt.close(fig)
    for col in ['body_length','subject_length']:
        if col in df:
            fig,ax=plt.subplots(figsize=(7,4)); df[col].clip(upper=df[col].quantile(.99)).hist(bins=40,ax=ax); ax.set_title(f'Phân bố {col} (giới hạn percentile 99)'); ax.set_xlabel('Số ký tự'); ax.set_ylabel('Số email'); fig.tight_layout(); fig.savefig(out/f'{col}.png',dpi=160); plt.close(fig)
    import json
    (out/'eda_summary.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')
    print(stats)
if __name__=='__main__': main()

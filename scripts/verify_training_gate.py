"""Fail closed unless dataset audit explicitly approves training and benchmark data."""
import argparse, json
from pathlib import Path
from yukk_ai.data_quality import audit_dataset

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--instructions",default="data/instructions.jsonl")
    parser.add_argument("--benchmark",default="data/benchmark.jsonl")
    parser.add_argument("--report",default="reports/data_quality.json")
    args=parser.parse_args()
    report=audit_dataset(args.instructions,args.benchmark,20,10,4)
    destination=Path(args.report); destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))
    if not report.get("training_ready") or not report.get("benchmark_ready"):
        raise SystemExit("Training blocked: dataset needs explicit human review and approval.")
    print("Training gate passed.")

if __name__=="__main__": main()

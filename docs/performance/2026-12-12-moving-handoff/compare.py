"""Replay frozen requests using Python's standard library and a built solver.

Default cases are a short prefix, a positive-tail state, a stationary state and
the unchanged convergence protocol. The 2000-step pressure case is opt-in.
Pass --baseline to compare two freshly built binaries on a different toolchain.
"""

import argparse
import datetime
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time

HERE=Path(__file__).resolve().parent
DEFAULT=("figure-prefix","tail-e04-200","late-1000","late-stop")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate",type=Path,nargs="?")
    parser.add_argument("--baseline",type=Path)
    parser.add_argument("--case",action="append",default=[])
    parser.add_argument("--all-validated",action="store_true")
    parser.add_argument("--list",action="store_true")
    parser.add_argument("--timeout",type=float,default=300)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    with gzip.open(HERE/"requests.jsonl.gz","rt",encoding="utf-8") as f:
        fixtures=[json.loads(line) for line in f]
    golden=json.loads((HERE/"golden-output-sha256.json").read_text(encoding="utf-8"))
    if args.list:
        for item in fixtures:print(item["name"],item["request"]["steps"],"validated" if item["name"] in golden else "incomplete pressure comparison")
        return
    selected=set(args.case or (golden if args.all_validated else DEFAULT))
    unknown=selected-{item["name"] for item in fixtures}
    if unknown:parser.error("unknown cases: "+", ".join(sorted(unknown)))
    if args.candidate is None:parser.error("candidate binary is required")
    if not args.baseline and selected-set(golden):parser.error("cases without a golden require --baseline")
    output=args.output or Path(tempfile.gettempdir())/datetime.datetime.now().strftime("moving-comparison-%Y%m%d-%H%M%S.json")
    if output.exists():raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    binaries={"candidate":args.candidate.resolve()}
    if args.baseline:binaries={"baseline":args.baseline.resolve(),**binaries}
    report={"binaries":{k:{"path":str(v),"sha256":hashlib.sha256(v.read_bytes()).hexdigest()} for k,v in binaries.items()},"cases":[]}
    def save():output.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    import os
    env=os.environ.copy()
    for key in ("GOMAXPROCS","MOMENT_COMPRESSION_WORKERS","MOMENT_TRANSPORT_WORKERS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"):env[key]="1"
    for fixture in fixtures:
        name=fixture["name"]
        if name not in selected:continue
        payload=json.dumps(fixture["request"])
        row={"name":name,"request_sha256":hashlib.sha256(payload.encode()).hexdigest(),"timings":[]}
        report["pending_case"]=row;save()
        for label,binary in binaries.items():
            started=time.perf_counter()
            run=subprocess.run([str(binary),"run","-"],input=payload,text=True,capture_output=True,env=env,check=True,timeout=args.timeout)
            normalized,count=re.subn(r'"elapsed_seconds":[-+.0-9eE]+','"elapsed_seconds":0',run.stdout.strip())
            assert count==1
            result=json.loads(run.stdout)["result"]["diagnostics"]
            row["timings"].append({"binary":label,"native_seconds":result["elapsed_seconds"],"wall_seconds":time.perf_counter()-started,"executed_steps":result["executed_steps"],"sha256":hashlib.sha256(normalized.encode()).hexdigest()})
            save()  # Retain an expensive baseline if the candidate is interrupted.
        if args.baseline:
            row["equal"]=len({r["sha256"] for r in row["timings"]})==1
        else:
            expected=golden[name]
            assert row["request_sha256"]==expected["request_sha256"],"request bytes differ"
            row["equal"]=row["timings"][0]["sha256"]==expected["sha256"]
        assert row["equal"],"output mismatch: "+name
        report["cases"].append(row);report.pop("pending_case");save()
        print(name,"equal",row["timings"][-1]["native_seconds"],flush=True)
    print(output)


if __name__=="__main__":main()

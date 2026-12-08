"""Command-line scoring for the same detector used by the dashboard."""
import argparse
import sys
import pandas as pd
from voltguard.detector import MAX_ROWS, load_bundle, score_readings

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv")
    parser.add_argument("output_csv")
    args=parser.parse_args()
    try:
        data=pd.read_csv(args.input_csv,nrows=MAX_ROWS+1)
        model,policy,_=load_bundle()
        result=score_readings(data,model,policy)
        result.to_csv(args.output_csv,index=False)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2,f"Voltguard: {exc}\n")
    print(f"Scored {len(result):,} rows; {int(result.alert_start.sum())} alert episode(s).")
    return 0

if __name__ == "__main__":
    sys.exit(main())

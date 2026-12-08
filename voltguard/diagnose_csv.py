"""Run live Voltguard diagnosis on local CSVs without opening the dashboard."""
import argparse
from pathlib import Path

from research.preprocess import S
from voltguard.diagnosis import (MAX_ELECTRICAL_ROWS, MAX_WEATHER_ROWS, WEATHER,
                                 diagnose, load_diagnosis, read_stream, summarize_upload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("electrical", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weather", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    models, _ = load_diagnosis()
    electrical = read_stream(args.electrical, S, MAX_ELECTRICAL_ROWS)
    weather = read_stream(args.weather, WEATHER, MAX_WEATHER_ROWS) if args.weather else None
    peer = read_stream(args.reference, ["Pg"], MAX_ELECTRICAL_ROWS) if args.reference else None
    result = diagnose(electrical, models, weather, peer)
    result.to_csv(args.output, index=False)
    summary = summarize_upload(result)
    loss = summary["estimated_deficit_kwh"]
    print(f"Scored {summary['condition_minutes']} condition minutes and {summary['power_minutes']} power minutes.")
    print(f"Estimated positive deficit: {loss:.6f} kWh" if loss is not None else "Power deficit unavailable.")


if __name__ == "__main__":
    main()

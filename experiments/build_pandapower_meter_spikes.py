"""Build a feeder-wide metering-underreport scenario from v2 normal rows."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from types import SimpleNamespace
import build_pandapower_v2_low_density as source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Low-density non-technical v2 CSV")
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=311)
    parser.add_argument("--rate", type=float, default=.05)
    parser.add_argument("--maximum-underreport", type=float, default=.15)
    parser.add_argument("--voltage-drop-range", nargs=2, type=float, default=(.08, .12),
                        metavar=("MIN", "MAX"))
    parser.add_argument("--scenario", choices=["technical", "non_technical", "mixed"], default="non_technical")
    parser.add_argument("--generator", type=Path)
    args = parser.parse_args()
    if not 0 < args.rate < 1 or not 0 < args.maximum_underreport < 1:
        parser.error("rate and maximum underreport must be in (0, 1)")
    voltage_min, voltage_max = args.voltage_drop_range
    if not 0 < voltage_min <= voltage_max < 1:
        parser.error("voltage drop bounds must be ordered and inside (0, 1)")
    original = pd.read_csv(args.source)
    frame = original.loc[original.loss_type.eq("normal")].copy().reset_index(drop=True)
    rng = np.random.default_rng(args.seed)
    meters = sorted(c for c in frame if c.startswith("bus_") and c.endswith("_metered_load_kw"))
    if len(meters) != 33:
        raise ValueError("Expected 33 metered bus load columns")
    before_rate = frame.total_loss_kw / frame.feeder_input_kw
    amplitude = pd.Series(0., index=frame.index)
    # Sample one-observation events across all splits. Skip adjacent rows within a grid.
    for _, partition in frame.groupby("split", sort=False):
        budget = round(len(partition) * args.rate)
        available = set(partition.index)
        neighbors = {}
        for _, grid in partition.groupby("grid_id", sort=False):
            indices = grid.sort_values("timestamp").index.to_list()
            for pos, idx in enumerate(indices):
                neighbors[idx] = indices[max(0, pos - 1):pos + 2]
        accepted = 0
        for idx in rng.permutation(partition.index):
            if accepted >= budget:
                break
            if idx not in available:
                continue
            amplitude.at[idx] = rng.uniform(.6 * args.maximum_underreport, args.maximum_underreport)
            available.difference_update(neighbors[idx])
            accepted += 1
        if accepted != budget:
            raise ValueError("Insufficient nonadjacent positions for the requested density")
    injected = amplitude.gt(0)
    if args.scenario != "non_technical":
        if args.generator is None:
            parser.error("--generator is required for technical interventions")
        source.init_generator(args.generator)
        sim = source.generator
        profiles = sim.load_profiles(6000).set_index(["grid_id","timestamp"], drop=False)
        original_technical = sim.apply_technical

        def technical(net, cause, grid, day):
            kind, index, severity = original_technical(net, cause, grid, day)
            if cause == "low_source_voltage":
                severity = voltage_min + (voltage_max - voltage_min) * sim.rng_for(
                    "stress_voltage", grid, day).random()
                net.ext_grid.loc[:, "vm_pu"] = 1 - severity
            return kind, index, severity

        sim.apply_technical = technical
        for idx in frame.index[injected]:
            row = frame.loc[idx]
            profile = profiles.loc[(row.grid_id, pd.Timestamp(row.timestamp))].to_dict()
            updated = sim.make_row(SimpleNamespace(**profile), row.dataset_kind, "low_source_voltage", "normal")
            if updated is None:
                raise ValueError(f"Nonconverged technical case at {row.timestamp}")
            updated["timestamp"] = row.timestamp
            frame.loc[idx, list(updated)] = list(updated.values())
    if args.scenario != "technical":
        frame.loc[injected, meters] = frame.loc[injected, meters].mul(1 - amplitude[injected], axis=0)
        frame.loc[injected, "metered_load_kw"] = frame.loc[injected, meters].sum(axis=1)
        frame.loc[injected, "non_technical_loss_kw"] = (
            frame.loc[injected, "actual_load_kw"] - frame.loc[injected, "metered_load_kw"])
        frame.loc[injected, "total_loss_kw"] = (
            frame.loc[injected, "technical_loss_kw"] + frame.loc[injected, "non_technical_loss_kw"])
        frame.loc[injected, "energy_balance_residual_kw"] = (
            frame.loc[injected, "feeder_input_kw"] - frame.loc[injected, "metered_load_kw"]
            - frame.loc[injected, "total_loss_kw"])
        frame.loc[injected, "ntl_root_cause"] = "feeder_wide_meter_underreport"
        frame.loc[injected, "root_cause"] = (
            "low_source_voltage+feeder_wide_meter_underreport"
            if args.scenario == "mixed" else "feeder_wide_meter_underreport")
        frame.loc[injected, "ntl_severity"] = amplitude[injected]
        frame.loc[injected, "ntl_anomaly"] = 1
        frame.loc[injected, "loss_type"] = args.scenario
    frame.loc[injected, "event_id"] = [f"meter_spike_{args.seed}_{i}" for i in frame.index[injected]]
    after_rate = frame.total_loss_kw / frame.feeder_input_kw
    np.testing.assert_array_equal(after_rate.sub(before_rate).abs().gt(1e-9), injected)
    if frame.energy_balance_residual_kw.abs().max() > 1e-6:
        raise ValueError("Energy balance validation failed")
    args.output.mkdir(parents=True)
    frame.to_csv(args.output / f"{args.scenario}_stress_line_loss.csv", index=False)
    trace = frame.loc[injected, ["timestamp", "grid_id", "split", "event_id"]].copy()
    trace["loss_rate_before"] = before_rate[injected]
    trace["loss_rate_after"] = after_rate[injected]
    trace["meter_underreport_fraction"] = frame.loc[injected, "ntl_severity"]
    trace["source_voltage_decrement_pu"] = frame.loc[injected, "technical_severity"]
    trace.to_csv(args.output / "events.csv", index=False)
    report = dict(seed=args.seed, rows=len(frame), columns=len(frame.columns), events=int(injected.sum()),
                  rate=float(injected.mean()), max_underreport=args.maximum_underreport,
                  scenario=args.scenario, voltage_drop_range=args.voltage_drop_range,
                  median_loss_rate_increase=float((after_rate - before_rate)[injected].median()),
                  by_split=frame.assign(injected=injected).groupby("split").injected.agg(["size","sum"]).to_dict("index"))
    (args.output / "generation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

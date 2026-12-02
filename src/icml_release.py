"""Build a deterministic review archive for the fixed-channel verification paper."""
import hashlib
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper/icml2027/supplement.zip"


def main():
    paths = []
    for module in (
        "packet_data", "packet_forecasts", "packet_stats", "directional_audit", "three_direction",
        "imu_audit", "sensor_transfer", "channel_verification", "channel_figure", "channel_tail", "acoustic_audit", "acoustic_replay",
        "biased_three_check", "bias_figure", "bias_transfer", "bias_validation", "bias_replay", "mri_bias", "mri_source", "mri_planes", "mri_verify", "cook_source", "cook_decision", "cook_check", "rank_three_check", "rank_three_field", "channel_spectrum", "spectrum_audit", "spectrum_figure", "configurable_acoustic",
        "panel_data", "panel_audit", "panel_replay", "panel_minimax", "panel_allocation", "panel_complete",
        "falkenberg_data", "falkenberg_audit", "falkenberg_replay", "falkenberg_allocation", "mixed_budget", "gaussian_allocation", "turbine_power", "turbine_source", "turbine_power_replay",
        "deployment_geometry", "ndbc_deployment", "ndbc_deployment_replay",
        "directional_noise", "miluv_noise_source", "miluv_noise_replay",
        "native_pair", "native_pair_replay",
        "joint_decode", "joint_decode_data", "joint_decode_experiment", "joint_decode_replay",
        "spectral_guard", "spectral_guard_experiment", "spectral_guard_check",
        "hydraulic_guard", "hydraulic_guard_replay", "native_minimax", "native_noise_study",
        "twin_native_noise", "twin_native_replay", "native_adaptive_check", "native_adaptive_weather", "native_gaussian_check",
        "native_menu", "native_menu_weather", "native_menu_replay",
        "native_slack", "native_slack_weather", "native_slack_check",
        "native_exchange", "native_exchange_weather", "native_exchange_physical", "native_exchange_check",
        "native_exchange_future_replay",
        "native_air", "native_air_replay",
        "native_neighbors", "native_neighbors_air", "native_neighbors_replay",
        "native_availability", "native_availability_replay", "native_availability_robust",
        "native_count_code", "native_count_code_check", "native_count_variance",
        "native_wire", "native_wire_check", "native_product", "native_sciospec", "native_sciospec_source", "native_sciospec_check", "native_budget", "native_triplet", "native_triplet_electrode", "native_consensus", "native_delayed", "native_report", "native_report_physical", "native_report_grid", "native_margin", "native_risk", "native_scout", "native_bounded", "native_eit", "native_stop", "native_chrono", "native_recal", "native_sparsecal", "native_wisdm", "native_regret", "native_value", "native_gain", "native_terminal", "native_batch", "native_innovation", "native_scale", "native_gain_bounds", "native_paid_bounds", "native_certify_early", "native_realized_certificate", "native_realized_check",
        "native_colored_source", "native_colored_replay", "native_colored_check", "native_colored_balance",
        "wake_fetch", "wake_stats", "selection_data", "selection_forecasts", "buoyancy_fetch", "buoyancy_eval"
    ):
        paths.append(f"src/{module}.py")
    for name in ("native_sciospec.md", "native_sciospec.json", "native_sciospec_steady.json", "native_triplet.md", "native_triplet.json", "native_triplet_electrode.json", "native_consensus.md", "native_consensus.json", "native_delayed.md", "native_delayed.json", "native_report.md", "native_report.json", "native_report_physical.json", "native_margin.md", "native_margin.json", "native_risk.md", "native_risk.json", "native_scout.md", "native_scout.json", "native_bounded.md", "native_bounded.json", "native_eit.md", "native_eit.json", "native_stop.md", "native_stop.json", "native_chrono.md", "native_chrono.json", "native_recal.md", "native_recal.json", "native_sparsecal.md", "native_sparsecal.json", "native_wisdm.md", "native_wisdm.json", "native_regret.md", "native_regret.json", "native_value.md", "native_value.json", "native_gain.md", "native_gain.json", "native_terminal.md", "native_terminal.json", "native_batch.md", "native_batch.json", "native_innovation.md", "native_innovation.json", "native_paid_bounds.md", "native_paid_bounds_sources.json", "native_certify_early.md", "native_certify_early_sources.json", "native_realized_certificate.md", "native_realized_certificate_sources.json", "native_scale.md", "native_scale.json", "native_budget.md", "native_product.md", "native_wire.md", "native_count_code.md", "native_availability.md", "native_availability.json", "native_availability_fit.json",
                 "native_neighbors.md", "native_neighbors.json", "native_neighbors_fit.json",
                 "native_air.md", "native_air.json", "native_air_fit.json",
                 "native_exchange.md", "native_exchange.json", "native_exchange_physical.json",
                 "native_slack.md", "native_slack.json", "native_menu.md", "native_menu_fit.json", "native_colored_noise.md", "native_colored_sources.json", "native_gaussian.md", "native_adaptive.md", "twin_native_noise.md", "twin_native_noise.json", "twin_native_noise_fit.json",
                 "hydraulic_guard.md", "hydraulic_guard.json", "hydraulic_guard_fit.json",
                 "spectral_guard.md", "spectral_guard.json", "joint_decode.md", "joint_decode_weather_lock.json", "joint_decode_motion_lock.json",
                 "native_pair.md", "native_pair_lock.json", "directional_noise.md", "miluv_directional_noise.md", "miluv_noise_members.json",
                 "miluv_noise_lock.json", "ndbc_deployment.md", "ndbc_lock.json", "turbine_power.md", "turbine_members.json", "gaussian_allocation.md", "mixed_budget.md", "falkenberg.md", "panel_audit.md", "biased_rank_three.md", "bias_frontier.md", "mri_planes.md", "rank_three_check.md", "cook_decision.md", "acoustic_channels.md", "acoustic_source.json", "design-requirements.txt", "packet_value.md", "directional_audit.md", "three_direction.md", "rank_two_frontier.md",
                 "sensor_transfer.md", "hapt_source.json", "pamap_source.json", "channel_analysis.sh",
                 "replay_channels.sh", "foil_selection_windows.json", "fsi_windows.json", "selection_assets.json",
                 "fsi_assets.json", "buoyancy_assets.json", "foil-requirements.txt", "convection-requirements.txt"):
        paths.append(f"configs/icml/{name}")
    for name in ("main.tex", "channel_theory.tex", "channel_evaluation.tex", "projection_details.tex", "spectrum_appendix.tex",
                 "directional_noise_appendix.tex", "native_pair_appendix.tex", "joint_decode_appendix.tex", "rank_two_appendix.tex", "acoustic_appendix.tex", "cohort_appendix.tex", "deployment_appendix.tex", "panel_appendix.tex", "panel_evaluation.tex", "mixed_budget_appendix.tex", "refs.bib", "build.sh"):
        paths.append(f"paper/icml2027/{name}")
    paths.extend(str(p.relative_to(ROOT)) for p in (ROOT/"paper/icml2027/style").glob("*") if p.is_file())
    paths.extend(("env.sh",))
    for name in ("gaussian_allocation.csv", "gaussian_matched_mixture.csv", "mixed_budget_ranktwo.csv", "mixed_budget_flat.csv", "mixed_budget_enumerated.csv",
                 "mixed_budget_projector_mc.csv", "mixed_budget_noise.csv", "falkenberg_allocation.csv", "falkenberg_allocation.json",
                 "falkenberg_exact_days.csv", "falkenberg_fit.json", "falkenberg_fit_sources.csv",
                 "falkenberg_pilot.json", "falkenberg_pilot_sources.csv", "falkenberg_pilot_windows.csv",
                 "falkenberg_primary.json", "falkenberg_replay.json", "falkenberg_summary.csv",
                 "falkenberg_test_days.csv", "falkenberg_test_sources.csv", "falkenberg_test_windows.csv",
                 "panel_calibration_sources.csv", "panel_test_sources.csv", "panel_pilot.json", "panel_windows.csv.gz",
                 "panel_decisions.csv.gz", "panel_primary.json", "panel_summary.csv", "panel_choices.csv",
                 "panel_replay.json", "panel_minimax.csv", "panel_allocation.csv", "panel_complete.csv", "bias_cost.pdf", "biased_three_validation.csv", "biased_three_stress.csv.gz", "mri_biased_optimal.csv", "bias_windows.csv.gz", "bias_subjects.csv", "bias_summary.csv", "bias_replay.json", "bias_rank_two_validation.csv", "mri_bias.csv", "mri_calibration.json", "mri_windows.csv", "mri_summary.csv", "mri_verification.json", "rank_three_validation.csv", "rank_three_field.csv", "cook_fit.json", "cook_scout.json", "cook_blocks.csv", "cook_summary.csv", "cook_check.json", "acoustic_fit.json", "acoustic_pilot.json", "acoustic_windows.csv.gz", "acoustic_summary.csv",
                 "acoustic_configurable.csv", "acoustic_configurable_summary.csv", "acoustic_spectra.csv", "acoustic_coverage.csv",
                 "acoustic_verification.json", "spectrum_checks.json", "spectrum_conic.csv", "spectrum_regimes.pdf", "imu_pilot.json", "imu_raw.csv.gz", "imu_subjects.csv", "imu_summary.csv", "imu_test_sources.json",
                 "imu_transfer_lock.json", "imu_transfer_coverage.csv", "imu_transfer_subjects.csv", "imu_transfer_summary.csv",
                 "imu_channel_verification.json", "channel_geometry_check.json", "packet_contrasts.csv", "packet_risks.csv", "packet_by_record.csv",
                 "directional_summary.csv", "directional_by_record.csv", "imu_tail_subjects.csv", "imu_tail_summary.csv", "three_direction_summary.csv", "channel_geometry.pdf"):
        paths.append(f"results/icml/{name}")
    for name in ("turbine_fit.json", "turbine_pilot.json", "turbine_pilot_panels.csv",
                 "turbine_primary.json", "turbine_test_panels.csv", "turbine_test_sources.csv", "turbine_replay.json",
                 "turbine_apc.json", "turbine_apc_panels.csv", "turbine_apc_sources.csv"):
        paths.append(f"results/icml/{name}")
    for name in ("deployment_geometry.json", "ndbc_deployment.json", "ndbc_deployment_episodes.csv.gz",
                 "ndbc_deployment_regions.csv", "ndbc_deployment_sources.csv", "ndbc_deployment_replay.json"):
        paths.append(f"results/icml/{name}")
    for name in ("directional_noise_atoms.csv", "directional_noise_conic.csv", "directional_noise_checks.json",
                 "miluv_directional_noise.json", "miluv_directional_noise_pairs.csv.gz",
                 "miluv_directional_noise_diagnostics.json", "miluv_directional_noise_decoder.json"):
        paths.append(f"results/icml/{name}")
    for name in ("native_pair_subjects.csv", "native_pair_results.json", "native_pair_replay.json", "native_pair_oracle.json"):
        paths.append(f"results/icml/{name}")
    for name in ("joint_decode_weather.json", "joint_decode_weather_sources.csv", "joint_decode_motion.json",
                 "joint_decode_motion_sources.csv", "joint_decode_replay.json", "spectral_guard.json",
                 "spectral_guard_sources.csv", "spectral_guard_replay.json", "spectral_guard_oracle.csv",
                 "spectral_guard_marginals.json", "hydraulic_guard.json", "hydraulic_guard_profiles.csv",
                 "hydraulic_guard_replay.json", "native_noise.json", "native_noise_sources.csv", "native_noise_oracle.csv",
                 "twin_native_noise.json", "twin_native_noise_runs.csv", "twin_native_noise_replay.json",
                 "native_adaptive_minimax.csv", "native_adaptive_separation.csv",
                 "native_adaptive_weather.json", "native_adaptive_weather_sites.csv", "native_gaussian.json",
                 "native_colored.json", "native_colored_diagnostics.json", "native_colored_runs.csv.gz",
                 "native_colored_check.json", "native_colored_balance.json",
                 "native_menu.json", "native_menu_sites.csv", "native_menu_replay.json",
                 "native_slack.json", "native_slack_sites.csv", "native_slack_replay.json", "native_slack_oracle.csv",
                 "native_exchange_weather.json", "native_exchange_weather_units.csv", "native_exchange_weather_replay.json",
                 "native_exchange_physical.json", "native_exchange_physical_units.csv", "native_exchange_physical_replay.json",
                 "native_exchange_oracle.json", "native_exchange_weather_future_replay.json",
                 "native_exchange_physical_future_replay.json",
                 "native_air.json", "native_air_checks.json", "native_air_later.csv", "native_air_panels.csv",
                 "native_air_replay.json", "native_neighbors.json", "native_neighbors_batches.csv",
                 "native_neighbors_replay.json", "native_availability.json", "native_availability_batches.csv",
                 "native_availability_sites.csv", "native_availability_replay.json",
                 "native_availability_robust.json", "native_count_code.json", "native_count_variance.json",
                 "native_wire.json", "native_product.json", "native_product_sites.csv",
                 "native_sciospec.json", "native_sciospec_files.csv", "native_sciospec_controls.json",
                 "native_sciospec_controls.csv", "native_sciospec_check.json", "native_budget.json",
                 "native_budget_files.csv", "native_budget_noise.csv", "native_triplet.json", "native_triplet_sites.csv",
                 "native_triplet_checks.json", "native_triplet_electrode.json", "native_triplet_electrode_files.csv",
                 "native_consensus_controls.json", "native_consensus_weather.json", "native_consensus_weather_files.csv",
                 "native_consensus_electrode.json", "native_consensus_electrode_files.csv", "native_delayed.json",
                 "native_delayed_controls.json", "native_delayed_sites.csv", "native_delayed_replay.json",
                 "native_report.json", "native_report_physical.json", "native_report_controls.json",
                 "native_report_grid.json", "native_report_grid_sources.csv", "native_report_sites.csv", "native_report_physical_runs.csv",
                 "native_margin_controls.json", "native_margin_weather.json", "native_margin_weather_files.csv",
                 "native_margin_physical.json", "native_margin_physical_files.csv",
                 "native_risk_controls.json", "native_risk_weather.json", "native_risk_weather_files.csv",
                 "native_scout_controls.json", "native_scout_weather.json", "native_scout_weather_files.csv",
                 "native_scout_physical.json", "native_scout_physical_files.csv",
                 "native_bounded_controls.json", "native_bounded_weather.json", "native_bounded_weather_files.csv",
                 "native_eit.json", "native_eit_cases.csv",
                 "native_stop_controls.json", "native_stop_weather.json", "native_stop_weather_files.csv",
                 "native_stop_physical.json", "native_stop_physical_files.csv",
                 "native_chrono_controls.json", "native_chrono_weather.json", "native_chrono_weather_files.csv",
                 "native_chrono_physical.json", "native_chrono_physical_files.csv",
                  "native_chrono_weather_same_domain.json", "native_chrono_physical_same_domain.json",
                 "native_recal_controls.json", "native_recal_weather.json", "native_recal_weather_files.csv",
                  "native_recal_physical.json", "native_recal_physical_files.csv",
                 "native_sparsecal_controls.json", "native_sparsecal_weather.json", "native_sparsecal_weather_files.csv",
                 "native_sparsecal_physical.json", "native_sparsecal_physical_files.csv", "native_sparsecal_diagnostics.json",
                 "native_wisdm.json", "native_wisdm_fit.json", "native_regret.json", "native_value.json", "native_gain.json", "native_terminal.json", "native_batch.json", "native_innovation.json", "native_scale.json", "native_gain_bounds.json", "native_paid_bounds.json", "native_certify_early.json", "native_realized_certificate.json", "native_realized_check.json"):
        paths.append(f"results/icml/{name}")
    for scene in ("foil", "fsi", "convection"):
        for suffix in ("bank_inputs.csv", "bank.csv", "pilot_inputs.csv", "pilot.csv", "axis_pilot.csv",
                       "axis_lock.json", "lock.json", "confirm_inputs.csv", "confirm_directions.csv", "test_inputs.csv", "test.csv", "swap.csv", "directions.csv"):
            paths.append(f"results/icml/packet_{scene}_{suffix}")
    members = {p:(ROOT/p).read_bytes() for p in paths}
    members["README.txt"] = (ROOT/"configs/icml/reviewer.txt").read_bytes()
    packages = ("matplotlib", "numpy", "pandas", "requests", "h5py", "scipy", "torch", "torchvision", "tqdm", "einops", "PyYAML")
    lock = (ROOT/"configs/environment.lock").read_text().splitlines()
    members["configs/requirements.txt"] = ("\n".join(x for x in lock if x.partition("==")[0] in packages)+"\n").encode()
    rows = [f"{hashlib.sha256(buf).hexdigest()}  {name}\n" for name,buf in sorted(members.items())]
    members["SHA256SUMS"] = "".join(rows).encode()
    with zipfile.ZipFile(OUT,"w") as archive:
        for name,buf in sorted(members.items()):
            entry=zipfile.ZipInfo(name,date_time=(2026,12,1,0,0,0))
            entry.external_attr=0o644<<16
            archive.writestr(entry,buf,compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)
    print(len(members), "members", OUT.stat().st_size, "bytes")


if __name__=="__main__":
    main()

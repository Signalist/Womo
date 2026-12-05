#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source env.sh
mkdir -p results/icml cache/tmp
fetch_twin() {
    mkdir -p data/packet_value/twin_native_noise
    local twin_zip=data/packet_value/twin_native_noise/twin.zip
    if [[ ! -f "$twin_zip" ]]; then
      curl -fsSL --retry 2 --max-time 300 'https://archive.ics.uci.edu/static/public/361/twin%2Bgas%2Bsensor%2Barrays.zip' -o "$twin_zip.part"
      mv "$twin_zip.part" "$twin_zip"
    fi
    local twin_sha=$(python -c 'import json; print(json.load(open("configs/icml/twin_native_noise_fit.json"))["archive_sha256"])')
    printf '%s  %s\n' "$twin_sha" "$twin_zip" | sha256sum -c -
}
case "${1:-stats}" in
  stats)
    python src/panel_audit.py stats
    python src/falkenberg_audit.py stats
    python src/panel_complete.py
    python src/mixed_budget.py
    python src/gaussian_allocation.py
    python src/directional_noise.py
    python src/miluv_noise_replay.py stats
    python src/turbine_power.py stats
    python src/deployment_geometry.py
    python src/ndbc_deployment.py stats
    python src/native_pair.py stats
    python src/joint_decode_experiment.py stats weather
    python src/joint_decode_experiment.py stats motion
    python src/spectral_guard_experiment.py stats
    python src/hydraulic_guard.py stats
    python src/native_noise_study.py stats
    python src/twin_native_noise.py stats
    python src/native_adaptive_weather.py stats
    python src/native_gaussian_check.py
    python src/native_colored_replay.py stats
    python src/native_colored_check.py
    python src/native_colored_balance.py
    python src/native_menu_weather.py stats
    python src/native_slack_weather.py stats
    python src/native_exchange_weather.py stats
    python src/native_exchange_weather.py physical-stats
    python src/native_product.py stats
    python src/native_triplet.py stats
    python src/native_triplet_electrode.py stats
    python src/native_consensus.py stats
    python src/native_delayed.py stats
    python src/native_report.py stats
    python src/native_report_physical.py stats
    python src/native_margin.py stats
    python src/native_risk.py stats
    python src/native_scout.py stats
    python src/native_bounded.py stats
    python src/native_eit.py stats
    python src/native_stop.py stats
    python src/native_chrono.py stats
    python src/native_recal.py stats
    python src/native_sparsecal.py stats
    python src/native_wisdm.py stats
    python src/native_regret.py stats
    python src/native_value.py stats
    python src/native_gain.py stats
    python src/native_terminal.py stats
    python src/native_batch.py stats
    python src/native_innovation.py stats
    python src/native_paid_bounds.py stats
    python src/native_certify_early.py stats
    python src/native_realized_certificate.py stats
    python src/native_swap_audit.py stats
    python src/native_scale.py stats
    python src/native_air.py stats
    python src/native_neighbors_air.py stats
    python src/native_availability.py stats
    python src/spectrum_audit.py check
    python src/bias_transfer.py stats
    python src/bias_figure.py
    python src/mri_planes.py stats
    python src/cook_decision.py stats
    python src/acoustic_audit.py stats
    python src/configurable_acoustic.py stats
    python src/spectrum_figure.py
    python src/channel_verification.py --geometry-only
    python src/directional_audit.py check
    python src/three_direction.py check
    python src/imu_audit.py stats
    python src/sensor_transfer.py stats
    python src/packet_stats.py stats
    python src/directional_audit.py stats
    python src/three_direction.py stats
    python src/channel_tail.py stats
    python src/channel_figure.py
    ;;
  panel)
    python src/panel_data.py fit
    python src/panel_data.py test
    python src/panel_audit.py panels
    python src/panel_audit.py stats
    python src/panel_replay.py
    ;;
  joint-decode)
    mkdir -p data/packet_value/joint_decode
    joint_decode_archive=data/packet_value/joint_decode/dsa.zip
    if [[ ! -f "$joint_decode_archive" ]]; then
      curl -fsSL --retry 2 --max-time 900 'https://archive.ics.uci.edu/ml/machine-learning-databases/00256/data.zip' -o "$joint_decode_archive.part"
      mv "$joint_decode_archive.part" "$joint_decode_archive"
    fi
    printf '%s  %s
' f42ad7744ecf14151c9fa3a86dfb5b24de9d7cb7ffe956ef5de242983459c77e "$joint_decode_archive" | sha256sum -c -
    for cohort in weather motion; do
      python src/joint_decode_experiment.py fit "$cohort"
      python src/joint_decode_experiment.py test "$cohort"
    done
    python src/joint_decode_replay.py
    ;;
  spectral-guard)
    python src/spectral_guard_experiment.py test
    python src/spectral_guard_check.py replay
    ;;
  hydraulic-guard)
    python src/hydraulic_guard.py fit
    python src/hydraulic_guard.py test
    python src/hydraulic_guard_replay.py
    ;;
  native-noise)
    python src/native_noise_study.py test
    ;;
  twin-noise)
    fetch_twin
    python src/twin_native_noise.py fit
    python src/twin_native_noise.py test
    python src/twin_native_replay.py
    ;;
  adaptive-weather)
    python src/native_adaptive_weather.py replay
    ;;
  native-gaussian)
    python src/native_gaussian_check.py
    ;;
  native-colored)
    fetch_twin
    python src/native_colored_source.py
    python src/native_colored_replay.py test
    python src/native_colored_check.py
    python src/native_colored_balance.py
    ;;
  native-menu)
    python src/native_menu_weather.py test
    python src/native_menu_replay.py
    ;;
  native-slack)
    python src/native_slack_weather.py test
    python src/native_slack_check.py replay
    ;;
  native-exchange)
    python src/native_exchange_check.py oracle
    python src/native_exchange_weather.py test
    python src/native_exchange_check.py weather
    python src/native_exchange_future_replay.py weather
    ;;
  native-exchange-physical)
    fetch_twin
    python src/native_exchange_physical.py test
    python src/native_exchange_check.py physical
    python src/native_exchange_future_replay.py physical
    ;;
  native-air)
    python src/native_air.py test
    python src/native_air_replay.py replay
    ;;
  native-neighbors)
    python src/native_neighbors_air.py test
    python src/native_neighbors_replay.py replay
    ;;
  native-availability)
    python src/native_availability.py test
    python src/native_availability_replay.py replay
    python src/native_availability_robust.py
    ;;
  native-count-code)
    python src/native_count_code_check.py
    python src/native_count_variance.py
    ;;
  native-wire)
    python src/native_wire_check.py
    ;;
  native-sciospec)
    python src/native_sciospec_source.py "${@:2}"
    python src/native_sciospec.py
    python src/native_sciospec_check.py
    ;;
  native-triplet)
    python src/native_triplet.py check
    python src/native_triplet.py test
    python src/native_triplet_electrode.py test "${@:2}"
    ;;
  native-consensus)
    python src/native_consensus.py controls
    python src/native_consensus.py weather
    python src/native_consensus.py electrode "${@:2}"
    ;;
  native-delayed)
    python src/native_delayed.py controls
    python src/native_delayed.py test
    python src/native_delayed.py verify
    ;;
  native-report)
    fetch_twin
    python src/native_report.py controls
    python src/native_report.py test
    python src/native_report_physical.py test
    python src/native_report_grid.py
    ;;
  native-margin)
    fetch_twin
    python src/native_margin.py controls
    python src/native_margin.py weather
    python src/native_margin.py physical
    ;;
  native-risk)
    python src/native_risk.py controls
    python src/native_risk.py weather
    ;;
  native-scout)
    fetch_twin
    python src/native_scout.py controls
    python src/native_scout.py weather
    python src/native_scout.py physical
    ;;
  native-bounded)
    python src/native_bounded.py controls
    python src/native_bounded.py weather
    ;;
  native-eit)
    python src/native_eit.py test
    ;;
  native-stop)
    fetch_twin
    python src/native_stop.py controls
    python src/native_stop.py weather
    python src/native_stop.py physical
    ;;
  native-chrono)
    fetch_twin
    python src/native_chrono.py controls
    python src/native_chrono.py weather
    python src/native_chrono.py physical
    python src/native_chrono.py diagnostic
    ;;
  native-recal)
    fetch_twin
    python src/native_recal.py controls
    python src/native_recal.py weather
    python src/native_recal.py physical
    ;;
  native-sparsecal)
    fetch_twin
    python src/native_sparsecal.py controls
    python src/native_sparsecal.py weather
    python src/native_sparsecal.py physical
    python src/native_sparsecal.py diagnostic
    ;;
  native-wisdm)
    python src/native_wisdm.py run
    ;;
  native-regret)
    python src/native_regret.py run
    ;;
  native-value)
    python src/native_value.py run
    ;;
  native-gain)
    python src/native_gain.py run
    ;;
  native-terminal)
    python src/native_terminal.py run
    ;;
  native-batch)
    python src/native_batch.py run
    ;;
  m3-transfer)
    if [[ ! -x cache/icml/m3-reader/bin/python ]]; then
      python -m venv --system-site-packages cache/icml/m3-reader
    fi
    cache/icml/m3-reader/bin/python -m pip install --disable-pip-version-check -r configs/icml/m3-requirements.txt
    if [[ ! -f cache/icml/m4-verification/inputs.json ]]; then
      python src/m4_archive.py --prepare
    fi
    cache/icml/m3-reader/bin/python src/m3_transfer.py
    cache/icml/m3-reader/bin/python src/m3_nomination.py
    cache/icml/m3-reader/bin/python src/m3_transfer_check.py
    python src/m3_transfer_figure.py
    ;;
  m4-risk)
    python src/m4_risk.py
    python src/m4_risk_prices.py --prepared
    python src/m4_risk_discovery.py --prepared
    python src/m4_risk_check.py --prepared
    ;;
  m4-verification)
    python src/m4_verification.py
    python src/m4_verification_check.py
    ;;
  forecast-order)
    mkdir -p data/packet_value/ndbc
    python src/forecast_order.py
    python src/forecast_order_check.py
    python src/forecast_order_figure.py
    ;;
  forecast-suffix)
    for archive in screen layout; do
      python src/act5_invariance.py "$archive"
      python src/forecast_suffix.py "$archive"
    done
    python src/forecast_suffix.py weather
    python src/forecast_suffix_check.py
    python src/forecast_suffix_weather_check.py
    ;;
  act5-acquisition)
    python src/act5_acquisition.py cal
    python src/act5_acquisition.py test
    python src/act5_screen.py
    python src/act5_screen.py --layouts
    python src/act5_acquisition_check.py
    ;;
  archive-acquisition)
    python src/archive_acquisition_check.py theory
    for domain in weather burgers reaction; do
      python src/archive_acquisition.py "$domain"
      python src/archive_acquisition_test.py "$domain"
      python src/archive_acquisition_check.py "$domain"
    done
    ;;
  switch-veto)
    python src/switch_veto_check.py theory
    python src/switch_veto_coverage.py theory
    python src/switch_veto_menu.py theory
    python src/switch_veto_allocation.py theory
    for domain in weather burgers reaction; do
      python src/switch_veto.py fit "$domain"
      python src/switch_veto.py test "$domain"
      python src/switch_veto_stats.py "$domain"
      python src/switch_veto_integer.py "$domain"
      python src/switch_veto_check.py "$domain"
      python src/switch_veto_coverage.py "$domain"
      python src/switch_veto_menu.py "$domain"
      python src/switch_veto_allocation.py "$domain"
    done
    python src/switch_veto_figure.py
    ;;
  decision-share)
    python src/decision_share_check.py theory
    python src/decision_share_oracle.py check
    python src/decision_share_price.py check
    for domain in weather burgers reaction; do
      python src/decision_share.py "$domain"
      python src/decision_share_check.py "$domain"
      python src/decision_share_oracle.py "$domain"
    done
    python src/decision_share_oracle.py abstain
    for domain in weather burgers reaction shear_flow planetswe; do
      python src/decision_share_price.py "$domain"
    done
    ;;
  scalar-audit)
    python src/scalar_audit.py fit
    python src/scalar_audit.py test
    python src/scalar_audit_check.py
    ;;
  cutoff-audit)
    python src/cutoff_audit.py fit
    python src/cutoff_audit.py test
    python src/cutoff_audit_check.py
    ;;
  envelope-audit)
    python src/envelope_audit.py fit
    python src/envelope_audit.py test
    ;;
  severity-audit)
    python src/severity_audit.py fit
    python src/severity_audit.py test
    python src/severity_audit.py confirm
    python src/severity_audit_check.py
    ;;
  foil-cap)
    python src/foil_cap.py fetch --stage cal
    python src/foil_cap.py score --stage cal --workers 8 --threads 2
    python src/foil_cap.py fit
    python src/foil_cap.py fetch --stage test
    python src/foil_cap.py score --stage test --workers 8 --threads 2
    python src/foil_cap.py summary
    python src/foil_cap_check.py
    ;;
  forecast-update-cap)
    python src/forecast_update_cap.py
    python src/forecast_update_cap_check.py
    python src/forecast_update_cap.py --transfer
    python src/forecast_update_cap_check.py --transfer
    ;;
  forecast-assimilation)
    python src/forecast_assimilation.py
    python src/forecast_assimilation_check.py
    python src/forecast_update_parts.py
    ;;
  forecast-value)
    python src/forecast_value.py
    python src/forecast_value_check.py
    ;;
  forecast-followthrough)
    python src/forecast_followthrough.py
    python src/forecast_followthrough_check.py
    ;;
  sparse-reserve)
    python src/sparse_reserve.py
    python src/sparse_reserve_check.py
    python src/sparse_reserve_figure.py
    ;;
  ranked-reserve)
    python src/ranked_reserve.py
    python src/ranked_reserve_check.py
    ;;
  native-swap)
    python src/native_swap_audit.py run
    python src/native_swap_check.py
    python src/native_swap_figure.py
    ;;
  native-realized)
    python src/native_paid_bounds.py run
    python src/native_certify_early.py run
    python src/native_realized_certificate.py run
    python src/native_realized_check.py
    ;;
  native-scale)
    python src/native_scale.py run
    ;;
  native-innovation)
    python src/native_innovation.py run
    ;;
  native-budget)
    python src/native_sciospec_source.py --steady-subset "${@:2}"
    python src/native_budget.py
    ;;
  native-product)
    python src/native_product.py test
    ;;
  native-pair)
    python src/native_pair.py fit
    python src/native_pair.py test
    python src/native_pair_replay.py
    python src/native_pair_replay.py --oracle
    ;;
  miluv)
    python src/miluv_noise_source.py fetch
    python src/miluv_noise_source.py parse
    python src/miluv_noise_replay.py pilot
    python src/miluv_noise_replay.py test
    ;;
  ndbc)
    python src/ndbc_deployment.py fit --download
    python src/ndbc_deployment.py test --download
    python src/ndbc_deployment_replay.py
    ;;
  turbine)
    python src/turbine_source.py all
    python src/turbine_source.py transfer
    python src/turbine_power.py fit
    python src/turbine_power.py pilot
    python src/turbine_power.py test
    python src/turbine_power.py transfer
    python src/turbine_power_replay.py
    ;;
  falkenberg)
    python src/falkenberg_audit.py fetch
    python src/falkenberg_audit.py fit
    python src/falkenberg_audit.py pilot
    python src/falkenberg_audit.py test
    python src/falkenberg_replay.py
    python src/falkenberg_allocation.py
    ;;
  acoustic)
    python src/acoustic_audit.py fit
    python src/acoustic_audit.py pilot
    python src/acoustic_audit.py test
    python src/acoustic_audit.py stats
    python src/acoustic_replay.py
    python src/configurable_acoustic.py raw
    python src/configurable_acoustic.py stats
    ;;
  bias)
    python src/bias_transfer.py raw
    python src/bias_transfer.py stats
    python src/bias_replay.py
    ;;
  mri)
    if [[ ! -x cache/icml/mri-env/bin/python ]]; then
      python -m venv --system-site-packages cache/icml/mri-env
      cache/icml/mri-env/bin/python -m pip install pydicom==3.0.1
    fi
    python src/mri_source.py all
    cache/icml/mri-env/bin/python src/mri_planes.py fit
    cache/icml/mri-env/bin/python src/mri_planes.py test
    python src/mri_planes.py stats
    cache/icml/mri-env/bin/python src/mri_verify.py
    cache/icml/mri-env/bin/python src/mri_bias.py
    ;;
  cook)
    if [[ ! -f data/packet_value/cook_inlet/THEOM_DEPLOY.2021-07-02.nc ]]; then
      python src/cook_source.py THEOM.Sig500.20210701.nc.zip THEOM_DEPLOY.2021-07-02.nc
    fi
    python src/cook_decision.py fit
    python src/cook_decision.py scout
    python src/cook_decision.py future
    python src/cook_decision.py stats
    python src/cook_check.py
    python src/rank_three_field.py
    ;;
  optimize)
    if [[ ! -x cache/icml/design-env/bin/python ]]; then
      python -m venv --system-site-packages cache/icml/design-env
      cache/icml/design-env/bin/python -m pip install -r configs/icml/design-requirements.txt
    fi
    cache/icml/design-env/bin/python src/spectrum_audit.py optimize
    cache/icml/design-env/bin/python src/spectrum_audit.py acoustic
    cache/icml/design-env/bin/python src/rank_three_check.py
    cache/icml/design-env/bin/python src/directional_noise.py --conic
    cache/icml/design-env/bin/python src/bias_validation.py
    cache/icml/design-env/bin/python src/biased_three_check.py
    cache/icml/design-env/bin/python src/panel_minimax.py
    cache/icml/design-env/bin/python src/panel_allocation.py
    python src/spectrum_figure.py
    ;;
  wearables)
    python src/imu_audit.py fit
    python src/imu_audit.py test
    python src/imu_audit.py stats
    python src/sensor_transfer.py fit
    python src/sensor_transfer.py test
    python src/sensor_transfer.py stats
    python src/channel_verification.py
    python src/channel_tail.py raw
    python src/channel_tail.py stats
    ;;
  foil|fsi|convection)
    bash configs/icml/replay_channels.sh "$1"
    ;;
  *) echo 'Choose stats, panel, joint-decode, spectral-guard, hydraulic-guard, native-noise, twin-noise, adaptive-weather, native-gaussian, native-colored, native-menu, native-slack, native-exchange, native-exchange-physical, native-air, native-neighbors, native-availability, native-count-code, native-wire, native-sciospec, native-triplet, native-consensus, native-delayed, native-report, native-margin, native-risk, native-scout, native-bounded, native-eit, native-stop, native-chrono, native-recal, native-sparsecal, native-wisdm, native-regret, native-value, native-gain, native-terminal, native-batch, native-innovation, native-scale, native-realized, native-swap, ranked-reserve, sparse-reserve, forecast-followthrough, forecast-value, forecast-assimilation, forecast-update-cap, foil-cap, severity-audit, envelope-audit, cutoff-audit, scalar-audit, decision-share, switch-veto, archive-acquisition, act5-acquisition, forecast-suffix, forecast-order, m4-verification, m4-risk, m3-transfer, native-budget, native-product, native-pair, miluv, ndbc, turbine, falkenberg, acoustic, bias, mri, cook, optimize, wearables, foil, fsi or convection.' >&2; exit 2 ;;
esac

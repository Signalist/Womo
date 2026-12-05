"""Build the reproducible supplement for the current sensor-purchase manuscript."""
import ast
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
PAPER = Path("paper/icml2027")
OUT = ROOT / PAPER / "supplement.zip"
ENTRYPOINTS = ("native_paid_bounds", "native_certify_early", "native_realized_certificate",
               "native_realized_check", "native_swap_audit", "native_swap_check", "native_swap_figure",
               "ranked_reserve", "ranked_reserve_check", "sparse_reserve", "sparse_reserve_check",
               "sparse_reserve_figure", "forecast_followthrough", "forecast_followthrough_check",
               "forecast_value", "forecast_value_check", "forecast_assimilation",
               "forecast_assimilation_check", "forecast_update_parts", "forecast_update_cap",
               "forecast_update_cap_check", "foil_cap", "foil_cap_check", "severity_audit",
               "severity_audit_check", "envelope_audit", "cutoff_audit", "cutoff_audit_check",
               "scalar_audit", "scalar_audit_check")


DECISION_PROGRAMS = ("decision_share", "decision_share_check", "decision_share_oracle", "decision_share_price",
                     "switch_veto", "switch_veto_stats", "switch_veto_integer", "switch_veto_check", "switch_veto_figure",
                     "switch_veto_coverage", "switch_veto_menu", "switch_veto_allocation",
                     "archive_acquisition", "archive_acquisition_test", "archive_acquisition_check",
                     "act5_acquisition", "act5_screen", "act5_acquisition_check", "act5_invariance",
                     "forecast_suffix", "forecast_suffix_check", "forecast_suffix_weather_check",
                     "forecast_order", "forecast_order_check", "forecast_order_figure", "m4_verification", "m4_verification_check",
                     "m4_risk", "m4_risk_discovery", "m4_risk_prices", "m4_risk_check",
                     "m3_transfer", "m3_transfer_check", "m3_nomination", "m3_transfer_figure")


def local_sources():
    pending = list(ENTRYPOINTS + DECISION_PROGRAMS)
    paths = set()
    while pending:
        path = Path("src") / (pending.pop() + ".py")
        if path in paths:
            continue
        paths.add(path)
        for node in ast.walk(ast.parse((ROOT / path).read_text())):
            if isinstance(node, ast.ImportFrom):
                names = [node.module] if node.module else []
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                continue
            pending.extend(name for name in names if (ROOT/"src"/(name+".py")).is_file())
    return paths


def main():
    paths = local_sources()
    paths.update(PAPER / name for name in ("main.tex", "audit_purchases.tex", "audit_proofs.tex",
                                           "audit_followthrough.tex", "audit_update_caps.tex", "audit_weighted.tex",
                                           "audit_severity_proofs.tex", "audit_cutoff.tex", "audit_scalar.tex", "audit_decision.tex",
                                           "audit_decision_proofs.tex", "switch_veto.tex", "switch_veto_appendix.tex",
                                           "archive_acquisition.tex", "native_acquisition.tex", "native_acquisition_appendix.tex", "audit_decision_prices.tex",
                                           "forecast_suffix.tex", "forecast_suffix_appendix.tex",
                                           "forecast_order.tex", "forecast_order_appendix.tex",
                                           "m4_verification.tex", "m4_verification_appendix.tex", "m4_risk.tex", "m4_risk_appendix.tex", "m3_transfer.tex", "refs.bib", "build.sh"))
    paths.update(p.relative_to(ROOT) for p in (ROOT/PAPER/"style").iterdir() if p.is_file())
    paths.add(Path("env.sh"))
    configs = ("channel_analysis.sh", "native_chrono.json", "native_menu_fit.json", "joint_decode_weather_lock.json",
               "native_paid_bounds.md", "native_paid_bounds_sources.json", "native_certify_early.md",
               "native_certify_early_sources.json", "native_realized_certificate.md",
               "native_realized_certificate_sources.json", "native_swap_audit.md",
               "native_swap_fields.json", "native_swap_weather.json", "ranked_reserve.md",
               "ranked_fields.json", "ranked_weather.json", "sparse_reserve.md",
               "sparse_fields.json", "sparse_weather.json", "forecast_followthrough.md",
               "forecast_followthrough_assets.json", "forecast_value.md", "forecast_assimilation.md",
               "forecast_assimilation_table.sha256", "forecast_update_cap.md",
               "forecast_cap_transfer.md", "forecast_cap_transfer.sha256", "foil_cap.md",
               "foil_cap_ranges.json", "foil_cap_windows.json", "foil_cap_assets.json",
               "foil_selection_windows.json", "foil-requirements.txt", "severity_audit.md",
               "severity_confirmation.md", "severity_scales.json", "severity_weather.json",
               "severity_fields.json", "severity_confirm_weather.json", "severity_confirm_fields.json",
               "envelope_audit.md", "envelope_scales.json", "envelope_weather.json", "envelope_fields.json",
               "cutoff_audit.md", "cutoff_stations.txt", "cutoff_fields.json", "cutoff_weather.json", "cutoff_values.json",
               "scalar_audit.md", "scalar_prices.json", "scalar_weather.json", "scalar_fields.json", "scalar_stations.txt",
               "decision_share.md", "decision_share_stations.txt", "decision_share_weather.json",
               "switch_veto.md", "veto_stations.txt", "veto_weather.json",
               "archive_acquisition.md", "acquisition_stations.txt", "acquisition_weather.json",
               "act5_acquisition.md", "act5_feasibility.md", "act5_acquisition.json", "act5_screen.md",
               "act5_screen.json", "act5_layout.md", "act5_layout.json", "act5_invariance.md",
               "forecast_suffix.md", "suffix_stations.json", "suffix_weather.json", "forecast_order.md", "order_weather.json", "m4_verification.md", "m4_verification.json", "m4_risk.md", "m3_transfer.md", "m3-requirements.txt")
    paths.update(Path("configs/icml")/name for name in configs)
    paths.update(Path("results/icml")/(name+".json") for name in ENTRYPOINTS if not name.endswith("_figure"))
    paths.update(Path("results/icml") / name for name in
                 ("forecast_cap_transfer.json", "forecast_cap_transfer_check.json"))
    paths.update(Path("results/icml") / name for name in
                 ("foil_cap_lock.json", "foil_cap_cal_terms.csv", "foil_cap_test_terms.csv",
                  "foil_cap_predictions.csv"))
    paths.add(Path("results/icml/severity_confirmation.json"))
    paths.update(Path(f"results/icml/{prefix}_{domain}_windows.csv")
                 for prefix in ("severity","severity_confirm","envelope","cutoff","scalar")
                 for domain in ("weather","shear_flow","planetswe"))
    paths.update(Path(f"results/icml/scalar_{domain}_trials.csv")
                 for domain in ("weather","shear_flow","planetswe"))
    paths.update(Path(f"results/icml/decision_price_{domain}.{ext}")
                 for domain in ("weather","burgers","reaction","shear_flow","planetswe") for ext in ("csv","json"))
    paths.update(Path(f"results/icml/switch_veto_{suite}_check.json")
                 for suite in ("theory","coverage","menu","allocation"))
    paths.add(Path("results/icml/switch_veto_weather_sites.json"))
    paths.add(Path("results/icml/switch_veto_frontier.pdf"))
    paths.update(Path(f"results/icml/{stem}.{ext}") for stem in
                 ("act5_acquisition_cal","act5_acquisition_test","act5_screen","act5_layout") for ext in ("json","csv"))
    paths.update(Path(f"results/icml/act5_invariance_{phase}.{ext}")
                 for phase in ("screen","layout") for ext in ("json","csv"))
    paths.update(Path(f"results/icml/forecast_suffix_{phase}.{ext}")
                 for phase in ("screen","layout","weather") for ext in ("json","csv.gz"))
    paths.update(Path(f"results/icml/{name}.json") for name in
                 ("act5_acquisition_check","forecast_suffix_check","forecast_suffix_weather_check"))
    paths.update(Path("results/icml")/name for name in ("forecast_order_weather.csv.gz", "forecast_order_weather.json",
                                                        "forecast_order_check.json", "forecast_order_price.pdf"))
    paths.update(Path("results/icml")/name for name in ("m4_verification.json", "m4_verification_check.json",
                                                        "m4_verification_certificates.csv.gz", "m4_risk.json", "m4_risk_prices.json",
                                                        "m4_risk_discovery.json", "m4_risk_check.json",
                                                        "m4_risk_trials.csv.gz", "m4_risk_discovery_trials.csv.gz",
                                                        "m3_transfer.json", "m3_transfer_check.json", "m3_nomination.json",
                                                        "m3_transfer_trials.csv.gz", "m3_transfer_certificates.csv.gz",
                                                        "m3_nomination_trials.csv.gz", "m3_transfer_price.pdf"))
    paths.add(Path("results/icml/archive_acquisition_theory_check.json"))
    paths.add(Path("results/icml/archive_acquisition_weather_sites.json"))
    paths.update(Path(f"results/icml/archive_acquisition_{domain}{tail}")
                 for domain in ("weather","burgers","reaction")
                 for tail in (".json","_check.json","_pilot.json","_test.csv.gz"))
    for domain in ("weather","burgers","reaction"):
        paths.add(Path(f"configs/icml/switch_veto_{domain}_fit.json"))
        paths.update(Path(f"results/icml/switch_veto_{domain}{tail}") for tail in
                     (".json","_check.json","_integer.json","_coverage.json","_menu.json","_allocation.json","_cal.csv.gz","_test.csv.gz"))
    paths.add(Path("results/icml/decision_abstention.json"))
    paths.add(Path("results/icml/decision_share_theory_check.json"))
    for domain in ("weather","burgers","reaction"):
        paths.add(Path(f"results/icml/decision_share_{domain}_check.json"))
        paths.update(Path(f"results/icml/{stem}_{domain}.{ext}")
                     for stem in ("decision_share","decision_frontier") for ext in ("csv","json"))
    paths.add(Path("results/icml/native_swap_curve.pdf"))
    paths.add(Path("results/icml/sparse_reserve_figure.pdf"))
    manifest = ROOT / "configs/icml/forecast_followthrough_assets.json"
    paths.update(Path(name) for name in json.loads(manifest.read_text()))
    paths.update(Path(f"results/icml/{experiment}_{name}.csv")
                 for experiment in ("forecast_followthrough", "forecast_value", "forecast_assimilation",
                                    "forecast_update_cap", "forecast_cap_transfer")
                 for name in ("burgers", "reaction"))
    members = {p.as_posix(): (ROOT/p).read_bytes() for p in paths}
    members["README.txt"] = (ROOT/"configs/icml/purchase_reviewer.txt").read_bytes()
    packages = {"numpy", "pandas", "matplotlib", "scipy", "requests", "numba", "llvmlite"}
    lines = (ROOT/"configs/environment.lock").read_text().splitlines()
    members["configs/requirements.txt"] = ("\n".join(line for line in lines if line.partition("==")[0] in packages)+"\n").encode()
    members["SHA256SUMS"] = "".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n"
                                     for name,data in sorted(members.items())).encode()
    with NamedTemporaryFile(dir=OUT.parent,suffix=".zip",delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        with ZipFile(staged,"w") as archive:
            for name,data in sorted(members.items()):
                entry = ZipInfo(name,date_time=(2026,12,1,0,0,0))
                entry.external_attr = 0o644 << 16
                archive.writestr(entry,data,compress_type=ZIP_DEFLATED,compresslevel=6)
        staged.chmod(0o644)
        staged.replace(OUT)
    finally:
        staged.unlink(missing_ok=True)
    print(len(members),"members",OUT.stat().st_size,"bytes")


if __name__=="__main__":
    main()

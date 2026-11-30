"""Create the blinded review ZIP from an explicit manifest of research artifacts."""
import hashlib
import io
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper/icml2027/supplement.zip"


def main():
    members = {}
    def add(path, rel=None):
        file = ROOT / path
        members[rel or str(path)] = file.read_bytes()

    for stem in ("world", "observer", "branches", "feedback", "matched_control", "matched_learning",
                 "matched_neural_control", "matched_stats", "matched_transfer", "matched_audit",
                 "innovation_control", "innovation_response", "revision_stats", "revision_figures",
                 "revision_audit", "pendulum_model", "pendulum_control", "pendulum_native_replay", "pendulum_observers", "icml_figures", "icml_verify", "matched_aperiodic", "aperiodic_replay", "aperiodic_timeouts", "wake_fetch", "wake_eval", "wake_stats", "wake_audit", "buoyancy_fetch", "buoyancy_eval",
                 "buoyancy_stats", "buoyancy_audit", "hydro_fetch", "hydro_eval", "hydro_stats", "hydro_audit", "flow_verify", "flow_figure",
                 "selection_data", "selection_forecasts", "selection_rules", "selection_audit",
                 "selection_verify", "selection_tables", "selection_response", "selection_figure", "forcing_duration", "duration_audit", "grid_area", "long_flow", "long_flow_stats",
                 "flow_policy_train", "policy_seed_eval"):
        add(f"src/{stem}.py")
    for file in ("env.sh", "configs/selected.json", "configs/icml/reproduce.sh", "configs/icml/matched.md",
                 "configs/icml/innovation.md", "configs/icml/pendulum.md", "configs/icml/pendulum_observers.md", "configs/icml/gym.lock",
                 "configs/icml/neural.md", "configs/icml/aperiodic.md", "configs/icml/cylinder_wake.md","configs/icml/buoyancy.md","configs/icml/kolmogorov.md",
                 "configs/icml/wake_assets.json","configs/icml/wake_windows.json","configs/icml/hydro_assets.json",
                 "configs/icml/buoyancy_assets.json","configs/icml/convection-requirements.txt","configs/icml/hydro-requirements.txt",
                 "configs/icml/selection_assets.json", "configs/icml/foil_selection_windows.json",
                 "configs/icml/controlled_cylinder_selection_windows.json", "configs/icml/prospective_flow.md",
                 "configs/icml/forcing_duration.md", "configs/icml/forcing_duration_windows.json", "configs/icml/reading_response.md",
                 "configs/icml/foil-requirements.txt", "configs/icml/long_flow_control.md", "configs/icml/policy_seeds.md",
                 "configs/icml/grid_area.md", "configs/icml/grid_area_assets.json",
                 "results/burgers_fit.npz","results/reaction_fit.npz"):
        add(file)
    for path in sorted((ROOT/"results/icml").glob("*")):
        if not path.name.startswith("wuppertal_") and path.suffix in (".csv", ".gz", ".json", ".pdf", ".tex"):
            add(path.relative_to(ROOT))
    fits = sorted((ROOT/"runs/icml/learned").glob("*/best.pt"))
    if len(fits) != 10:
        raise ValueError("All ten selected checkpoints are required")
    external_fits=sorted((ROOT/"runs/icml/pendulum").glob("*/best.pt"))
    if len(external_fits)!=5:
        raise ValueError("All five selected Pendulum fits are required")
    matched_fits = sorted((ROOT/"runs/icml/pendulum_observers").glob("*/*/best.pt"))
    if len(matched_fits) != 10:
        raise ValueError("The matched comparison requires five fits of each observer")
    for fit in fits + external_fits + matched_fits:
        add(fit.relative_to(ROOT))
        add(fit.with_name("curve.csv").relative_to(ROOT))
    policy_weights = sorted((ROOT/"runs/icml/flow_policies").glob("*/s*/final.msgpack"))
    if len(policy_weights) != 8:
        raise ValueError("The native policy comparison requires four new PPO and four GPPO weights")
    for fit in policy_weights:
        add(fit.relative_to(ROOT))
    add("configs/icml/reviewer.txt", "README.txt")
    lock = (ROOT/"configs/environment.lock").read_text().splitlines()
    dependencies = ("matplotlib==","numpy==","pandas==","requests==","scikit-learn==","scipy==","torch==")
    selected = [line for line in lock if line.startswith(dependencies)]
    assert len(selected) == len(dependencies)
    # The recorded vendor pre-release of PyTorch is a provenance fact. Ordinary
    # CPU distributions can provide the same public training and inference APIs.
    extras = ("einops==","torchvision==","h5py==","pyarrow==","PyYAML==","tqdm==")
    members["configs/publisher-runtime.txt"] = ("\n".join(line for line in lock if line.startswith(extras))+"\n").encode()
    members["configs/requirements.txt"] = ("\n".join(selected)+"\n").encode()
    manifest = "".join(f"{hashlib.sha256(buf).hexdigest()}  {name}\n" for name,buf in sorted(members.items()))
    members["SHA256SUMS"] = manifest.encode()
    stream = io.BytesIO()
    with zipfile.ZipFile(stream,"w") as archive:
        for name,buf in sorted(members.items()):
            entry = zipfile.ZipInfo(name,date_time=(2026,11,30,0,0,0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = 0o644 << 16
            archive.writestr(entry,buf,compresslevel=6)
    OUT.write_bytes(stream.getvalue())
    print(len(members),"files,",OUT.stat().st_size,"bytes")


if __name__=="__main__":
    main()

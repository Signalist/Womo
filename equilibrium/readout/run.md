# Execution record

All development, calibration, transfer, and audit code ran locally on x86-64 Intel Xeon Gold 6530 CPU with one numerical thread. Deployment used one client and one solver service on a Unix socket with one provider at a time. No GPU or scheduler job was involved. The development enumeration used existing Berea archives at 238b47a. The two-process service, selector and analysis implementations were committed before the prospective predictions.

| Milestone | Commit or record |
|---|---|
| Freeze acquisition, primary and sensitivity phase laws, split, thresholds and stopping rule | 1be7733 |
| Lock position, tie handling and zero adaptive development ceiling | 5c60c47 |
| Freeze two-process service, independent audit and analysis | 52fae8d |
| Seal per-installation predictions before online releases | 3374d34 |
| Actual online and verification resource counts, versions and seed | [statistics](statistics.json), [deployment timing](deployment-time.txt), [service progress](deployment.log) |

The 512,000,000-byte raw independent CT and its 872-byte producer metadata were read and verified against the depositor SHA-256 values in fetch_core.py. These assets are cached outside version control. A first retrieval attempt for the text file using urllib received HTTP 403. The publisher's documented public URLs served both full files via requests. The raw volume SHA-256 is fca587add843708b7267f75c56f2678d1400382466ae1e2af18dcaa471194ee3. Both data sources publish under CC BY 4.0. The execution log records the full formal deployment including external truth checks, harness, telemetry and writing the archive. The per-interface timings in the report start with a cropped template and use the preregistered service boundary. Method selection, research prediction runs and numerical audit are listed separately. The external data transfer, pre-existing shared environment, and personnel time have no measured lifecycle price.

[Source data and licence](https://data.mendeley.com/datasets/vp2yw9c7jj/1) · [Original Berea collection](https://doi.org/10.6084/m9.figshare.1153794.v2) · [Costs and exact reproduction commands](REPORT.md)

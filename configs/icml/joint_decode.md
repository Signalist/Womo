# Fixed-mask joint decoder: prospective confirmation on new instruments

## Acquisition and prespecified comparison

At issue time, both forecasts use a shared dense prefix. An audit has two groups of nine candidate scalars, three leads by three native channels in each group. It can acquire one native channel per group, held fixed through its three leads. There are nine possible pairs and exactly six scalar values for every budgeted policy. Reuse the same forecast-conditioned probabilities for both principal policies: the independent RMS-proportional probabilities from a common pilot residual covariance, with 1% uniform mass, as in native_pair.md. Both policies share an affine score anchor given by the issued ridge forecast plus a bias fitted on the pilot.

The comparator uses inverse inclusion probability for each selected channel. The candidate solves the single covariance-weighted linear system for the minimum expected MSE decoder on this exact fixed mask law, with covariance regularization of 0.05 times mean diagonal. It is unbiased across the random readout for every realized dense label, just like the comparator. No test data affect probabilities, the coefficients, normalization or their regularization. The 0.05 level was explored only on the already exposed HARTH/HAR70+ datasets and is fixed before external outcomes.

The primary endpoint is the ratio of audit-gap RMSEs for the candidate and inverse-probability rule in the 2025 NDBC test. Report geographic-group resampling, per-group effects, integrated worst-direction variance price and failed regions. Also report the same frozen analysis procedures on the independent UCI Daily and Sports Activities (DSA) source using its own preassigned fit and calibration subjects, the secondary confirmation. Report same-window wrong-winner regret. Include a same-mask conditional linear decoder with possible bias and a deterministic best-pair rule chosen on the modeled audit target. They use the same previsible information and exactly six scalar values. Report no-reading and constant forecast rules. As a later diagnostic compare the two unbiased audit estimates passed through the same affine forecast-choice threshold fitted from the pilot dense audit and future loss gaps. Also report the deterministic best-pair conditional linear decoder aimed directly at the later target on the same budget. All later verification values are hidden from choices. No model selection decisions rely on these exploratory comparisons.

## Primary NDBC study

Use the NOAA NDBC UTC standard meteorological files and the field validity rules and scales of ndbc_deployment.md. At each full UTC day partition into midnight and noon starts, obtaining disjoint 12-hour episodes with all three variables present and realized recording timestamp spacings of 30-90 minutes. The first three observations are the common prefix. At its end issue forecasts for all nine remaining hours. The two audit groups are the first and second triplets of these forecast hours, and the deployment score uses the final triplet. Train the standardized ridge correction to persistence on the prior eight training sites in 2018-20 and calibrate on the prior eight pilot sites in 2021. Use the same NOAA forecast features as before, including UTC hour/day harmonics, without station ID. Use one global subject-weighted pilot mean and joint audit/deployment covariance for each domain (equal weight to nonempty sources). Use the same ridge penalty 0.01 on averaged standardized cross-products. The current test is a disjoint set of instrument locations and a new archive year. Below are the IDs chosen from the directory metadata without reading their values.

| Geographic group | Frozen 2025 test sites |
|---|---|
| New England | 44020, 44025 |
| Western Atlantic | 41013, 41043 |
| Gulf | 42012, 42055 |
| Pacific Northwest | 46022, 46089 |
| California | 46014, 46054 |
| Alaska | 46060, 46083 |
| Central Pacific | 51003, 51101 |
| Great Lakes | 45003, 45008 |

Empty station-year files remain documented in the source manifest. Do not add replacements; report the number of usable stations and groups. Score the mean over valid episodes per station, then use equal site weights within region and equal region weights. Resample the held-out geographic groups using seed 80619 and 50,000 draws. These groups can share weather systems.

## Secondary DSA study

Use the published UCI Daily and Sports Activities archive, DOI 10.24432/C5C59F (CC BY 4.0). Use only nominal 25-Hz torso and right-leg acceleration columns (zero-based 0-2 and 27-29). Within each complete 125-frame segment take disjoint 60-frame windows at frames 0 and 60. Use sixteen common prefix readings. Audit leads are +3,+6,+9 samples after the final prefix reading for both devices. The deployment leads are +15,+21,+27. Use the standardized last reading and the seven preceding deviations from it, with equal subject weights. Fit ridge and the calibration joint moments on subjects p1-p2 and p3, respectively. Report the five held-out subjects p4-p8. Activity annotations do not enter either fit or design. Eligible files must have 125 rows and 45 columns and finite values in the six selected acceleration channels. Calculate equal subject weighted uncertainty for each cohort. Download archives and pin asset hashes, using no redistribution of raw measurements.

## Verification

Evaluate the complete score directly from both squared errors. Enumerate every possible masked outcome instead of simulating the selection lottery. Algebraic unbiasedness is a per-window invariant, verified by materializing the mean weighted coefficients and by score reconstruction. Independently check the optimization by a primal weighted least-squares solve on 60 random menus, and compare direct and exact norm penalties. Reparse at least two held-out files/groups per source from the original archive and independently reconstruct the score gaps, weights and integrated test errors. Run both fits and full tests from a clean extraction, with publisher assets independently restored.

The motion source is the original UCI data ZIP at https://archive.ics.uci.edu/ml/machine-learning-databases/00256/data.zip, SHA-256 f42ad7744ecf14151c9fa3a86dfb5b24de9d7cb7ffe956ef5de242983459c77e. The nested wrapper request did not complete within its time limit. The direct publisher ZIP has the original data/aXX/pX/sXX.txt members. The path and digest were recorded before opening any motion values. The conditional-linear diagnostics use 1e-6 times average audit variance as numerical stabilization, as fixed in code before either holdout.

# Numerical inputs

The files here contain synthetic comparisons, summary statistics and plotting inputs. The raw face-to-face contact records remain with their data providers.

## Six-family comparison

The graph order is RHG, CL, HSBM, HWS, FLAG, AFF. Each family contains three parameter levels with five replicates each. Each seed has 90 graphs, 4,005 unordered pairs and 630 positive pairs. The order and seeds are stored in the NPZ archives. Upper triangles follow NumPy's `triu_indices(90, 1)` order. Recover one symmetric distance matrix with `scipy.spatial.distance.squareform`.

| File | Contents |
| --- | --- |
| `reference_distances.npz` | HNS (normalized Canberra) and HPD pair distances for each seed. |
| `hego_hcp_distances.npz` | HEgo-hcp pair distances for each seed. The key is `HEgo_hcp`. |
| `six_family_scores.csv` | Per-seed scores for the seven HEgo variants, binary ProjEgo and the five WEgo rows of Table 2. |
| `six_family_profiles.csv` | Node, active node and edge counts by size for all 1,800 six-family graphs. |
| `matched_profiles.csv` | Corresponding counts for all 300 ER, CM and WS matched-resource graphs. |
| `three_family_panels.pdf` | First three rows of Figure 3. The lower row is drawn by the plotting code. |

## Group switch and contact data

The switch directory contains the full hub curve and both within- and across-background scores, with the simulation settings in `recovery_config.json`. Figure 4d uses the across-background scores. For uncertainty, resample entire backgrounds, retaining only comparisons between different original backgrounds. The random generator advances through methods and levels in the order used in `projection_figure.py`.

`fixed_time_curves.csv` contains one row per supported lag, dataset and duration. All 15 settings and their selected-event SHA-256 digests are recorded. These hashes apply to the selected event records after formatting and ordering, so changing only the edge labels or their ordering can change the digest. The raw inputs come from [XGI data](https://github.com/xgi-org/xgi-data) and [SocioPatterns](https://sociopatterns.org/datasets). Use the original data citations and respect their terms. The analysis retains repeated group events. Only eligible snapshot positions are permuted.

The two school datasets were read from the XGI data archive at commit `66bf469ec1`. Hospital, Hypertext and SFHH use the SocioPatterns contact files with the XGI import conventions. The runner accepts either XGI downloads or the offline event format described in the main README.

The original providers describe the contact records and citation conditions on the [Hospital](https://sociopatterns.org/datasets/hospital-ward-dynamic-contact-network/), [Hypertext](https://sociopatterns.org/datasets/hypertext-2009-dynamic-contact-network/) and [SFHH](https://sociopatterns.org/datasets/sfhh-conference-data-set/) pages.

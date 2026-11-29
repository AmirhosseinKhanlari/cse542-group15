# CESNET-TLS22: provenance and verification

**What this dataset is.** CESNET-TLS22 contains TLS service-classification flows from the CESNET ISP backbone. It is used here only as an **independent dataset for the memory-efficiency hypothesis**. It is not adware data, and nothing here validates the adware classifier.

## Source and license

| Item | Value | How it was established |
| --- | --- | --- |
| Dataset | CESNET-TLS22: Luxemburk & Čejka, "Fine-grained TLS services classification with reject option", *Computer Networks* 220:109467 (2023), doi:10.1016/j.comnet.2022.109467 | Paper and Zenodo record (web, 2026-11-27) |
| Zenodo | Concept DOI 10.5281/zenodo.7730770. Versions 7730771, 7965515, 10610895 contain the same `cesnet-tls22.zip` (9,482,192,513 B; 42 GB CSV). Not downloaded | Zenodo API |
| License | Data CC BY 4.0, no stated research-use restriction. The `cesnet-datazoo` code is BSD-3 (not used here) | Zenodo record |
| **File used** | `CESNET-TLS22-XS.h5`, the official datazoo "XS" variant | Downloaded 2026-11-27 |
| URL | `https://liberouter.org/datazoo/download?bucket=cesnet-tls22&file=CESNET-TLS22-XS.h5`, which redirects (302) to `https://s3.cl4.du.cesnet.cz/cesnet-tls22/CESNET-TLS22-XS.h5` (signed query string not recorded) | `download_headers.txt` |
| Local path | `$CESNET_TLS22_ROOT/raw/CESNET-TLS22-XS.h5`, default `~/data/cesnet-tls22`, **outside the repository** | — |

## Integrity (M1, `evidence/m1_m3_20261127/verify.json`)

| Check | Result |
| --- | --- |
| Size | 1,290,987,618 B = server `Content-Length` ✓ |
| SHA-256 | `b8292b4033a2f2a11945a8206e0cd9ccf8842e1ac07a6b95c334ca2eae570fdd` |
| MD5 | `4dcadea7ef51b590b16ba8c7a8098921` |
| S3 ETag | Server `84ee24bd467e8b5de682139433b956a5-154` = locally recomputed multipart ETag over 8 MiB parts ✓ (end-to-end check against the stored object) |
| Server `Last-Modified` | Fri, 23 Oct 2026 10:17:59 GMT. The object was rewritten long after the 2023 publication; why is unknown |

Neither CESNET nor datazoo publishes a checksum for the HDF5 files; datazoo itself does not verify downloads. The ETag comparison is therefore the strongest available integrity check, and it proves only that the local file equals the object currently served.

## Verified contents (M1 bounded full scan, `inspect.json`)

| Item | Verified value |
| --- | --- |
| Layout | PyTables HDF5; 14 tables `/flows/D20211004` … `/flows/D20211017`; blosc level 1 with shuffle; chunk shape 50 rows |
| Rows | **10,000,000** in total: W-2021-40 (4–10 Oct) **5,178,586**; W-2021-41 (11–17 Oct) **4,821,414** |
| Columns | `ID` u4; `BYTES`, `BYTES_REV` u8; `PACKETS`, `PACKETS_REV` u4; `DURATION` f4; `PPI` f4 (3, 30) = [IPT ms, DIR ±1, payload SIZE]; `PPI_LEN` u2; `PPI_DURATION` f4; `PPI_ROUNDTRIPS` u2; `APP`, `CATEGORY` i2; `TCP_FLAGS`, `TCP_FLAGS_REV` u1; 16 boolean `FLAG_*` / `FLAG_*_REV` |
| `FLAG_*` | Boolean bits of `TCP_FLAGS` (CWR=128 … FIN=1): derived features by construction |
| `ID` | Globally unique; range 0–141,392,193 (ORIG has 141,392,195 rows). `ID` ≠ row position. **Correction (2026-11-29):** the `ID` column of the Zenodo `flows-*.csv.gz` members is a *different* numbering: for the same flow (identical raw content) the CSV `ID` differs from the XS `ID` (median offset +89 in a D09 probe). XS is a subset of the full CSV by **content** (every XS W40 H-day row is found, see the full-W40 release in [cesnet-shared](../../docs/developer/cesnet-shared.md)), not by `ID`; never join the two on `ID` |
| Non-finite values | 0 (DURATION, PPI, PPI_DURATION) |
| Labels | 191 `APP` values (62–348,237 rows each in XS); 21 `CATEGORY` values |
| `PPI_LEN` | Minimum 3. 15.6% of flows have 30 packets in PPI; 84.4% fewer than 30 (matches the paper) |
| Padding | Positions at or beyond `PPI_LEN` are 0 in **all three channels** (144,729,207 cells; no exceptions). Within the length, DIR and SIZE are **never** 0. IPT is 0 in 80,725,411 real cells (10M first packets plus 70.7M later packets with 0 ms gaps) |

## Known limitations

- **The XS sampling method is undocumented.** XS is a 10M-row subset of 141.4M rows. Whether it is uniform, class-stratified or day-balanced is not documented and was not inferred. Every rate measured here (duplicates, colors, class mix) describes **XS**, not the full dataset or raw ISP traffic.
- The published data are themselves filtered and resampled: TLS-handshake flows only, at least 3 packets, bidirectional, and per-service sampling during collection (1:15 for frequent services).
- The dataset has no timestamps, IPs, ports, SNI or histograms, so contiguous-time sampling is impossible. Day tables are the finest time unit.
- Zenodo reports 141.7M flows; datazoo ORIG has 141,392,195. The discrepancy is unexplained.

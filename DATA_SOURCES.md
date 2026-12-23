# DATA_SOURCES.md — File integrity reference

Every raw data file must match its SHA-256 below before the pipeline will
load it (`scripts/verify_data.py` enforces this automatically at the start
of every run).

Rules:
- Raw files are **IMMUTABLE** — never edit, never re-save (an Excel re-save
  changes the bytes and the hash). Open read-only or work on copies.
- If a hash mismatch is reported: STOP. Do not train. Re-obtain the file
  or contact the corresponding author.
- Hashes of the MSU, Marani and V3 files were checked against independently
  recorded digest fragments (MSU `5be206a1…`, Marani `bb3b76f9…9768`, V3
  `61b7e4ec…`). The V1 hash is self-computed; the values of the file are
  identical to the Mendeley release (companion article, Supplementary S1).

## Files read by the pipeline of the companion study

| File | SHA-256 | Status |
|---|---|---|
| Mahjoubi2021_V1_labeled.xlsx | ba4a649a76104cc9126f63e773e88e1561ffd820d894df74acab14926bd3d5d3 | self-computed; values identical to the Mendeley release (companion article, Supplementary S1); read by both arms of this study |
| MSU_RPC_2026_v1schema.xlsx | 5be206a1b7b929f620ccdf5d28b9f40bf33499f58a8ff85831fe81a66ca714cc | verified against the recorded digest fragment; read by this study |
| Marani810_testready_v1schema.xlsx | bb3b76f96dfb18de0dbfbb05145e2d4a67586397d89230902bf6af9496739768 | verified against the recorded digest fragments (start and end); not read by this study |
| TierBFS_external_test_cmd60.xlsx | e6d304e44aaca9478745ca3d76c79c36239729a1676016a52488c9272d03aed0 | Tier B-FS flexural external test set (301 rows, screened from the Malik compilation); self-computed; not read by this study |

## Read by the ratio arm of this study (not read by the companion study)

| File | SHA-256 | Status |
|---|---|---|
| Mahjoubi2022_V3_labeled.xlsx | 61b7e4ec247ea0f307a1c30654875c331c8920727d4c5cfa8d4e648f9c1a10cc | verified against the recorded digest fragment; the ratio-space release (version 3), external test set of the ratio arm |

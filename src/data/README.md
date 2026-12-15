# `src/data` — Calibration, Luminosity, and Scale Factor Data

Reference inputs used by `src/physics/` and analysis processors for Run 2 and Run 3 calibrations.

## Directory Contents

| Directory | Contents |
|---|---|
| `Btag/` | DeepJet b-tagging scale factors (`btagging_legacy{16_deepJet_itFit,17_deepJet,18_deepJet}.json.gz`) |
| `goldenJSON/` | CMS certified luminosity JSON/TXT masks for Run 2 (`2016`–`2018`) and Run 3 (`2022`–`2026`) |
| `JEC/` | Legacy JEC/JER tarballs (`Summer19*`, `Summer20*`, `Summer22*`, `Summer23*`, `Summer24*`) and [`json_files_Reg/`](JEC/json_files_Reg/README.md) |
| `Muon/` | Rochester muon momentum corrections (`RoccoR*.txt`, `RoccoR.cc/.h`) and Run 3 Muon HLT scale factor schemas (`ScaleFactors_Muon_Z_HLT_2022/2023*.json`) |
| `PU/` | Pileup reweighting correctionlib JSONs (`puWeights_legacy{16,17,18}.json.gz`) |
| `puId/` | Jet pileup ID tight working point JSON (`puid_tightWP.json`) |

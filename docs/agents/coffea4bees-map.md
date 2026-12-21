---
title: coffea4bees Repository Map
description: Codebase map for coffea4bees covering directories, processors, Snakemake workflows, config families, validators, and physics invariants.
---
Maintained by the analysis team. Agents: follow this, and do not edit it unless a user explicitly asks you to.

## 1. Top-Level Directory Layout

| Directory | Purpose |
|---|---|
| `analysis/` | Coffea processors, physics helpers, cutflow/hist tools, processor metadata, and count tests |
| `classifier/` | CoReNet/FeynNet ML training, evaluation, and config (`config/corenet/`, `config/dataset/`, `config/model/`, `config/setting/`, `config/workflows/`) |
| `hemisphere_mixing/` | Hemisphere library diagnostics, NaN checks, and classifier-input merging for mixed data |
| `jet_clustering/` | Jet declustering/reclustering PDFs, splitting libraries, and synthetic data generation |
| `metadata/` | Dataset registries (`datasets/`, `datasets_ci/`), friend-tree JSON/YAML (`friends/`), and weights (`weights/` for JCM, b-tag SF calibration, PyTorch models) |
| `plots/` | Plotting scripts (`makePlots*.py`, `iPlot.py`, `pourOver.py`, `runTwoStageClosure.py`) and templates |
| `skimmer/` | PicoAOD skimming, hemisphere mixing, declustering, ttbb stitching, and MC subsampling |
| `stats_analysis/` | Combine datacard generation, JSON/ROOT conversion, two-stage closure, and bias/fit scripts |
| `scripts/` | Shell wrappers for local/CI runs, cutflows, and friend-tree tests |
| `tests/` | Unit tests (`run_unit_tests.py`, `plots_test.py`, `test_feynnet.py`, `dumpPlotCounts.py`) |
| `trigger_studies/` | Trigger efficiency ratio processor, histogram templates, and skims |
| `workflows/` | Snakemake pipelines (`Snakefile_*.smk`), `workflows.yml` registry, configs, rules, and validators |

### Key `analysis/` Subdirectories

- `analysis/helpers/`: Physics selection and weight modules (`event_selection.py`, `candidates_selection.py`, `candidates_selection_ttHbb.py`, `event_weights.py`, `object_selection.py`, `jetCombinatoricModel.py`, `FvT_helpers.py`, `SvB_helpers.py`, `SvB_helpers_ttHbb.py`, `load_friend.py`, `dump_friendtrees.py`, `filling_histograms.py`, `hist_templates.py`, `cutflow.py`, `topCandReconstruction.py`, `ttbar_categories.py`, `parking.py`, `synthetic_movement.py`).
- `analysis/metadata/`: YAML configs per processor run (`HH4b.yml`, `HH4b_Run3.yml`, `HH4b_2024_v2.yml`, `ttHbb_analysis_base.yml`, `HH4b_lowpt_analysis_base.yml`, `object_selection_thresholds.yml`, `candidates_selection_thresholds*.yml`, `trigger_weights*.yml`, `btagSF_calibration.yml`, `btag_efficiency.yml`).
- `analysis/tools/`: Post-processing scripts (`collect_friend_meta.py`, `make_cutflow_tables.py`, `rebin_SvB.py`, `recreate_friendtree_json.py`, `validate_f1_normalization.py`, `verify_friend_coverage.py`, `extract_unbinned_SR.py`, `overlap_studies.py`).
- `analysis/tests/`: Known-count reference YAMLs (`known_Counts*.yml`, `known_fullCounts*.yml`) and cutflow/ROOT dump helpers (`cutflow_test.py`, `dumpCutFlow.py`, `dumpROOTToHist.py`).

### `analysis/processors/` Inventory

| Processor | Purpose |
|---|---|
| `processor_HH4b.py` | Main HH->4b processor (`HH4bBaseProcessor` / `analysis`) handling selection, JCM, friend trees, blinding, and histograms |
| `processor_HH4b_lowpt.py` | Low-pT HH->4b variant extending selection with low-pT b-jets |
| `processor_HH4b_resonant.py` | Resonant X->HH/YH->4b processor variant |
| `processor_HH4b_2Dplots.py` | Produces 2D diagnostic histograms for HH->4b |
| `processor_ttHbb.py` | Decoupled ttH(bb) processor (`ttHbbProcessor`) |
| `processor_ttHbb_pairing.py` | Studies ttHbb dijet pairing metrics (min dR vs mass, pT, m4j) |
| `processor_boosted_HH4b.py` | Boosted fat-jet HH->4b analysis processor |
| `processor_btag_efficiency.py` | Computes MC b-tagging efficiency maps by flavour, eta, pT, and working point |
| `processor_btagSF_calibration.py` | Produces (Njet, HT) histograms for b-tag shape SF normalization calibration |
| `processor_trigger_weights.py` | Computes and dumps trigger-weight friend trees |
| `processor_isParking_friend.py` | Builds `isParking` trigger friend trees for Run 3 |
| `processor_hlt_study.py` | HLT trigger study processor |
| `processor_genmatch_HH4b.py` | Gen-level matching study for HH->4b |
| `processor_FSR_recovery.py` | Final-state radiation (FSR) jet recovery study |
| `processor_overlap_study.py` | Studies event/channel overlap across HH->4b categories |
| `processor_cluster_4b.py` | Clusters 4b events for jet-declustering studies |
| `processor_make_hemi_library.py` | Builds hemisphere libraries from 3b/4b events for data mixing |
| `processor_study_mixed_data.py` | Diagnostic histograms comparing mixed data to detector data |
| `processor_synthetic_boosted.py` | Synthetic boosted dataset generation/evaluation processor |
| `processor_synthetic_boosted_PFcands.py` | Synthetic boosted processor including PF candidates |
| `processor_synthetic_boosted_stored.py` | Evaluates stored synthetic boosted datasets (`FatJetHists`) |
| `processor_unsup.py` | Unsupervised classifier analysis processor |
| `processor_unsup_friend.py` | Dumps unsupervised classifier friend trees |

---

## 2. Snakemake Workflows & Roast Phase Mapping

`workflows/workflows.yml` maps roast phases to target hosts and entrypoint Snakefiles:

| Roast Phase | Host | Entrypoint Snakefile | Sub-Snakefiles / Scope |
|---|---|---|---|
| `A` | `cmslpc` | `Snakefile_PhaseA.smk` | `Snakefile_PhaseA_1_skimmer.smk`, `Snakefile_PhaseA_2_trigWeights.smk`, `Snakefile_PhaseA_3_trigValidation.smk` |
| `B` | `cmslpc` | `Snakefile_PhaseB.smk` | `Snakefile_PhaseB_1_computeJCM.smk`, `Snakefile_PhaseB_2_make_classifier_friendtree.smk`, `Snakefile_PhaseB_3_validation.smk` (also `Snakefile_PhaseB_computeJCM.smk`) |
| `B4` | `cmslpc` | `Snakefile_PhaseB_4_dilepttbar.smk` | Dilepton ttbar control region plots and gallery |
| `C` | `falcon` | `Snakefile_PhaseC.smk` | `Snakefile_PhaseC_1_inputs.smk`, `Snakefile_PhaseC_1_plot_inputs.smk`, `Snakefile_PhaseC_2_train.smk`, `Snakefile_PhaseC_3_evaluate.smk` (expands to `C`, `C4`) |
| `C4` | `cmslpc` | `Snakefile_PhaseC_4_FvT_closure.smk` | FvT data closure and validation |
| `D` | `falcon` | `Snakefile_PhaseD.smk` | `Snakefile_PhaseD_1_inputs.smk`, `Snakefile_PhaseD_1_plot_inputs.smk`, `Snakefile_PhaseD_2_train.smk`, `Snakefile_PhaseD_3_evaluate.smk` |
| `F` | `cmslpc` | `Snakefile_PhaseF.smk` | `Snakefile_PhaseF_1_analysis.smk`, `Snakefile_PhaseF_2_stats.smk` |
| `BKG_AB` | `cmslpc` | `Snakefile_bkg_syst_AB.smk` | `Snakefile_bkg_syst_A_1_make_mixeddata.smk`, `Snakefile_bkg_syst_A_1_mixed_jcm.smk`, `Snakefile_bkg_syst_A_2_make_subsamples.smk`, `Snakefile_bkg_syst_A_2_make_ttbar_psdata.smk`, `Snakefile_bkg_syst_A_3_make_subsamples.smk`, `Snakefile_bkg_syst_A_3_process_subsamples.smk`, `Snakefile_bkg_syst_A_4_process_subsamples.smk`, `Snakefile_bkg_syst_B_1_computeJCM.smk` |
| `BKG_C` | `falcon` | `Snakefile_bkg_syst_C.smk` | `Snakefile_bkg_syst_C_1_inputs.smk`, `Snakefile_bkg_syst_C_2_train.smk`, `Snakefile_bkg_syst_C_3_evaluate.smk` (expands to `BKG_C`, `BKG_C4`) |
| `BKG_C4` | `cmslpc` | `Snakefile_bkg_syst_C_4_closure.smk` | FvT closure across mixed/declustered subsamples |
| `BKG_C4_MVD` | `cmslpc` | `Snakefile_bkg_syst_C_4_mvd_closure.smk` | Kinematic closure of one MvD fit vs its mixed subsample |
| `BKG_F` | `cmslpc` | `Snakefile_bkg_syst_F.smk` | `Snakefile_bkg_syst_F_1_analysis.smk`, `Snakefile_bkg_syst_F_2_run_two_stage_closure.smk`, `Snakefile_bkg_syst_F_3_stats.smk`, `Snakefile_bkg_syst_F_4_stats_mixeddata.smk` |
| `FULL_SYST` | `cmslpc` | `Snakefile_full_syst.smk` | `Snakefile_full_syst_1_analysis.smk`, `Snakefile_full_syst_2_stats.smk` |
| `DECLUSTERED` | `cmslpc` | `Snakefile_DeClustered.smk` | `Snakefile_DeClustered_{1_cluster,2_pdfs,3_decluster,4_validate,5_monitoring,6_signal}.smk` |
| `MIXEDDATA` | `cmslpc` | `Snakefile_MakeMixedData.smk` | `Snakefile_MakeMixedData_{1_hemilib,2_mix,3_validate,5_ttbar_psdata,6_validation,7_signal}.smk` |
| `MVD` | `cmslpc` | `Snakefile_MvD.smk` | `Snakefile_MvD_{1_inputs,2_train,2c_closure,3_svb,4_analysis}.smk` |
| `TRIG_WEIGHTS` | `cmslpc` | `Snakefile_TrigWeights.smk` | Trigger weights computation |
| `BTAG_CALIB` | `cmslpc` | `Snakefile_btagSF_calibration.smk` | b-tagging SF (Njet, HT) calibration maps |
| `BTAG_EFF` | `cmslpc` | `Snakefile_btag_efficiency.smk` | MC b-tagging efficiency maps |
| `FIT_QUALITY` | `cmslpc` | `Snakefile_FitQualityReplay.smk` | Fit quality replay workflow |

Standalone / legacy / CI Snakefiles in `workflows/` (not registered as roast phases in `workflows.yml`): `Snakefile_bkg_syst.smk`, `Snakefile_analysis.smk`, `Snakefile_full_analysis.smk`, `Snakefile_stats.smk`, `Snakefile_PhaseE_2_stats.smk`, `Snakefile_computeJCM.smk`, `Snakefile_make_classifier_friendtree.smk`, `Snakefile_classifier_inputs_Run3.smk`, `Snakefile_isParking_friendtrees_Run3.smk`, `Snakefile_SvB_friendtrees_Run3.smk`, `Snakefile_SvBFeynNet_friendtrees_Run3.smk`, `Snakefile_mixdata_closure.smk`, `Snakefile_mixeddata.smk`, `Snakefile_Run2_make_mixeddata.smk`, `Snakefile_Run3.smk`, `Snakefile_Run3_training.smk`, `Snakefile_Run3_SvB_training.smk`, `Snakefile_testCI.smk`.

---

## 3. `workflows/config/` Layout & Naming Conventions

Configs in `coffea4bees/workflows/config/` are layered via `base/` plus channel/era/variant files (non-`*_base.yml` configs inherit only from `*_base.yml` and/or `base/`):
- `base/`: Shared defaults (`common.yml` for Combine flags/scans, `condor_runner.yml`, `run2.yml`, `run3_22_23.yml`, `run3_24.yml`, `run3_25_26.yml`, `btag_fixedwp_run3.yml`). Run 3 is split into three era groups: `Run3_22_23`, `Run3_24`, and `Run3_25_26` (2025-only configs inheriting `base/run3_25_26.yml` explicitly set `years: ["2025"]`).
- **Nominal (`stat_only` / `nominal`)**:
  - HH4b: `HH4b_base.yml`, `HH4b_Run2.yml`, `nominal_run3.yml` (`Run3_22_23`), `nominal_run3_2024.yml`, `nominal_run3_2025.yml`, plus diagnostic/variant overrides (`nominal_run3_nontight.yml`, `nominal_run3_ftfix.yml`, `nominal_run3_feynnet.yml`, `nominal_run3_2025_fvtdiag_base.yml` + `nominal_run3_2025_fvtdiag_*.yml`).
  - ttHbb: `ttHbb_stat_only_base.yml`, `ttHbb_stat_only_Run2.yml`, `ttHbb_stat_only_Run3_22_23[_btagFixedWP].yml`, `ttHbb_stat_only_Run3_24[_btagFixedWP].yml`, and study overrides (`ttHbb_stat_only_sob100*.yml`, `ttHbb_stat_only_wrong_{ttbar,ttbb}_{up,down}.yml`).
  - Low-pT: `lowpt_base.yml`, `lowpt_run2.yml`, `lowpt_run3_22_23.yml`, `lowpt_run3_24.yml`.
- **Background Systematics (`bkg_syst`)**:
  - HH4b: `HH4b_bkg_syst_base.yml`, `HH4b_bkg_syst_Run2.yml`, `analysis_HH4b_bkg_syst_{declib16,mixed}_run3*.yml`, `analysis_HH4b_bkg_syst_mvd_*.yml`, `analysis_config_bkg_syst_subsamples*.yml`, `analysis_config_mixeddata_bkgs*.yml`.
  - ttHbb: `ttHbb_bkg_syst_base.yml`, `ttHbb_bkg_syst_Run2.yml`, `ttHbb_bkg_syst_Run3_22_23.yml`, `ttHbb_bkg_syst_Run3_24.yml`, `ttHbb_bkg_syst_declib16st*.yml`.
- **Full Systematics (`full_syst`)**:
  - ttHbb: `ttHbb_full_syst_base.yml`, `ttHbb_full_syst_Run2.yml`, `ttHbb_full_syst_Run3_22_23.yml`, `ttHbb_full_syst_Run3_24.yml`.
- **Dataset-prep / Phase A & utility**:
  - Declustered / MixedData / MvD: `declustered_base.yml` + `declustered_*.yml`, `mixeddata_base.yml` + `mixeddata_*.yml`, `mvd_base.yml` + `mvd_*.yml`.
  - Skims / Trigger weights / b-tagging: `skim_base.yml` + `skim*.yml`, `trigweights_base.yml` + `trig*.yml`, `btagSF_calibration_base.yml` + `btagSF_calibration_*.yml`, `btag_efficiency_base.yml` + `btag_efficiency_*.yml`.
- **Roast Synthesis slide manifests**: `synthesis_<analysis>.json` (e.g. `synthesis_ttHbb.json`) — declarative slide specs consumed by `bin/roast publish` (`src/tools/roast_synthesis.py`) to build the inline Synthesis carousel, standalone `synthesis.html` deck, and `synthesis.json` for cross-roast comparison.

---

## 4. Workflow Validators (`workflows/scripts/validate_*.py`)

| Script | What It Checks |
|---|---|
| `validate_config.py` | Thin wrapper around `src/tools/validate_config.py` for YAML config validation |
| `validate_phaseA.py` | Phase A skimmer counts/weights and trigger-weight friend trees against known references |
| `validate_phaseA_datasets.py` | Phase A dataset-production outputs (`MakeMixedData` and `DeClustered`) |
| `validate_phaseB.py` | Phase B fitted JCM YAML(s), NoJCM vs wJCM cutflows, and `classifier_inputs` friend trees |
| `validate_phaseC.py` | Phase C (FvT) yields, trained models, and evaluated friend trees |
| `validate_phaseD.py` | Phase D (SvB) yields, trained models, and evaluated friend trees |
| `validate_phaseF1.py` | Phase F.1 (main HH4b analysis) merged `.coffea` outputs and cutflow YAML |

---

## 5. Physics Invariants (Exact Locations)

- **Minimum jet multiplicity (`passJetMult`, `>= 4` jets)**:
  - `analysis/helpers/event_selection.py`: `apply_4b_selection` sets `event['passJetMult'] = event['nJet_selected'] >= 4` (both HH4b and ttHbb use this preselection; `> 6` jets is only a sub-categorization). `apply_4b_lowpt_selection` sets the same `passJetMult`.
- **SB / SR definitions**:
  - HH4b Run 2: `analysis/helpers/candidates_selection.py` (`_select_quadjet_run2`), where `SR = ZZSR | ZHSR | HHSR` and `SB = passDiJetMass & ~SR`.
  - HH4b Run 3: `analysis/helpers/candidates_selection.py` (`_select_quadjet_run3`), radial `rhh` around `(cLead=125, cSubl=120)` with `SR = rhh < SR_radius` (default `30`) and `SB = (~SR) & (rhh < CR_radius)` (default `55`).
  - ttHbb: `analysis/helpers/candidates_selection_ttHbb.py` (`_assign_SR_SB_ttHbb`), defining L-shaped or polygon SR in the `(m_lead, m_subl)` plane and `SB` as the preselection phase space outside `SR`.
- **Blinding mask**:
  - `analysis/processors/processor_HH4b.py`: `HH4bBaseProcessor._mask_blinded_svb` masks `SvB*.ps*` to `blind_value = -4.0` where `fourTag & SR & (score > 0.8)` when `self.blind` is true and the sample is detector data (never mixeddata, synthetic data/MC, or MC).
- **FvT training region (SB only for 4b data)**:
  - `classifier/config/dataset/HCR/FvT.py`: `_data_selection` enforces `(SB | SR) & (fourTag | threeTag) & (~(SR & fourTag)) & passHLT` so 4b detector data is never trained in SR.

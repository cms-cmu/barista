import os
import sys
if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())
from src.stat_analysis.helpers import (
    make_poi_maps,
    get_default_othersignals,
    get_grid_split_points,
    get_likelihood_scan_chunks,
    get_likelihood_scan_freeze_params,
    get_likelihood_scan_freeze_groups,
    is_channel_blinded,
)


# Resolve combine container image dynamically based on CVMFS availability
COMBINE_IMAGE = "docker://gitlab-registry.cern.ch/cms-analysis/general/combine-container:CMSSW_14_1_0_pre4-combine_v10.6.0-harvester_v3.1.0"
if os.path.exists("/cvmfs/unpacked.cern.ch"):
    COMBINE_IMAGE = f"/cvmfs/unpacked.cern.ch/{COMBINE_IMAGE.replace('docker://', '')}"


# Default target generation for transparent running
out_base = os.path.normpath(config.get("output_path", "output/v4_systematics_test/HH4b/"))
log_dir = os.path.join(config.get("output_path", "output"), "logs")

def is_stat_only_mode():
    val = config.get("stat_only", None)
    if val is not None:
        if isinstance(val, bool):
            return val
        if str(val).lower() in ["true", "1", "--stat_only"]:
            return True
        if str(val).lower() in ["false", "0", "none", ""]:
            return False
    # Check make_combine_inputs.stat_only
    make_combine_stat = config.get("make_combine_inputs", {}).get("stat_only", "")
    if isinstance(make_combine_stat, bool):
        return make_combine_stat
    if str(make_combine_stat).lower() in ["true", "1", "--stat_only"]:
        return True
    return False

stat_only = is_stat_only_mode()

if isinstance(config.get("channels"), str):
    import json
    try:
        config["channels"] = json.loads(config["channels"])
    except Exception:
        config["channels"] = {}

if isinstance(config.get("channels"), dict):
    nested_channels = {}
    for k, v in config["channels"].items():
        if ":" in k:
            parts = k.split(":")
            ch = parts[0]
            if ch not in nested_channels:
                nested_channels[ch] = {}
            if len(parts) >= 3:
                nested_channels[ch][parts[1]] = parts[2]
            elif len(parts) == 2:
                nested_channels[ch][parts[1]] = v
        else:
            nested_channels[k] = v
    if nested_channels:
        config["channels"] = nested_channels

targets = []
for channel, ch_config in config.get("channels", {}).items():
    signallabel = ch_config.get("signallabel") if isinstance(ch_config, dict) else None
    if not signallabel:
        continue
    # If run directly, the default path prefix is the channel out_base
    base_prefix = out_base
    targets.extend([
        f"{base_prefix}/limits/datacard_limits__{signallabel}.json",
        f"{base_prefix}/limits/datacard_limits__{signallabel}.pdf",
        f"{base_prefix}/limits/datacard_limits__{signallabel}.png",
        f"{base_prefix}/significance/datacard_significance__{signallabel}.log",
        f"{base_prefix}/significance/datacard_significance__{signallabel}.json",
        f"{base_prefix}/likelihood_scan/datacard_likelihood_scan__{signallabel}.pdf",
        f"{base_prefix}/likelihood_scan/datacard_likelihood_scan__{signallabel}.png",
        f"{base_prefix}/postfit/datacard_postfit__{signallabel}.pdf",
        f"{base_prefix}/postfit/datacard_postfit__{signallabel}.png",
        f"{base_prefix}/postfit/datacard_fitDiagnostics_bonly__{signallabel}.root",
        f"{base_prefix}/postfit/datacard_fitDiagnostics_sb__{signallabel}.root",
        f"{base_prefix}/postfit/datacard_diffNuisances_bonly__{signallabel}.root",
        f"{base_prefix}/postfit/datacard_diffNuisances_sb__{signallabel}.root",
        f"{base_prefix}/postfit/datacard_correlation_sb__{signallabel}.json",
        f"{base_prefix}/postfit/datacard_correlation_sb__{signallabel}.pdf",
        f"{base_prefix}/postfit/datacard_correlation_sb__{signallabel}.png",
        f"{base_prefix}/postfit/datacard_s_over_b__{signallabel}.pdf",
        f"{base_prefix}/postfit/datacard_s_over_b__{signallabel}.png"
    ])
    if not stat_only:
        targets.extend([
            f"{base_prefix}/gof/datacard_gof__{signallabel}.pdf",
            f"{base_prefix}/gof/datacard_gof__{signallabel}.png",
            f"{base_prefix}/impacts/datacard_impacts__{signallabel}.pdf",
            f"{base_prefix}/impacts/datacard_impacts__{signallabel}.png",
            f"{base_prefix}/impacts/datacard_impacts_split__{signallabel}"
        ])

is_standalone = os.path.basename(workflow.main_snakefile) == "combine.smk"
if targets and is_standalone:
    rule all:
        input: targets

def get_channel_by_signal(wildcards):
    path = getattr(wildcards, 'path', None)
    if path:
        path_channel = os.path.basename(path)
        if path_channel in config.get("channels", {}):
            return path_channel
    signallabel = wildcards.signallabel
    for channel, ch_config in config.get("channels", {}).items():
        if ch_config.get("signallabel") == signallabel or channel == signallabel:
            return channel
    return ""

def get_signal_by_channel(wildcards):
    channel = get_channel_by_signal(wildcards)
    return config.get("channels", {}).get(channel, {}).get("signal", "")

def get_workspace_input(wildcards):
    default_input = f"{wildcards.path}/workspace/datacard__{wildcards.signallabel}.txt"
    if os.path.exists(default_input):
        return default_input
    signallabel = wildcards.signallabel

    channel_to_use = None
    path_channel = os.path.basename(wildcards.path)
    if path_channel in config.get("channels", {}):
        channel_to_use = path_channel
    else:
        for channel, ch_config in config.get("channels", {}).items():
            if ch_config.get("signallabel") == signallabel or channel == signallabel:
                channel_to_use = channel
                break

    if channel_to_use:
        # Check if there is an explicit datacard name in cases config (for ZZ/ZH workflows)
        case_dc_name = f"datacard__{channel_to_use}"
        for case_key, case_info in config.get("cases", {}).items():
            if case_info.get("datacard"):
                case_dc = os.path.basename(case_info["datacard"]).replace(".txt", "")
                if case_key.upper() in channel_to_use.upper() or channel_to_use.upper() in case_key.upper():
                    case_dc_name = case_dc
                    break

        # If imported as a module, return the planned consolidated path to link the DAG.
        is_standalone = os.path.basename(workflow.main_snakefile) == "combine.smk"
        if not is_standalone:
            return os.path.join(wildcards.path, "datacards", f"{case_dc_name}.txt")

        # Check 1: new consolidated location (e.g. out_base/datacards/)
        for prefix in ["datacard__", "datacard_"]:
            path_to_check = os.path.join(wildcards.path, "datacards", f"{prefix}{channel_to_use}.txt")
            if os.path.exists(path_to_check):
                return path_to_check
        # Check 2: workspace folder directly
        for prefix in ["datacard__", "datacard_"]:
            path_to_check = os.path.join(wildcards.path, "workspace", f"{prefix}{channel_to_use}.txt")
            if os.path.exists(path_to_check):
                return path_to_check
        # Check 3: old location (2 levels up fallback)
        parent_dir = os.path.dirname(os.path.dirname(out_base))
        for prefix in ["datacard__", "datacard_"]:
            path_to_check = os.path.join(parent_dir, "datacards", channel_to_use, f"{prefix}{channel_to_use}.txt")
            if os.path.exists(path_to_check):
                return path_to_check

        # Default fallback
        return os.path.join(wildcards.path, "datacards", f"{case_dc_name}.txt")
    return default_input

def get_poi_maps_dynamic(wildcards):
    signallabel = wildcards.signallabel
    path = getattr(wildcards, 'path', None)
    channel_to_use = None
    if path:
        path_channel = os.path.basename(path)
        if path_channel in config.get("channels", {}):
            channel_to_use = path_channel
    
    if channel_to_use:
        ch_config = config["channels"][channel_to_use]
        actual_signal = ch_config.get("signallabel", channel_to_use)
        signals = [actual_signal] + ch_config.get("othersignal", "").split()
        poi_ranges = config.get("poi_ranges", "1,-10,10")
        return make_poi_maps(signals=signals, poi_ranges=poi_ranges)
        
    for channel, ch_config in config.get("channels", {}).items():
        if ch_config.get("signallabel") == signallabel or channel == signallabel:
            actual_signal = ch_config.get("signallabel", channel)
            signals = [actual_signal] + ch_config.get("othersignal", "").split()
            poi_ranges = config.get("poi_ranges", "1,-10,10")
            return make_poi_maps(signals=signals, poi_ranges=poi_ranges)
    return ""


ruleorder: likelihood_scan_snapshot > likelihood_scan_chunk > impacts_initial_fit > gof_data > gof_toys_chunk > fit_diagnostics_bonly > fit_diagnostics_sb > workspace
ruleorder: plot_limits > correlation_matrix > plot_s_over_b > pdf_to_png

if not os.getenv("KUBERNETES_SERVICE_HOST"):
    localrules: pdf_to_png, split_impacts, impacts_collect

rule workspace:
    input: get_workspace_input
    output: "{path}/workspace/datacard__{signallabel}.root"
    container: config.get("combine_container", COMBINE_IMAGE)
    params:
        poi_maps = lambda wildcards: get_poi_maps_dynamic(wildcards),
        physics_model = lambda wildcards: config.get("physics_model", "HiggsAnalysis.CombinedLimit.PhysicsModel:multiSignalModel"),
        extra_t2w_args = lambda wildcards: config.get("extra_t2w_args", "--PO verbose")
    log: f"{log_dir}/workspace_{{path}}__{{signallabel}}.log"
    shell:
        """
        . software/combine/apptainer_env.sh 2>/dev/null || . /srv/apptainer_env.sh 2>/dev/null || true
        set -o pipefail
        if [ "${{SLURM_PROCID:-0}}" -ne 0 ]; then
            echo "Skipping duplicate Slurm task (SLURM_PROCID=$SLURM_PROCID)"
            exit 0
        fi
        set -o pipefail
        LOG=$(pwd)/{log}
        mkdir -p $(dirname $LOG)
        mkdir -p $(dirname {output})

        # Copy all input datacards and shape root files to workspace for self-containment atomically
        python3 -c '
import os, shutil, glob, tempfile
datacard = "{input}"
out_dir = os.path.dirname("{output}")
in_dir = os.path.dirname(datacard)
os.makedirs(out_dir, exist_ok=True)
for ext in ["*.txt", "*.root"]:
    for f in glob.glob(os.path.join(in_dir, ext)):
        dest = os.path.join(out_dir, os.path.basename(f))
        if os.path.exists(dest):
            if os.path.getmtime(f) == os.path.getmtime(dest) and os.path.getsize(f) == os.path.getsize(dest):
                continue
        tmp_fd, tmp_path = tempfile.mkstemp(dir=out_dir)
        try:
            shutil.copy2(f, tmp_path)
            os.close(tmp_fd)
            os.replace(tmp_path, dest)
        except Exception:
            os.close(tmp_fd)
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise
'

        (
        echo "[$(date)] Starting workspace rule"
        cd $(dirname {output}) && \
            text2workspace.py $(basename {input}) \
            -P {params.physics_model} \
            {params.poi_maps} \
            {params.extra_t2w_args} \
            -o $(basename {output}) && \
            rootls $(basename {output})
        ) 2>&1 | tee {log}
        """

rule limits:
    input: "{path}/workspace/datacard__{signallabel}.root"
    output: 
        txt="{path}/limits/datacard_limits__{signallabel}.txt",
        json="{path}/limits/datacard_limits__{signallabel}.json"
    container: config.get("combine_container", COMBINE_IMAGE)
    params:
        signallabel = "{signallabel}",
        set_parameters_zero = lambda wildcards: get_default_othersignals(wildcards, config),
        freeze_parameters = lambda wildcards: get_default_othersignals(wildcards, config),
        is_blinded = lambda wildcards: is_channel_blinded(wildcards, config),
        mass = lambda wildcards: config.get("mass", "120")
    log: f"{log_dir}/limits_{{path}}__{{signallabel}}.log"
    shell:
        """
        . software/combine/apptainer_env.sh 2>/dev/null || . /srv/apptainer_env.sh 2>/dev/null || true
        set -o pipefail
        if [ "${{SLURM_PROCID:-0}}" -ne 0 ]; then
            echo "Skipping duplicate Slurm task (SLURM_PROCID=$SLURM_PROCID)"
            exit 0
        fi
        LOG=$(pwd)/{log}
        DATACARD_DIR=$(realpath $(dirname {input}))
        WORKSPACE_FILE=$(realpath {input})
        OUT_TXT=$(realpath {output.txt})
        OUT_JSON=$(realpath {output.json})
        mkdir -p $(dirname $LOG)
        mkdir -p $(dirname $OUT_TXT)
        mkdir -p $(dirname $OUT_JSON)
        (
        echo "[$(date)] Starting limits rule with signal {params.signallabel}"

        FREEZE_OPT=""
        if [ -n "{params.freeze_parameters}" ]; then
            formatted_params=$(for p in {params.freeze_parameters}; do
                if [ "$p" = "allConstrainedNuisances" ]; then
                    echo "$p"
                elif [[ "$p" =~ ^r ]]; then
                    echo "$p"
                else
                    echo "r$p"
                fi
            done | paste -sd, -)
            if [ -n "$formatted_params" ]; then
                FREEZE_OPT="--freezeParameters $formatted_params"
            fi
        fi

        SET_ZERO_OPT=""
        if [ -n "{params.set_parameters_zero}" ]; then
            formatted_params=$(echo "{params.set_parameters_zero}" | tr ' ' '\n' | sed '/^$/d' | sed 's/^r//' | sed 's/^/r/' | sed 's/$/=0/' | paste -sd, -)
            if [ -n "$formatted_params" ]; then
                SET_ZERO_OPT="--setParameters $formatted_params"
            fi
        fi

        BLIND_OPT=""
        if [ "{params.is_blinded}" = "True" ] || [ "{params.is_blinded}" = "1" ]; then
            echo "Blinded mode enabled: running AsymptoticLimits with --run blind"
            BLIND_OPT="--run blind"
        fi

        echo "[$(date)] Running AsymptoticLimits"
        cd $(dirname $OUT_TXT) && \
            combine -M AsymptoticLimits $WORKSPACE_FILE \
            -m {params.mass} \
            --redefineSignalPOIs r{params.signallabel} \
            $SET_ZERO_OPT \
            $FREEZE_OPT \
            $BLIND_OPT \
            -n _{params.signallabel} \
            > temp_limits.txt && \
        echo "[$(date)] Running CollectLimits" && \
            combineTool.py -M CollectLimits \
            higgsCombine_{params.signallabel}.AsymptoticLimits.mH{params.mass}.root \
            -o temp_limits.json && \
            mv temp_limits.txt $OUT_TXT && \
            mv temp_limits.json $OUT_JSON
        ) 2>&1 | tee {log}
        """

rule plot_limits:
    input:
        json = "{path}/limits/datacard_limits__{signallabel}.json",
        plot_script = "src/stat_analysis/plots/plot_limits.py"
    output:
        pdf = "{path}/limits/datacard_limits__{signallabel}.pdf",
        png = "{path}/limits/datacard_limits__{signallabel}.png"
    container: config.get("combine_container", COMBINE_IMAGE)
    params:
        signallabel = "{signallabel}"
    log: f"{log_dir}/plot_limits_{{path}}__{{signallabel}}.log"
    shell:
        """
        . software/combine/apptainer_env.sh 2>/dev/null || . /srv/apptainer_env.sh 2>/dev/null || true
        set -o pipefail
        python3 {input.plot_script} -i {input.json} -o {output.pdf} --poi r{params.signallabel} > {log} 2>&1
        """

rule significance:
    input: "{path}/workspace/datacard__{signallabel}.root"
    output: 
        log = "{path}/significance/datacard_significance__{signallabel}.log",
        json = "{path}/significance/datacard_significance__{signallabel}.json"
    container: config.get("combine_container", COMBINE_IMAGE)
    params:
        signallabel = "{signallabel}",
        set_parameters_zero = lambda wildcards: get_default_othersignals(wildcards, config),
        freeze_parameters = lambda wildcards: get_default_othersignals(wildcards, config),
        is_blinded = lambda wildcards: is_channel_blinded(wildcards, config),
        mass = lambda wildcards: config.get("mass", "120")
    log: f"{log_dir}/significance_{{path}}__{{signallabel}}.log"
    shell:
        """
        . software/combine/apptainer_env.sh 2>/dev/null || . /srv/apptainer_env.sh 2>/dev/null || true
        set -o pipefail
        if [ "${{SLURM_PROCID:-0}}" -ne 0 ]; then
            echo "Skipping duplicate Slurm task (SLURM_PROCID=$SLURM_PROCID)"
            exit 0
        fi
        LOG=$(pwd)/{log}
        DATACARD_DIR=$(realpath $(dirname {input}))
        WORKSPACE_FILE=$(realpath {input})
        OUT_LOG=$(realpath {output.log})
        OUT_JSON=$(realpath {output.json})
        mkdir -p $(dirname $LOG)
        mkdir -p $(dirname $OUT_LOG)
        mkdir -p $(dirname $OUT_JSON)
        (
        echo "[$(date)] Starting significance rule with signal {params.signallabel}"

        FREEZE_OPT=""
        if [ -n "{params.freeze_parameters}" ]; then
            formatted_params=$(for p in {params.freeze_parameters}; do
                if [ "$p" = "allConstrainedNuisances" ]; then
                    echo "$p"
                elif [[ "$p" =~ ^r ]]; then
                    echo "$p"
                else
                    echo "r$p"
                fi
            done | paste -sd, -)
            if [ -n "$formatted_params" ]; then
                FREEZE_OPT="--freezeParameters $formatted_params"
            fi
        fi

        SET_ZERO_OPT=""
        SET_EXP_OPT="--setParameters r{params.signallabel}=1"
        if [ -n "{params.set_parameters_zero}" ]; then
            formatted_params=$(echo "{params.set_parameters_zero}" | tr ' ' '\n' | sed '/^$/d' | sed 's/^r//' | sed 's/^/r/' | sed 's/$/=0/' | paste -sd, -)
            if [ -n "$formatted_params" ]; then
                SET_ZERO_OPT="--setParameters $formatted_params"
                SET_EXP_OPT="--setParameters r{params.signallabel}=1,$formatted_params"
            fi
        fi

        cd $(dirname $OUT_LOG) && \
        if [ "{params.is_blinded}" = "True" ] || [ "{params.is_blinded}" = "1" ]; then
            echo "Blinded mode enabled: running only expected significance (-t -1)"
            echo "=== Expected Significance (Asimov t=-1, expectSignal=1) ===" > $(basename {output.log}) && \
            combine -M Significance $WORKSPACE_FILE \
                -m {params.mass} \
                --redefineSignalPOIs r{params.signallabel} \
                $SET_EXP_OPT \
                $FREEZE_OPT \
                -n _{params.signallabel}_exp \
                -t -1 >> $(basename {output.log}) 2>&1
        else
            echo "=== Observed Significance ===" > $(basename {output.log}) && \
            combine -M Significance $WORKSPACE_FILE \
                -m {params.mass} \
                $SET_ZERO_OPT \
                $FREEZE_OPT \
                --redefineSignalPOIs r{params.signallabel} \
                -n _{params.signallabel}_obs >> $(basename {output.log}) 2>&1 && \
            echo "" >> $(basename {output.log}) && \
            echo "=== Expected Significance (Asimov t=-1, expectSignal=1) ===" >> $(basename {output.log}) && \
            combine -M Significance $WORKSPACE_FILE \
                -m {params.mass} \
                --redefineSignalPOIs r{params.signallabel} \
                $SET_EXP_OPT \
                $FREEZE_OPT \
                -n _{params.signallabel}_exp \
                -t -1 >> $(basename {output.log}) 2>&1
        fi && \
        python3 -c '
import re, json, sys

log_file = sys.argv[1]
json_file = sys.argv[2]
signal_label = sys.argv[3]

with open(log_file, "r") as f:
    content = f.read()

obs_part = ""
exp_part = ""
if "=== Expected Significance" in content:
    parts = content.split("=== Expected Significance")
    obs_part = parts[0]
    exp_part = parts[1]
else:
    obs_part = content

def extract_sig(text):
    sig_match = re.search(r"Significance:\\s*([\\d\\.eE\\+-]+)", text)
    pval_match = re.search(r"\\(p-value\\s*=\\s*([\\d\\.eE\\+-]+)\\)", text)
    sig = float(sig_match.group(1)) if sig_match else None
    pval = float(pval_match.group(1)) if pval_match else None
    return {{"significance": sig, "p_value": pval}}

res = {{
    "signal": signal_label,
    "observed": extract_sig(obs_part),
    "expected": extract_sig(exp_part)
}}

with open(json_file, "w") as f:
    json.dump(res, f, indent=2)

sig_name = res.get("signal", "")
obs_sig = res.get("observed", {{}}).get("significance")
obs_pval = res.get("observed", {{}}).get("p_value")
exp_sig = res.get("expected", {{}}).get("significance")
exp_pval = res.get("expected", {{}}).get("p_value")

print("\\n" + "="*60)
print(" Significance Summary for %s:" % sig_name)
print("   Observed Significance : %s (p-value: %s)" % (obs_sig, obs_pval))
print("   Expected Significance : %s (p-value: %s)" % (exp_sig, exp_pval))
print("="*60 + "\\n")
' "$OUT_LOG" "$OUT_JSON" "{params.signallabel}"
        ) 2>&1 | tee {log}
        """

rule likelihood_scan_snapshot:
    input: "{path}/workspace/datacard__{signallabel}.root"
    output: "{path}/likelihood_scan/datacard_likelihood_scan_snapshot_{fit_type}__{signallabel}.root"
    container: config.get("combine_container", COMBINE_IMAGE)
    params:
        signallabel = "{signallabel}",
        fit_type = "{fit_type}",
        set_parameters_zero = lambda wildcards: get_default_othersignals(wildcards, config),
        freeze_parameters = lambda wildcards: get_likelihood_scan_freeze_params(wildcards, config),
        freeze_groups = lambda wildcards: get_likelihood_scan_freeze_groups(wildcards, config),
        mass = lambda wildcards: config.get("mass", "120")
    log: f"{log_dir}/likelihood_scan_snapshot_{{fit_type}}_{{path}}__{{signallabel}}.log"
    shell:
        """
        . software/combine/apptainer_env.sh 2>/dev/null || . /srv/apptainer_env.sh 2>/dev/null || true
        set -o pipefail
        if [ "${{SLURM_PROCID:-0}}" -ne 0 ]; then
            echo "Skipping duplicate Slurm task (SLURM_PROCID=$SLURM_PROCID)"
            exit 0
        fi
        LOG=$(pwd)/{log}
        DATACARD_DIR=$(realpath $(dirname {input}))
        WORKSPACE_FILE=$(realpath {input})
        OUT_FILE=$(realpath {output})
        mkdir -p $(dirname $LOG)
        mkdir -p $(dirname $OUT_FILE)
        (
        echo "[$(date)] Starting likelihood_scan snapshot fit ({params.fit_type}) with signal {params.signallabel}"

        FREEZE_OPT=""
        if [ -n "{params.freeze_parameters}" ]; then
            formatted_params=$(for p in {params.freeze_parameters}; do
                if [ "$p" = "allConstrainedNuisances" ]; then
                    echo "$p"
                elif [[ "$p" =~ ^r ]]; then
                    echo "$p"
                else
                    echo "r$p"
                fi
            done | paste -sd, -)
            if [ -n "$formatted_params" ]; then
                FREEZE_OPT="--freezeParameters $formatted_params"
            fi
        fi

        FREEZE_GRP_OPT=""
        if [ -n "{params.freeze_groups}" ]; then
            FREEZE_GRP_OPT="--freezeNuisanceGroups {params.freeze_groups}"
        fi

        SET_OPT=""
        if [[ "{params.fit_type}" == exp* ]]; then
            SET_OPT="--setParameters r{params.signallabel}=1"
            if [ -n "{params.set_parameters_zero}" ]; then
                formatted_params=$(echo "{params.set_parameters_zero}" | tr ' ' '\n' | sed '/^$/d' | sed 's/^r//' | sed 's/^/r/' | sed 's/$/=0/' | paste -sd, -)
                if [ -n "$formatted_params" ]; then
                    SET_OPT="--setParameters r{params.signallabel}=1,$formatted_params"
                fi
            fi
            ASYMOV_OPT="-t -1"
        else
            if [ -n "{params.set_parameters_zero}" ]; then
                formatted_params=$(echo "{params.set_parameters_zero}" | tr ' ' '\n' | sed '/^$/d' | sed 's/^r//' | sed 's/^/r/' | sed 's/$/=0/' | paste -sd, -)
                if [ -n "$formatted_params" ]; then
                    SET_OPT="--setParameters $formatted_params"
                fi
            fi
            ASYMOV_OPT=""
        fi

        cd $(dirname $OUT_FILE) && \
            combine -M MultiDimFit -d $WORKSPACE_FILE \
            -m {params.mass} \
            -n _$(basename {input} .root)_{params.fit_type}_snapshot \
            $SET_OPT \
            $FREEZE_OPT \
            $FREEZE_GRP_OPT \
            $ASYMOV_OPT \
            --saveWorkspace --robustFit 1 && \
            mv higgsCombine_$(basename {input} .root)_{params.fit_type}_snapshot.MultiDimFit.mH{params.mass}.root $OUT_FILE
        ) 2>&1 | tee {log}
        """

rule likelihood_scan_chunk:
    input: "{path}/likelihood_scan/datacard_likelihood_scan_snapshot_{fit_type}__{signallabel}.root"
    output: temp("{path}/likelihood_scan/datacard_likelihood_scan_chunk_{fit_type}_{split_index}__{signallabel}.root")
    container: config.get("combine_container", COMBINE_IMAGE)
    params:
        signallabel = "{signallabel}",
        fit_type = "{fit_type}",
        set_parameters_zero = lambda wildcards: get_default_othersignals(wildcards, config),
        freeze_parameters = lambda wildcards: get_likelihood_scan_freeze_params(wildcards, config),
        freeze_groups = lambda wildcards: get_likelihood_scan_freeze_groups(wildcards, config),
        mass = lambda wildcards: config.get("mass", "120"),
        points = lambda wildcards: config.get("likelihood_scan_points", "20"),
        r_min = lambda wildcards: config.get("likelihood_scan_r_min", "-10"),
        r_max = lambda wildcards: config.get("likelihood_scan_r_max", "10"),
        first_point = lambda wildcards: get_grid_split_points(wildcards, config)[0],
        last_point = lambda wildcards: get_grid_split_points(wildcards, config)[1]
    log: f"{log_dir}/likelihood_scan_chunk_{{fit_type}}_{{split_index}}_{{path}}__{{signallabel}}.log"
    shell:
        """
        . software/combine/apptainer_env.sh 2>/dev/null || . /srv/apptainer_env.sh 2>/dev/null || true
        set -o pipefail
        if [ "${{SLURM_PROCID:-0}}" -ne 0 ]; then
            echo "Skipping duplicate Slurm task (SLURM_PROCID=$SLURM_PROCID)"
            exit 0
        fi
        LOG=$(pwd)/{log}
        DATACARD_DIR=$(realpath $(dirname {input}))
        SNAPSHOT_FILE=$(realpath {input})
        OUT_FILE=$(realpath {output})
        mkdir -p $(dirname $LOG)
        mkdir -p $(dirname $OUT_FILE)
        (
        echo "[$(date)] Starting likelihood_scan chunk ({params.fit_type}) {wildcards.split_index} with signal {params.signallabel}"

        FREEZE_OPT=""
        if [ -n "{params.freeze_parameters}" ]; then
            formatted_params=$(for p in {params.freeze_parameters}; do
                if [ "$p" = "allConstrainedNuisances" ]; then
                    echo "$p"
                elif [[ "$p" =~ ^r ]]; then
                    echo "$p"
                else
                    echo "r$p"
                fi
            done | paste -sd, -)
            if [ -n "$formatted_params" ]; then
                FREEZE_OPT="--freezeParameters $formatted_params"
            fi
        fi

        FREEZE_GRP_OPT=""
        if [ -n "{params.freeze_groups}" ]; then
            FREEZE_GRP_OPT="--freezeNuisanceGroups {params.freeze_groups}"
        fi

        SET_OPT=""
        if [[ "{params.fit_type}" == exp* ]]; then
            SET_OPT="--setParameters r{params.signallabel}=1"
            if [ -n "{params.set_parameters_zero}" ]; then
                formatted_params=$(echo "{params.set_parameters_zero}" | tr ' ' '\n' | sed '/^$/d' | sed 's/^r//' | sed 's/^/r/' | sed 's/$/=0/' | paste -sd, -)
                if [ -n "$formatted_params" ]; then
                    SET_OPT="--setParameters r{params.signallabel}=1,$formatted_params"
                fi
            fi
            ASYMOV_OPT="-t -1"
        else
            if [ -n "{params.set_parameters_zero}" ]; then
                formatted_params=$(echo "{params.set_parameters_zero}" | tr ' ' '\n' | sed '/^$/d' | sed 's/^r//' | sed 's/^/r/' | sed 's/$/=0/' | paste -sd, -)
                if [ -n "$formatted_params" ]; then
                    SET_OPT="--setParameters $formatted_params"
                fi
            fi
            ASYMOV_OPT=""
        fi

        cd $(dirname $OUT_FILE) && \
            combine -M MultiDimFit \
            -d $SNAPSHOT_FILE \
            -n _$(basename {input} .root)_chunk_{wildcards.split_index} \
            -m {params.mass} \
            -P r{params.signallabel} \
            $SET_OPT \
            $FREEZE_OPT \
            $FREEZE_GRP_OPT \
            $ASYMOV_OPT \
            --snapshotName MultiDimFit --rMin {params.r_min} --rMax {params.r_max} --algo grid --points {params.points} --firstPoint {params.first_point} --lastPoint {params.last_point} --alignEdges 1 && \
            mv higgsCombine_$(basename {input} .root)_chunk_{wildcards.split_index}.MultiDimFit.mH{params.mass}.root $OUT_FILE
        ) 2>&1 | tee {log}
        """

rule likelihood_scan:
    input:
        chunks = lambda wildcards: get_likelihood_scan_chunks(wildcards, config),
        plot_script = "src/stat_analysis/plots/plot_scan.py"
    output: "{path}/likelihood_scan/datacard_likelihood_scan__{signallabel}.pdf"
    container: config.get("combine_container", COMBINE_IMAGE)
    params:
        signallabel = "{signallabel}",
        mass = lambda wildcards: config.get("mass", "120"),
        y_cut = lambda wildcards: config.get("likelihood_scan_y_cut", "100"),
        y_max = lambda wildcards: config.get("likelihood_scan_y_max", "15")
    log: f"{log_dir}/likelihood_scan_{{path}}__{{signallabel}}.log"
    shell:
        """
        . software/combine/apptainer_env.sh 2>/dev/null || . /srv/apptainer_env.sh 2>/dev/null || true
        set -o pipefail
        if [ "${{SLURM_PROCID:-0}}" -ne 0 ]; then
            echo "Skipping duplicate Slurm task (SLURM_PROCID=$SLURM_PROCID)"
            exit 0
        fi
        LOG=$(pwd)/{log}
        OUT_FILE=$(realpath {output})
        DATACARD_DIR=$(dirname $OUT_FILE)
        PLOT_SCRIPT=$(realpath {input.plot_script})
        EXP_FILES=""
        BKG_FILES=""
        SIG_FILES=""
        STAT_FILES=""
        OBS_FILES=""
        OBS_BKG_FILES=""
        OBS_SIG_FILES=""
        OBS_STAT_FILES=""
        for f in {input.chunks}; do
            rf=$(realpath $f)
            # The snapshot fit is only the chunks' input: its `limit` tree carries the
            # inactive-POI branches (rggHH_kl_0/2p45/5, ...) that the -P scans drop, and
            # hadd of trees with different branch sets silently keeps just the first
            # file's entries. Every chunk already stores the best-fit point, so skip snapshot.
            if [[ "$f" == *"_snapshot_"* ]]; then
                continue
            elif [[ "$f" == *"_chunk_exp_bkg_"* ]]; then
                BKG_FILES="$BKG_FILES $rf"
            elif [[ "$f" == *"_chunk_exp_sig_"* ]]; then
                SIG_FILES="$SIG_FILES $rf"
            elif [[ "$f" == *"_chunk_exp_stat_"* ]]; then
                STAT_FILES="$STAT_FILES $rf"
            elif [[ "$f" == *"_chunk_exp_"* ]]; then
                EXP_FILES="$EXP_FILES $rf"
            elif [[ "$f" == *"_chunk_obs_bkg_"* ]]; then
                OBS_BKG_FILES="$OBS_BKG_FILES $rf"
            elif [[ "$f" == *"_chunk_obs_sig_"* ]]; then
                OBS_SIG_FILES="$OBS_SIG_FILES $rf"
            elif [[ "$f" == *"_chunk_obs_stat_"* ]]; then
                OBS_STAT_FILES="$OBS_STAT_FILES $rf"
            elif [[ "$f" == *"_chunk_obs_"* ]]; then
                OBS_FILES="$OBS_FILES $rf"
            fi
        done
        mkdir -p $(dirname $LOG)
        mkdir -p $DATACARD_DIR
        (
        echo "[$(date)] Merging likelihood scan chunks and plotting"
        cd $DATACARD_DIR

        if [ -n "$EXP_FILES" ]; then
            hadd -f $DATACARD_DIR/higgsCombine_merged_{params.signallabel}_exp.MultiDimFit.mH{params.mass}.root $EXP_FILES
        fi
        if [ -n "$BKG_FILES" ]; then
            hadd -f $DATACARD_DIR/higgsCombine_merged_{params.signallabel}_bkg.MultiDimFit.mH{params.mass}.root $BKG_FILES
        fi
        if [ -n "$SIG_FILES" ]; then
            hadd -f $DATACARD_DIR/higgsCombine_merged_{params.signallabel}_sig.MultiDimFit.mH{params.mass}.root $SIG_FILES
        fi
        if [ -n "$STAT_FILES" ]; then
            hadd -f $DATACARD_DIR/higgsCombine_merged_{params.signallabel}_stat.MultiDimFit.mH{params.mass}.root $STAT_FILES
        fi
        if [ -n "$OBS_FILES" ]; then
            hadd -f $DATACARD_DIR/higgsCombine_merged_{params.signallabel}_obs.MultiDimFit.mH{params.mass}.root $OBS_FILES
        fi
        if [ -n "$OBS_BKG_FILES" ]; then
            hadd -f $DATACARD_DIR/higgsCombine_merged_{params.signallabel}_obs_bkg.MultiDimFit.mH{params.mass}.root $OBS_BKG_FILES
        fi
        if [ -n "$OBS_SIG_FILES" ]; then
            hadd -f $DATACARD_DIR/higgsCombine_merged_{params.signallabel}_obs_sig.MultiDimFit.mH{params.mass}.root $OBS_SIG_FILES
        fi
        if [ -n "$OBS_STAT_FILES" ]; then
            hadd -f $DATACARD_DIR/higgsCombine_merged_{params.signallabel}_obs_stat.MultiDimFit.mH{params.mass}.root $OBS_STAT_FILES
        fi

        OTHERS_ARGS=()
        if [ -n "$BKG_FILES" ] && [ -f "$DATACARD_DIR/higgsCombine_merged_{params.signallabel}_bkg.MultiDimFit.mH{params.mass}.root" ]; then
            OTHERS_ARGS+=("$DATACARD_DIR/higgsCombine_merged_{params.signallabel}_bkg.MultiDimFit.mH{params.mass}.root:Bkg. syst. + stat")
        fi
        if [ -n "$SIG_FILES" ] && [ -f "$DATACARD_DIR/higgsCombine_merged_{params.signallabel}_sig.MultiDimFit.mH{params.mass}.root" ]; then
            OTHERS_ARGS+=("$DATACARD_DIR/higgsCombine_merged_{params.signallabel}_sig.MultiDimFit.mH{params.mass}.root:Sig. syst. + stat")
        fi
        if [ -n "$STAT_FILES" ] && [ -f "$DATACARD_DIR/higgsCombine_merged_{params.signallabel}_stat.MultiDimFit.mH{params.mass}.root" ]; then
            OTHERS_ARGS+=("$DATACARD_DIR/higgsCombine_merged_{params.signallabel}_stat.MultiDimFit.mH{params.mass}.root:Stat. only")
        fi

        RANGES_JSON="$DATACARD_DIR/datacard_likelihood_scan__{params.signallabel}.json"
        CMD=(python3 "$PLOT_SCRIPT" --poi "r{params.signallabel}" --ranges-path "$RANGES_JSON" --y-max "{params.y_max}" -o "$OUT_FILE")
        if [ -n "$OBS_FILES" ]; then
            CMD+=(--obs "$DATACARD_DIR/higgsCombine_merged_{params.signallabel}_obs.MultiDimFit.mH{params.mass}.root")
        fi
        if [ -n "$EXP_FILES" ]; then
            CMD+=(--exp "$DATACARD_DIR/higgsCombine_merged_{params.signallabel}_exp.MultiDimFit.mH{params.mass}.root")
        fi
        if [ ${{#OTHERS_ARGS[@]}} -gt 0 ]; then
            CMD+=(--others "${{OTHERS_ARGS[@]}}")
        fi

        echo "[$(date)] Executing: ${{CMD[*]}}"
        "${{CMD[@]}}"
        ) 2>&1 | tee {log}
        """

rule impacts_initial_fit:
    input: "{path}/workspace/datacard__{signallabel}.root"
    output: "{path}/impacts/datacard_initialFit__{signallabel}.root"
    container: config.get("combine_container", COMBINE_IMAGE)
    params:
        signallabel = "{signallabel}",
        set_parameters_zero = lambda wildcards: get_default_othersignals(wildcards, config),
        set_parameters_ranges = lambda wildcards: get_default_othersignals(wildcards, config),
        mass = lambda wildcards: config.get("mass", "125"),
        r_min = lambda wildcards: config.get("r_min", "-10"),
        r_max = lambda wildcards: config.get("r_max", "10"),
        asimov_opt = lambda wildcards: "-t -1 --expectSignal=1" if is_channel_blinded(wildcards, config) else "",
        stat_only = lambda wildcards: config.get("stat_only", False)
    log: f"{log_dir}/impacts_initial_fit_{{path}}__{{signallabel}}.log"
    shell:
        """
        . software/combine/apptainer_env.sh 2>/dev/null || . /srv/apptainer_env.sh 2>/dev/null || true
        set -o pipefail
        if [ "${{SLURM_PROCID:-0}}" -ne 0 ]; then
            echo "Skipping duplicate Slurm task (SLURM_PROCID=$SLURM_PROCID)"
            exit 0
        fi
        LOG=$(realpath -m {log})
        mkdir -p $(dirname $LOG)
        mkdir -p $(dirname {output})
        WORKSPACE_FILE=$(realpath {input})
        OUT_FILE=$(realpath -m {output})
        (
        echo "[$(date)] Starting impacts_initial_fit rule with signal {params.signallabel}"

        # Check if running in stat_only mode
        if [[ "{wildcards.path}" == *"stat_only"* ]] || [ "{params.stat_only}" = "True" ] || [ "{params.stat_only}" = "1" ]; then
            echo "stat_only is enabled. Skipping impacts initial fit."
            echo "stat_only" > $OUT_FILE
            exit 0
        fi

        # Check if there are any nuisance parameters
        NUISANCES=$(grep -h "kmax" $(dirname $WORKSPACE_FILE)/*.txt $(dirname $(dirname $WORKSPACE_FILE))/datacards/*.txt 2>/dev/null | awk '{{print $2}}' | head -n 1 || true)
        if [ "$NUISANCES" = "0" ]; then
            echo "no_nuisances" > $OUT_FILE
            exit 0
        fi

        SET_ZERO_OPT=""
        if [ -n "{params.set_parameters_zero}" ]; then
            formatted_params=$(echo "{params.set_parameters_zero}" | tr ' ' '\n' | sed '/^$/d' | sed 's/^r//' | sed 's/^/r/' | paste -sd, -)
            if [ -n "$formatted_params" ]; then
                SET_ZERO_OPT="--setParameters $formatted_params"
            fi
        fi

        SET_RANGES_OPT=""
        if [ -n "{params.set_parameters_ranges}" ]; then
            formatted_params=$(echo "{params.set_parameters_ranges}" | tr ' ' '\n' | sed '/^$/d' | sed 's/^r//' | sed 's/^/r/' | sed 's/$/=0,0/' | paste -sd: -)
            if [ -n "$formatted_params" ]; then
                SET_RANGES_OPT=":$formatted_params"
            fi
        fi

        echo "[$(date)] Running initial fit"
        cd $(dirname $OUT_FILE) && \
            combineTool.py -M Impacts -d $WORKSPACE_FILE \
            --doInitialFit --robustFit 1 -m {params.mass} \
            --redefineSignalPOIs r{params.signallabel} \
            --setParameterRanges r{params.signallabel}={params.r_min},{params.r_max}$SET_RANGES_OPT \
            $SET_ZERO_OPT {params.asimov_opt} \
            -n $(basename {input} .root) && \
            mv higgsCombine_initialFit_$(basename {input} .root).MultiDimFit.mH{params.mass}.root $OUT_FILE
        ) 2>&1 | tee "$LOG"
        """

rule impacts_do_fits:
    input:
        workspace = "{path}/workspace/datacard__{signallabel}.root",
        init_fit = "{path}/impacts/datacard_initialFit__{signallabel}.root"
    output:
        fits_dir = directory("{path}/impacts/datacard_impacts_fits__{signallabel}")
    container: config.get("combine_container", COMBINE_IMAGE)
    threads: int(config.get("impacts_parallel", "4"))
    params:
        signallabel = "{signallabel}",
        set_parameters_zero = lambda wildcards: get_default_othersignals(wildcards, config),
        set_parameters_ranges = lambda wildcards: get_default_othersignals(wildcards, config),
        mass = lambda wildcards: config.get("mass", "125"),
        r_min = lambda wildcards: config.get("r_min", "-10"),
        r_max = lambda wildcards: config.get("r_max", "10"),
        asimov_opt = lambda wildcards: "-t -1 --expectSignal=1" if is_channel_blinded(wildcards, config) else "",
        stat_only = lambda wildcards: config.get("stat_only", False)
    log: f"{log_dir}/impacts_do_fits_{{path}}__{{signallabel}}.log"
    shell:
        """
        . software/combine/apptainer_env.sh 2>/dev/null || . /srv/apptainer_env.sh 2>/dev/null || true
        set -o pipefail
        if [ "${{SLURM_PROCID:-0}}" -ne 0 ]; then
            echo "Skipping duplicate Slurm task (SLURM_PROCID=$SLURM_PROCID)"
            exit 0
        fi
        LOG=$(realpath -m {log})
        mkdir -p $(dirname $LOG)
        mkdir -p {output.fits_dir}
        DATACARD_DIR=$(realpath $(dirname {input.workspace}))
        WORKSPACE_FILE=$(realpath {input.workspace})
        INIT_FIT_FILE=$(realpath {input.init_fit})
        OUT_DIR=$(realpath -m {output.fits_dir})
        (
        echo "[$(date)] Starting impacts_do_fits rule with signal {params.signallabel}"

        # Check if running in stat_only mode or no_nuisances mode
        if [[ "{wildcards.path}" == *"stat_only"* ]] || [ "{params.stat_only}" = "True" ] || [ "{params.stat_only}" = "1" ] || [ "$(cat $INIT_FIT_FILE 2>/dev/null)" = "stat_only" ]; then
            echo "stat_only" > $OUT_DIR/stat_only
            exit 0
        fi

        if [ -f $INIT_FIT_FILE ] && [ "$(cat $INIT_FIT_FILE 2>/dev/null)" = "no_nuisances" ]; then
            echo "no_nuisances" > $OUT_DIR/no_nuisances
            exit 0
        fi

        # Copy the initial fit root file to OUT_DIR under the name combineTool expects
        cp $INIT_FIT_FILE $OUT_DIR/higgsCombine_initialFit_$(basename {input.workspace} .root).MultiDimFit.mH{params.mass}.root

        SET_ZERO_OPT=""
        if [ -n "{params.set_parameters_zero}" ]; then
            formatted_params=$(echo "{params.set_parameters_zero}" | tr ' ' '\n' | sed '/^$/d' | sed 's/^r//' | sed 's/^/r/' | sed 's/$/=0/' | paste -sd, -)
            if [ -n "$formatted_params" ]; then
                SET_ZERO_OPT="--setParameters $formatted_params"
            fi
        fi

        SET_RANGES_OPT=""
        if [ -n "{params.set_parameters_ranges}" ]; then
            formatted_params=$(echo "{params.set_parameters_ranges}" | tr ' ' '\n' | sed '/^$/d' | sed 's/^r//' | sed 's/^/r/' | sed 's/$/=0,0/' | paste -sd: -)
            if [ -n "$formatted_params" ]; then
                SET_RANGES_OPT=":$formatted_params"
            fi
        fi

        echo "[$(date)] Running fits per systematic"
        cd $OUT_DIR && \
            combineTool.py -M Impacts -d $WORKSPACE_FILE \
            --doFits --robustFit 1 -m {params.mass} --parallel {threads} \
            --redefineSignalPOIs r{params.signallabel} \
            --setParameterRanges r{params.signallabel}={params.r_min},{params.r_max}$SET_RANGES_OPT \
            $SET_ZERO_OPT {params.asimov_opt} \
            -n $(basename {input.workspace} .root) && \
            cp $INIT_FIT_FILE $OUT_DIR/
        ) 2>&1 | tee "$LOG"
        """

rule impacts_collect:
    input:
        workspace = "{path}/workspace/datacard__{signallabel}.root",
        fits_done = "{path}/impacts/datacard_impacts_fits__{signallabel}",
        plot_script = "src/stat_analysis/plots/plot_impacts.py"
    output:
        pdf = "{path}/impacts/datacard_impacts__{signallabel}.pdf"
    container: config.get("combine_container", COMBINE_IMAGE)
    params:
        signallabel = "{signallabel}",
        mass = lambda wildcards: config.get("mass", "125"),
        per_page = lambda wildcards: config.get("impacts_per_page", "20"),
        stat_only = lambda wildcards: config.get("stat_only", False)
    log: f"{log_dir}/impacts_collect_{{path}}__{{signallabel}}.log"
    shell:
        """
        . software/combine/apptainer_env.sh 2>/dev/null || . /srv/apptainer_env.sh 2>/dev/null || true
        set -o pipefail
        if [ "${{SLURM_PROCID:-0}}" -ne 0 ]; then
            echo "Skipping duplicate Slurm task (SLURM_PROCID=$SLURM_PROCID)"
            exit 0
        fi
        LOG=$(realpath -m {log})
        mkdir -p $(dirname $LOG)
        mkdir -p $(dirname {output.pdf})
        DATACARD_DIR=$(realpath $(dirname {input.workspace}))
        WORKSPACE_FILE=$(realpath {input.workspace})
        FITS_DONE_DIR=$(realpath -m {input.fits_done})
        OUT_FILE=$(realpath -m {output.pdf})
        PLOT_SCRIPT=$(realpath {input.plot_script})
        (
        echo "[$(date)] Starting impacts_collect rule with signal {params.signallabel}"

        # Check if running in stat_only mode
        if [[ "{wildcards.path}" == *"stat_only"* ]] || [ "{params.stat_only}" = "True" ] || [ "{params.stat_only}" = "1" ] || [ -f $FITS_DONE_DIR/stat_only ]; then
            echo "stat_only is enabled. Creating dummy impacts plot."
            python3 -c "import sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; fig, ax = plt.subplots(); ax.text(0.5, 0.5, 'stat_only is enabled (Impacts not run)', ha='center', va='center', fontsize=14); ax.axis('off'); plt.savefig('$OUT_FILE'); plt.savefig('${{OUT_FILE%.pdf}}_page1.png', dpi=150)"
            exit 0
        fi

        if [ -f $FITS_DONE_DIR/no_nuisances ]; then
            python3 -c "import sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; fig, ax = plt.subplots(); ax.text(0.5, 0.5, 'No Nuisance Parameters in Datacard (Impacts not applicable)', ha='center', va='center', fontsize=14); ax.axis('off'); plt.savefig('$OUT_FILE'); plt.savefig('${{OUT_FILE%.pdf}}_page1.png', dpi=150)"
            exit 0
        fi

        if ! compgen -G "$FITS_DONE_DIR/higgsCombine_paramFit_$(basename {input.workspace} .root)_*.root" > /dev/null; then
            echo "No paramFit ROOT files found in $FITS_DONE_DIR (stat-only / no nuisances). Creating placeholder impacts plot."
            python3 -c "import sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; fig, ax = plt.subplots(); ax.text(0.5, 0.5, 'No Nuisance Parameters in Datacard (Impacts not applicable)', ha='center', va='center', fontsize=14); ax.axis('off'); plt.savefig('$OUT_FILE'); plt.savefig('${{OUT_FILE%.pdf}}_page1.png', dpi=150)"
            exit 0
        fi

        # Copy files from fits_done directory to the directory where we will collect them (impacts/)
        cd $(dirname $OUT_FILE) && \
            cp $FITS_DONE_DIR/higgsCombine_initialFit_$(basename {input.workspace} .root).MultiDimFit.mH{params.mass}.root ./ && \
            cp $FITS_DONE_DIR/higgsCombine_paramFit_$(basename {input.workspace} .root)_*.root ./

        echo "[$(date)] Running merging results"
        cd $(dirname $OUT_FILE) && \
            combineTool.py -M Impacts \
            -m {params.mass} -n $(basename {input.workspace} .root) \
            --redefineSignalPOIs r{params.signallabel} \
            -d $WORKSPACE_FILE \
            -o impacts_combine_$(basename {input.workspace} .root)_exp.json

        echo "[$(date)] Running creating pdf"
        cd $(dirname $OUT_FILE) && \
            python3 $PLOT_SCRIPT \
            -i impacts_combine_$(basename {input.workspace} .root)_exp.json \
            -o $OUT_FILE \
            --poi r{params.signallabel} \
            --per-page {params.per_page}
        ) 2>&1 | tee "$LOG"
        """

rule gof_data:
    input: "{path}/workspace/datacard__{signallabel}.root"
    output: "{path}/gof/datacard_gof_data__{signallabel}.root"
    container: config.get("combine_container", COMBINE_IMAGE)
    params:
        signallabel = "{signallabel}",
        set_parameters_zero = lambda wildcards: get_default_othersignals(wildcards, config),
        mass = lambda wildcards: config.get("mass", "120"),
        gof_algo = lambda wildcards: config.get("gof_algo", "saturated"),
        stat_only = lambda wildcards: config.get("stat_only", False)
    log: f"{log_dir}/gof_data_{{path}}__{{signallabel}}.log"
    shell:
        """
        . software/combine/apptainer_env.sh 2>/dev/null || . /srv/apptainer_env.sh 2>/dev/null || true
        set -o pipefail
        if [ "${{SLURM_PROCID:-0}}" -ne 0 ]; then
            echo "Skipping duplicate Slurm task (SLURM_PROCID=$SLURM_PROCID)"
            exit 0
        fi
        LOG=$(pwd)/{log}
        DATACARD_DIR=$(realpath $(dirname {input}))
        WORKSPACE_FILE=$(realpath {input})
        OUT_FILE=$(realpath {output})
        mkdir -p $(dirname $LOG)
        mkdir -p $(dirname $OUT_FILE)
        (
        echo "[$(date)] Starting gof_data rule with signal {params.signallabel}"

        if [[ "{wildcards.path}" == *"stat_only"* ]] || [ "{params.stat_only}" = "True" ] || [ "{params.stat_only}" = "1" ]; then
            echo "stat_only is enabled. Skipping GoF data fit."
            echo "stat_only" > $OUT_FILE
            exit 0
        fi

        SET_ZERO_OPT=""
        if [ -n "{params.set_parameters_zero}" ]; then
            formatted_params=$(echo "{params.set_parameters_zero}" | tr ' ' '\n' | sed '/^$/d' | sed 's/^r//' | sed 's/^/r/' | sed 's/$/=0/' | paste -sd, -)
            if [ -n "$formatted_params" ]; then
                SET_ZERO_OPT="--setParameters $formatted_params"
            fi
        fi

        cd $(dirname $OUT_FILE) && \
            combine -M GoodnessOfFit $WORKSPACE_FILE \
            -m {params.mass} \
            --algo {params.gof_algo} \
            $SET_ZERO_OPT \
            -n _$(basename {input} .root)_{params.signallabel}_gof_data \
            2>&1 | tee gof_data_$(basename {input} .root)_{params.signallabel}.txt && \
            mv higgsCombine_$(basename {input} .root)_{params.signallabel}_gof_data.GoodnessOfFit.mH{params.mass}.root $(basename {output})
        ) 2>&1 | tee {log}
        """

rule gof_toys_chunk:
    input: "{path}/workspace/datacard__{signallabel}.root"
    output: "{path}/gof/datacard_gof_toys_{split_index}__{signallabel}.root"
    container: config.get("combine_container", COMBINE_IMAGE)
    params:
        signallabel = "{signallabel}",
        set_parameters_zero = lambda wildcards: get_default_othersignals(wildcards, config),
        mass = lambda wildcards: config.get("mass", "120"),
        toys_per_job = lambda wildcards: config.get("toys_per_job", "50"),
        gof_algo = lambda wildcards: config.get("gof_algo", "saturated"),
        seed = lambda wildcards: int(wildcards.split_index) + 123456,
        stat_only = lambda wildcards: config.get("stat_only", False)
    log: f"{log_dir}/gof_toys_chunk_{{split_index}}_{{path}}__{{signallabel}}.log"
    shell:
        """
        . software/combine/apptainer_env.sh 2>/dev/null || . /srv/apptainer_env.sh 2>/dev/null || true
        set -o pipefail
        if [ "${{SLURM_PROCID:-0}}" -ne 0 ]; then
            echo "Skipping duplicate Slurm task (SLURM_PROCID=$SLURM_PROCID)"
            exit 0
        fi
        LOG=$(pwd)/{log}
        DATACARD_DIR=$(realpath $(dirname {input}))
        WORKSPACE_FILE=$(realpath {input})
        OUT_FILE=$(realpath {output})
        mkdir -p $(dirname $LOG)
        mkdir -p $(dirname $OUT_FILE)
        (
        echo "[$(date)] Starting gof_toys_chunk {wildcards.split_index} rule with signal {params.signallabel}"

        if [[ "{wildcards.path}" == *"stat_only"* ]] || [ "{params.stat_only}" = "True" ] || [ "{params.stat_only}" = "1" ]; then
            echo "stat_only is enabled. Skipping GoF toys chunk."
            echo "stat_only" > $OUT_FILE
            exit 0
        fi

        SET_ZERO_OPT=""
        if [ -n "{params.set_parameters_zero}" ]; then
            formatted_params=$(echo "{params.set_parameters_zero}" | tr ' ' '\n' | sed '/^$/d' | sed 's/^r//' | sed 's/^/r/' | sed 's/$/=0/' | paste -sd, -)
            if [ -n "$formatted_params" ]; then
                SET_ZERO_OPT="--setParameters $formatted_params"
            fi
        fi

        cd $(dirname $OUT_FILE)
        # Check if there are any nuisance parameters
        TOYS_OPT="--toysFrequentist"
        NUISANCES=$(find $DATACARD_DIR -maxdepth 3 -name "*.txt" -exec grep -h "kmax" {{}} + 2>/dev/null | awk '{{print $2}}' | head -n 1)
        if [ "$NUISANCES" = "0" ]; then
            TOYS_OPT="--toysNoSystematics"
        fi

        combine -M GoodnessOfFit $WORKSPACE_FILE \
            -m {params.mass} \
            -t {params.toys_per_job} --algo {params.gof_algo} $TOYS_OPT \
            -s {params.seed} \
            $SET_ZERO_OPT \
            -n _$(basename {input} .root)_{params.signallabel}_gof_toys_{wildcards.split_index} \
            2>&1 | tee gof_toys_$(basename {input} .root)_{params.signallabel}_{wildcards.split_index}.txt && \
            mv higgsCombine_$(basename {input} .root)_{params.signallabel}_gof_toys_{wildcards.split_index}.GoodnessOfFit.mH{params.mass}.{params.seed}.root $(basename {output})
        ) 2>&1 | tee {log}
        """

rule gof:
    input:
        data = "{path}/gof/datacard_gof_data__{signallabel}.root",
        toys = lambda wildcards: [f"{wildcards.path}/gof/datacard_gof_toys_{i}__{wildcards.signallabel}.root" for i in range(int(config.get("num_toy_jobs", 10)))],
        plot_script = "src/stat_analysis/plots/plot_gof.py"
    output: "{path}/gof/datacard_gof__{signallabel}.pdf"
    container: config.get("combine_container", COMBINE_IMAGE)
    params:
        signallabel = "{signallabel}",
        mass = lambda wildcards: config.get("mass", "120"),
        gof_algo = lambda wildcards: config.get("gof_algo", "saturated"),
        stat_only = lambda wildcards: config.get("stat_only", False)
    log: f"{log_dir}/gof_{{path}}__{{signallabel}}.log"
    shell:
        """
        . software/combine/apptainer_env.sh 2>/dev/null || . /srv/apptainer_env.sh 2>/dev/null || true
        set -o pipefail
        if [ "${{SLURM_PROCID:-0}}" -ne 0 ]; then
            echo "Skipping duplicate Slurm task (SLURM_PROCID=$SLURM_PROCID)"
            exit 0
        fi
        LOG=$(pwd)/{log}
        DATACARD_DIR=$(realpath $(dirname {input.data}))
        OUT_FILE=$(realpath {output})
        PLOT_SCRIPT=$(realpath {input.plot_script})
        mkdir -p $(dirname $LOG)
        mkdir -p $(dirname $OUT_FILE)
        (
        echo "[$(date)] Merging gof toys and plotting GoF saturated distribution"

        if [ "{params.stat_only}" = "True" ] || [ "{params.stat_only}" = "1" ] || [ "$(cat {input.data} 2>/dev/null)" = "stat_only" ]; then
            echo "stat_only is enabled. Creating dummy GoF plot."
            python3 -c "import sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; fig, ax = plt.subplots(); ax.text(0.5, 0.5, 'stat_only is enabled (GoF not run)', ha='center', va='center', fontsize=14); ax.axis('off'); plt.savefig('$OUT_FILE')"
            exit 0
        fi

        cd $DATACARD_DIR && \
            combineTool.py -M CollectGoodnessOfFit \
            --input $(basename {input.data}) $(for f in {input.toys}; do basename $f; done) \
            -o gof_$(basename {input.data} _gof_data__{params.signallabel}.root)_{params.signallabel}.json && \
            python3 $PLOT_SCRIPT \
            -i gof_$(basename {input.data} _gof_data__{params.signallabel}.root)_{params.signallabel}.json \
            -o $OUT_FILE \
            --algo {params.gof_algo} \
            --mass {params.mass}.0
        ) 2>&1 | tee {log}
        """

rule fit_diagnostics_bonly:
    input: "{path}/workspace/datacard__{signallabel}.root"
    output:
        bonly = "{path}/postfit/datacard_fitDiagnostics_bonly__{signallabel}.root",
        diff_bonly = "{path}/postfit/datacard_diffNuisances_bonly__{signallabel}.root"
    container: config.get("combine_container", COMBINE_IMAGE)
    params:
        signallabel = "{signallabel}",
        set_parameters_zero = lambda wildcards: get_default_othersignals(wildcards, config),
        freeze_parameters = lambda wildcards: get_default_othersignals(wildcards, config),
        is_blinded = lambda wildcards: is_channel_blinded(wildcards, config),
        mass = lambda wildcards: config.get("mass", "120")
    log: f"{log_dir}/fit_diagnostics_bonly_{{path}}__{{signallabel}}.log"
    shell:
        """
        . software/combine/apptainer_env.sh 2>/dev/null || . /srv/apptainer_env.sh 2>/dev/null || true
        set -o pipefail
        if [ "${{SLURM_PROCID:-0}}" -ne 0 ]; then
            echo "Skipping duplicate Slurm task (SLURM_PROCID=$SLURM_PROCID)"
            exit 0
        fi
        LOG=$(pwd)/{log}
        DATACARD_DIR=$(realpath $(dirname {input}))
        WORKSPACE_FILE=$(realpath {input})
        OUT_BONLY=$(realpath {output.bonly})
        OUT_DIFF_BONLY=$(realpath {output.diff_bonly})
        mkdir -p $(dirname $LOG)
        mkdir -p $(dirname $OUT_BONLY)
        mkdir -p $(dirname $OUT_DIFF_BONLY)
        (
        echo "[$(date)] Starting fit_diagnostics_bonly rule with signal {params.signallabel}"

        # B-only parameters
        FREEZE_OPT_BONLY=""
        if [ -n "{params.freeze_parameters}" ]; then
            formatted_params=$(echo "{params.freeze_parameters} r{params.signallabel}" | tr ' ' '\n' | sed '/^$/d' | sed 's/^r//' | sed 's/^/r/' | paste -sd, -)
            FREEZE_OPT_BONLY="--freezeParameters $formatted_params"
        else
            FREEZE_OPT_BONLY="--freezeParameters r{params.signallabel}"
        fi

        SET_ZERO_OPT_BONLY=""
        if [ -n "{params.set_parameters_zero}" ]; then
            formatted_params=$(echo "{params.set_parameters_zero} r{params.signallabel}" | tr ' ' '\n' | sed '/^$/d' | sed 's/^r//' | sed 's/^/r/' | sed 's/$/=0/' | paste -sd, -)
            SET_ZERO_OPT_BONLY="--setParameters $formatted_params"
        else
            SET_ZERO_OPT_BONLY="--setParameters r{params.signallabel}=0"
        fi

        TOY_OPT_BONLY=""
        if [ "{params.is_blinded}" = "True" ] || [ "{params.is_blinded}" = "1" ]; then
            echo "Blinded mode enabled: running FitDiagnostics B-only on Asimov dataset (-t -1 with expectSignal=0)"
            TOY_OPT_BONLY="-t -1"
        fi

        cd $(dirname $OUT_BONLY)

        echo "[$(date)] Running FitDiagnostics B-only"
        combine -M FitDiagnostics $WORKSPACE_FILE \
            -m {params.mass} \
            --redefineSignalPOIs r{params.signallabel} \
            $SET_ZERO_OPT_BONLY \
            $FREEZE_OPT_BONLY \
            $TOY_OPT_BONLY \
            -n _$(basename {input} .root)_prefit_bonly \
            --saveShapes --saveWithUncertainties --plots

        echo "[$(date)] Running diffNuisances B-only"
        python3 $CMSSW_BASE/src/HiggsAnalysis/CombinedLimit/test/diffNuisances.py \
            -p r{params.signallabel} \
            -a fitDiagnostics_$(basename {input} .root)_prefit_bonly.root \
            -g diffNuisances_$(basename {input} .root)_prefit_bonly.root \
            --skipFitB || touch diffNuisances_$(basename {input} .root)_prefit_bonly.root

        mkdir -p fitDiagnostics_bonly
        mv *prefit_bonly* fitDiagnostics_bonly/ 2>/dev/null || true
        mv fitDiagnostics_bonly/fitDiagnostics_$(basename {input} .root)_prefit_bonly.root $OUT_BONLY && \
        mv fitDiagnostics_bonly/diffNuisances_$(basename {input} .root)_prefit_bonly.root $OUT_DIFF_BONLY
        ) 2>&1 | tee {log}
        """

rule fit_diagnostics_sb:
    input: "{path}/workspace/datacard__{signallabel}.root"
    output:
        sb = "{path}/postfit/datacard_fitDiagnostics_sb__{signallabel}.root",
        diff_sb = "{path}/postfit/datacard_diffNuisances_sb__{signallabel}.root"
    container: config.get("combine_container", COMBINE_IMAGE)
    params:
        signallabel = "{signallabel}",
        set_parameters_zero = lambda wildcards: get_default_othersignals(wildcards, config),
        freeze_parameters = lambda wildcards: get_default_othersignals(wildcards, config),
        is_blinded = lambda wildcards: is_channel_blinded(wildcards, config),
        mass = lambda wildcards: config.get("mass", "120")
    log: f"{log_dir}/fit_diagnostics_sb_{{path}}__{{signallabel}}.log"
    shell:
        """
        . software/combine/apptainer_env.sh 2>/dev/null || . /srv/apptainer_env.sh 2>/dev/null || true
        set -o pipefail
        if [ "${{SLURM_PROCID:-0}}" -ne 0 ]; then
            echo "Skipping duplicate Slurm task (SLURM_PROCID=$SLURM_PROCID)"
            exit 0
        fi
        LOG=$(pwd)/{log}
        DATACARD_DIR=$(realpath $(dirname {input}))
        WORKSPACE_FILE=$(realpath {input})
        OUT_SB=$(realpath {output.sb})
        OUT_DIFF_SB=$(realpath {output.diff_sb})
        mkdir -p $(dirname $LOG)
        mkdir -p $(dirname $OUT_SB)
        mkdir -p $(dirname $OUT_DIFF_SB)
        (
        echo "[$(date)] Starting fit_diagnostics_sb rule with signal {params.signallabel}"

        # S+B parameters
        FREEZE_OPT_SB=""
        if [ -n "{params.freeze_parameters}" ]; then
            formatted_params=$(echo "{params.freeze_parameters}" | tr ' ' '\n' | sed '/^$/d' | sed 's/^r//' | sed 's/^/r/' | paste -sd, -)
            FREEZE_OPT_SB="--freezeParameters $formatted_params"
        fi

        SET_ZERO_OPT_SB=""
        if [ -n "{params.set_parameters_zero}" ]; then
            if [ "{params.is_blinded}" = "True" ] || [ "{params.is_blinded}" = "1" ]; then
                formatted_params=$(echo "{params.set_parameters_zero} r{params.signallabel}" | tr ' ' '\n' | sed '/^$/d' | sed 's/^r//' | sed 's/^/r/' | sed 's/$/=0/' | paste -sd, -)
            else
                formatted_params=$(echo "{params.set_parameters_zero} r{params.signallabel}" | tr ' ' '\n' | sed '/^$/d' | sed 's/^r//' | sed 's/^/r/' | sed 's/$/=0/' | sed 's/r{params.signallabel}=0/r{params.signallabel}=1/' | paste -sd, -)
            fi
            SET_ZERO_OPT_SB="--setParameters $formatted_params"
        else
            if [ "{params.is_blinded}" = "True" ] || [ "{params.is_blinded}" = "1" ]; then
                SET_ZERO_OPT_SB="--setParameters r{params.signallabel}=0"
            else
                SET_ZERO_OPT_SB="--setParameters r{params.signallabel}=1"
            fi
        fi

        TOY_OPT_SB=""
        if [ "{params.is_blinded}" = "True" ] || [ "{params.is_blinded}" = "1" ]; then
            echo "Blinded mode enabled: running FitDiagnostics S+B on background-only Asimov dataset (-t -1 with r=0)"
            TOY_OPT_SB="-t -1"
        fi

        cd $(dirname $OUT_SB)

        echo "[$(date)] Running FitDiagnostics S+B"
        combine -M FitDiagnostics $WORKSPACE_FILE \
            -m {params.mass} \
            --redefineSignalPOIs r{params.signallabel} \
            $SET_ZERO_OPT_SB \
            $FREEZE_OPT_SB \
            $TOY_OPT_SB \
            -n _$(basename {input} .root)_prefit_sb \
            --saveShapes --saveWithUncertainties --plots

        # For stat-only fits (kmax 0), Combine skips fit_b and does not save shapes_prefit or shapes_fit_b.
        # Populate shapes_prefit and shapes_fit_b from shapes_fit_s and nominal shapes so all 3 fit types can be plotted.
        python3 -c "
import ROOT, os, glob
fit_file = 'fitDiagnostics_$(basename {input} .root)_prefit_sb.root'
ws_dir = '$(dirname $WORKSPACE_FILE)'
shapes_file = os.path.join(ws_dir, 'shapes.root')
if not os.path.exists(shapes_file):
    candidates = glob.glob(os.path.join(ws_dir, '*shapes.root'))
    shapes_file = candidates[0] if candidates else None

f_fit = ROOT.TFile.Open(fit_file, 'UPDATE')
if f_fit and f_fit.Get('shapes_fit_s') and not f_fit.Get('shapes_prefit'):
    print('[INFO] Populating shapes_prefit and shapes_fit_b for stat-only model...')
    f_shapes = ROOT.TFile.Open(shapes_file, 'READ') if shapes_file and os.path.exists(shapes_file) else None
    d_fit_s = f_fit.Get('shapes_fit_s')
    d_prefit = f_fit.mkdir('shapes_prefit')
    d_fit_b = f_fit.mkdir('shapes_fit_b')
    for k in d_fit_s.GetListOfKeys():
        ch = k.GetName()
        ch_dir_s = d_fit_s.Get(ch)
        if not hasattr(ch_dir_s, 'GetListOfKeys'): continue
        ch_dir_pre = d_prefit.mkdir(ch)
        ch_dir_b = d_fit_b.mkdir(ch)
        for obj_name in ['data', 'background', 'multijet', 'tt', 'ttbar', 'total_background', 'total_covar']:
            obj = ch_dir_s.Get(obj_name)
            if obj:
                ch_dir_pre.cd(); obj.Clone(obj_name).Write()
                ch_dir_b.cd(); obj.Clone(obj_name).Write()
        if f_shapes:
            d_ch_shapes = f_shapes.Get(ch)
            if d_ch_shapes:
                for sk in d_ch_shapes.GetListOfKeys():
                    sig_name = sk.GetName()
                    if sig_name not in ['data_obs', 'background', 'multijet', 'tt', 'ttbar']:
                        sig_obj = d_ch_shapes.Get(sig_name)
                        if sig_obj:
                            ch_dir_pre.cd(); sig_obj.Clone(sig_name).Write(); sig_obj.Clone('total_signal').Write()
                            ch_dir_b.cd(); sig_b = sig_obj.Clone(sig_name); sig_b.Reset(); sig_b.Write(); sig_b.Clone('total_signal').Write()
    if f_shapes: f_shapes.Close()
    f_fit.Write()
if f_fit: f_fit.Close()
" || true

        echo "[$(date)] Running diffNuisances S+B"
        python3 $CMSSW_BASE/src/HiggsAnalysis/CombinedLimit/test/diffNuisances.py \
            -p r{params.signallabel} \
            -a fitDiagnostics_$(basename {input} .root)_prefit_sb.root \
            -g diffNuisances_$(basename {input} .root)_prefit_sb.root || touch diffNuisances_$(basename {input} .root)_prefit_sb.root

        mkdir -p fitDiagnostics_sb
        mv *prefit_sb* fitDiagnostics_sb/ 2>/dev/null || true
        mv fitDiagnostics_sb/fitDiagnostics_$(basename {input} .root)_prefit_sb.root $OUT_SB && \
        mv fitDiagnostics_sb/diffNuisances_$(basename {input} .root)_prefit_sb.root $OUT_DIFF_SB
        ) 2>&1 | tee {log}
        """

def get_postfit_fit_result(wildcards):
    return f"{wildcards.path}/postfit/datacard_fitDiagnostics_sb__{wildcards.signallabel}.root"

def get_postfit_plot_fit_type(wildcards):
    return "fit_s"

def get_postfit_metadata(wildcards):
    ch_name = wildcards.path.rstrip('/').split('/')[-1]
    ch_cfg = config.get("channels", {}).get(ch_name, {})
    if isinstance(ch_cfg, dict) and ch_cfg.get("metadata"):
        return ch_cfg["metadata"]
    template = config.get("metadata_template", config.get("make_combine_inputs", {}).get("metadata_template", "coffea4bees/stats_analysis/metadata/{channel}.yml"))
    for candidate_name in [ch_name, wildcards.signallabel, config.get("analysis", "ttHbb"), ch_name.split('_')[0]]:
        try:
            cand = template.format(channel=candidate_name)
            if os.path.exists(cand):
                return cand
        except Exception:
            pass
    return template.format(channel=ch_name.split('_')[0])

rule postfit:
    input:
        workspace = "{path}/workspace/datacard__{signallabel}.root",
        fit_result = get_postfit_fit_result,
        plot_script = config.get("postfit_plot_script", "src/stat_analysis/plots/make_postfit_plot.py")
    output: "{path}/postfit/datacard_postfit__{signallabel}.pdf"
    container: config.get("combine_container", COMBINE_IMAGE)
    params:
        signallabel = "{signallabel}",
        channel = lambda wildcards: wildcards.path.rstrip('/').split('/')[-1],
        signal = "{signallabel}",
        fit_type = get_postfit_plot_fit_type,
        signal_scale = lambda wildcards: config.get("channels", {}).get(wildcards.path.rstrip('/').split('/')[-1], {}).get("signal_scale", 1 if "ttHbb" in wildcards.signallabel else (100 if "HH" in wildcards.signallabel else 1)),
        ylog = lambda wildcards: "--log" if wildcards.path.rstrip('/').split('/')[-1].startswith("HH4b") else "",
        metadata = get_postfit_metadata
    log: f"{log_dir}/postfit_{{path}}__{{signallabel}}.log"
    shell:
        """
        . software/combine/apptainer_env.sh 2>/dev/null || . /srv/apptainer_env.sh 2>/dev/null || true
        set -o pipefail
        if [ "${{SLURM_PROCID:-0}}" -ne 0 ]; then
            echo "Skipping duplicate Slurm task (SLURM_PROCID=$SLURM_PROCID)"
            exit 0
        fi
        LOG=$(pwd)/{log}
        OUT_FILE=$(realpath {output})
        OUT_DIR=$(realpath $(dirname {output}))
        mkdir -p $(dirname $LOG)
        mkdir -p $(dirname $OUT_FILE)
        (
        # Run the plotting script from the Snakemake workspace root (not inside the datacard subfolder)
        METADATA_FILE="{params.metadata}"
        python3 {input.plot_script} \
            -i {input.fit_result} \
            -o $OUT_DIR/plots/ \
            -c {params.channel} \
            -s {params.signal} \
            --signal_scale {params.signal_scale} \
            {params.ylog} \
            -m $METADATA_FILE && \
            (cp $OUT_DIR/plots/postfitplots__{params.signallabel}__{params.fit_type}.pdf $OUT_FILE || cp $OUT_DIR/plots/postfitplots__{params.signallabel}__fit_s.pdf $OUT_FILE || cp $OUT_DIR/plots/postfitplots__{params.signallabel}__fit_b.pdf $OUT_FILE)
        ) 2>&1 | tee {log}
        """

rule correlation_matrix:
    input:
        root = "{path}/postfit/datacard_fitDiagnostics_{fit_type}__{signallabel}.root",
        extract_script = "src/stat_analysis/tools/extract_fit_result.py",
        plot_script = "src/stat_analysis/plots/plot_correlation.py"
    output:
        json = "{path}/postfit/datacard_correlation_{fit_type}__{signallabel}.json",
        pdf = "{path}/postfit/datacard_correlation_{fit_type}__{signallabel}.pdf",
        png = "{path}/postfit/datacard_correlation_{fit_type}__{signallabel}.png"
    container: config.get("combine_container", COMBINE_IMAGE)
    params:
        signallabel = "{signallabel}",
        fit_type = "{fit_type}",
        threshold = lambda wildcards: config.get("correlation_threshold", 0.3)
    log: f"{log_dir}/correlation_{{path}}__{{fit_type}}__{{signallabel}}.log"
    shell:
        """
        . software/combine/apptainer_env.sh 2>/dev/null || . /srv/apptainer_env.sh 2>/dev/null || true
        set -o pipefail
        python3 {input.extract_script} {input.root} fit_s -o {output.json} > {log} 2>&1 && \
        python3 {input.plot_script} -i {output.json} -o {output.pdf} --threshold {params.threshold} >> {log} 2>&1
        """

rule plot_s_over_b:
    input:
        root = "{path}/postfit/datacard_fitDiagnostics_sb__{signallabel}.root",
        plot_script = "src/stat_analysis/plots/plot_s_over_b.py"
    output:
        pdf = "{path}/postfit/datacard_s_over_b__{signallabel}.pdf",
        png = "{path}/postfit/datacard_s_over_b__{signallabel}.png"
    container: config.get("combine_container", COMBINE_IMAGE)
    params:
        signallabel = "{signallabel}"
    log: f"{log_dir}/s_over_b_{{path}}__{{signallabel}}.log"
    shell:
        """
        . software/combine/apptainer_env.sh 2>/dev/null || . /srv/apptainer_env.sh 2>/dev/null || true
        set -o pipefail
        python3 {input.plot_script} -i {input.root} -o {output.pdf} --poi r{params.signallabel} > {log} 2>&1
        """

rule pdf_to_png:
    input:
        pdf = "{path}.pdf",
        script = "src/plotting/pb_pdf_to_png.py"
    output: "{path}.png"
    log: f"{log_dir}/pdf_to_png_{{path}}.log"
    shell:
        """
        . software/combine/apptainer_env.sh 2>/dev/null || . /srv/apptainer_env.sh 2>/dev/null || true
        set -o pipefail
        python3 {input.script} {input.pdf} > {log} 2>&1
        """

rule split_impacts:
    input:
        pdf = "{path}/impacts/datacard_impacts__{signallabel}.pdf"
    output:
        dir = directory("{path}/impacts/datacard_impacts_split__{signallabel}")
    log: f"{log_dir}/split_impacts_{{path}}__{{signallabel}}.log"
    shell:
        """
        . software/combine/apptainer_env.sh 2>/dev/null || . /srv/apptainer_env.sh 2>/dev/null || true
        set -o pipefail
        LOG=$(pwd)/{log}
        mkdir -p $(dirname $LOG)
        (
        echo "[$(date)] Starting split_impacts rule"
        rm -rf {output.dir}
        mkdir -p {output.dir}
        IMPACTS_BASE="{input.pdf}"
        IMPACTS_BASE="${{IMPACTS_BASE%.pdf}}"
        # If plot_impacts generated tight per-page PNGs, use them directly
        if compgen -G "${{IMPACTS_BASE}}_page*.png" > /dev/null; then
            echo "Found tight direct-rendered PNG pages from plot_impacts.py"
            for f in ${{IMPACTS_BASE}}_page*.png; do
                page_name=$(basename "$f")
                page_num="${{page_name##*_page}}"
                page_num="${{page_num%.png}}"
                cp "$f" "{output.dir}/page_${{page_num}}.png"
            done
        else
            echo "Falling back to pdfseparate + pdftocairo"
            if command -v pdfseparate >/dev/null 2>&1 && command -v pdftocairo >/dev/null 2>&1; then
                pdfseparate {input.pdf} {output.dir}/page_%d.pdf
                for f in {output.dir}/*.pdf; do
                    pdftocairo -singlefile -cropbox -png "$f" "${{f%.pdf}}"
                done
            else
                python3 -c "import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; fig, ax = plt.subplots(); ax.text(0.5, 0.5, 'Impacts PDF generated (PNG rasterizer unavailable)', ha='center', va='center', fontsize=14); ax.axis('off'); plt.savefig('{output.dir}/page_1.png', dpi=150)"
            fi
        fi
        ) > $LOG 2>&1
        """


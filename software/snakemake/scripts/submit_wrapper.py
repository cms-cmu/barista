#!/usr/bin/env python3
import os
import sys
import re
import shutil
import subprocess
import glob
import textwrap
from snakemake.utils import read_job_properties

COMBINE_SNAKEFILE = os.path.join("src", "stat_analysis", "combine.smk")

CONDOR_ELIGIBLE_RULES = {
    "likelihood_scan_snapshot",
    "likelihood_scan_chunk",
    "impacts_initial_fit",
    "impacts_do_fits",
    "gof_data",
    "gof_toys_chunk",
    "fit_diagnostics_bonly",
    "fit_diagnostics_sb",
}


def extract_rule_shell(rule_name, snakefile_path=COMBINE_SNAKEFILE):
    """Extract the `shell:` block for `rule_name` directly from `combine.smk`."""
    if not os.path.exists(snakefile_path):
        raise FileNotFoundError(f"Combine Snakefile not found: {snakefile_path}")
    with open(snakefile_path, "r") as f:
        content = f.read()

    rule_match = re.search(rf"^rule\s+{re.escape(rule_name)}\s*:\s*$", content, re.MULTILINE)
    if not rule_match:
        return None

    # Search only within this rule (up to the next top-level `rule `)
    next_rule = re.search(r"^rule\s+\w+\s*:", content[rule_match.end():], re.MULTILINE)
    rule_body = content[rule_match.end():rule_match.end() + next_rule.start()] if next_rule else content[rule_match.end():]

    shell_match = re.search(r'^\s+shell:\s*\n\s+"""(.*?)^\s+"""', rule_body, re.MULTILINE | re.DOTALL)
    if not shell_match:
        return None
    return textwrap.dedent(shell_match.group(1)).strip("\n")


def get_condor_rules(config):
    """Return the set of rules eligible for HTCondor submission."""
    rules = set(CONDOR_ELIGIBLE_RULES)
    extra = config.get("combine_condor_rules") or os.environ.get("COMBINE_CONDOR_RULES", "")
    if isinstance(extra, str):
        extra = [r.strip() for r in extra.split(",") if r.strip()]
    rules.update(extra or [])
    return rules

def parse_datacard_shapes(datacard_path):
    """
    Parse a datacard text file to find references to shape root files.
    Returns a list of resolved shape root file paths.
    """
    if not os.path.exists(datacard_path):
        return []
    shape_files = set()
    datacard_dir = os.path.dirname(datacard_path)
    with open(datacard_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            # Look for lines starting with "shapes"
            if line.startswith('shapes'):
                tokens = line.split()
                for token in tokens:
                    if token.endswith('.root'):
                        # Resolve path relative to datacard directory
                        full_path = os.path.join(datacard_dir, token)
                        if os.path.exists(full_path):
                            shape_files.add(os.path.normpath(full_path))
                        # Also check if it matches wildcard/is a basename and exists directly
                        elif os.path.exists(token):
                            shape_files.add(os.path.normpath(token))
    return list(shape_files)

def format_template(template, job_properties):
    """
    Interpolates Snakemake job properties into the rule shell command template.
    """
    inputs = job_properties.get("input", [])
    outputs = job_properties.get("output", [])
    params = job_properties.get("params", {})
    wildcards = job_properties.get("wildcards", {})
    log = job_properties.get("log", [""])[0]
    threads = job_properties.get("threads", 1)
    
    # Determine if there are nuisance parameters (for gof and impacts dummy fallback)
    has_nuisances = "1"
    txt_files = []
    if inputs:
        inp_list = inputs if isinstance(inputs, list) else list(inputs.values())
        if inp_list:
            input_dir = os.path.dirname(inp_list[0])
            txt_files = glob.glob(os.path.join(input_dir, "*.txt"))
            
    if not txt_files:
        output_base = get_output_base_dir(job_properties)
        txt_files = glob.glob(os.path.join(output_base, "..", "**", "*.txt"), recursive=True)
        
    if txt_files:
        for txt_file in txt_files:
            try:
                with open(txt_file, "r") as f:
                    content = f.read()
                    if "kmax 0" in content:
                        has_nuisances = "0"
                        break
            except Exception:
                pass

    fmt_dict = {
        "log": log,
        "threads": threads,
        "has_nuisances": has_nuisances,
    }
    
    # Add input mappings
    if isinstance(inputs, list):
        for idx, inp in enumerate(inputs):
            fmt_dict[f"input_{idx}"] = inp
        if len(inputs) == 1:
            fmt_dict["input"] = inputs[0]
        elif len(inputs) > 1:
            fmt_dict["input"] = " ".join(inputs) # Join all inputs with space
    elif isinstance(inputs, dict):
        for key, val in inputs.items():
            if isinstance(val, (list, tuple)):
                fmt_dict[f"input.{key}"] = " ".join(val)
            else:
                fmt_dict[f"input.{key}"] = val
            
    # Add output mappings
    if isinstance(outputs, list):
        for idx, out in enumerate(outputs):
            fmt_dict[f"output_{idx}"] = out
        if len(outputs) == 1:
            fmt_dict["output"] = outputs[0]
        elif len(outputs) > 1:
            fmt_dict["output"] = outputs[0] # Default fallback
    elif isinstance(outputs, dict):
        for key, val in outputs.items():
            fmt_dict[f"output.{key}"] = val
            
    # Add wildcards mappings
    for key, val in wildcards.items():
        fmt_dict[f"wildcards.{key}"] = val
        
    # Add params mappings
    for key, val in params.items():
        if isinstance(val, (list, tuple)):
            fmt_dict[f"params.{key}"] = " ".join(map(str, val))
        else:
            fmt_dict[f"params.{key}"] = val
        
    # Specific rule parameter overrides for Snakemake dict-like access
    rule = job_properties["rule"]
    if rule == "likelihood_grid_scan":
        fmt_dict["input.workspace"] = inputs[0]
        fmt_dict["input.init_fit"] = inputs[1]
    elif rule == "gof_collect":
        fmt_dict["input.workspace"] = inputs[0]
        fmt_dict["input.data_root"] = inputs[1]
        fmt_dict["input.toy_roots"] = " ".join(inputs[2:])
    elif rule == "gof":
        fmt_dict["input.data"] = inputs[0]
        fmt_dict["input.toys"] = " ".join(inputs[1:])
    elif rule == "postfit":
        fmt_dict["input.workspace"] = inputs[0]
        fmt_dict["input.fit_result"] = inputs[1]
    elif rule == "impacts_do_fits":
        fmt_dict["input.workspace"] = inputs[0]
        fmt_dict["input.init_fit"] = inputs[1]
    elif rule == "impacts_collect":
        fmt_dict["input.workspace"] = inputs[0]
        fmt_dict["input.fits_done"] = inputs[1]
        
    if rule == "limits":
        fmt_dict["output.txt"] = outputs[0]
        fmt_dict["output.json"] = outputs[1]
    elif rule == "impacts_do_fits":
        fmt_dict["output.fits_dir"] = outputs[0]
    elif rule == "fit_diagnostics_bonly":
        fmt_dict["output.bonly"] = outputs[0]
        fmt_dict["output.diff_bonly"] = outputs[1]
    elif rule == "fit_diagnostics_sb":
        fmt_dict["output.sb"] = outputs[0]
        fmt_dict["output.diff_sb"] = outputs[1]

        
    # Formatting using regex to handle dotted keys (e.g. {input.workspace})
    def replace_match(match):
        key = match.group(1)
        return str(fmt_dict.get(key, match.group(0)))
        
    pattern = re.compile(r'(?<!{){([^{}]+)}(?!})')
    
    cmd = template
    for _ in range(3):
        cmd = pattern.sub(replace_match, cmd)

    # Unescape Snakemake double-braces (e.g. ${{SLURM_PROCID:-0}}, awk '{{print $2}}')
    return cmd.replace("{{", "{").replace("}}", "}")

def get_output_base_dir(job_properties):
    """
    Dynamically extract the base output directory (e.g. output/v4_systematics_test/HH4b)
    from log or output paths in job_properties.
    """
    log = job_properties.get("log", [""])[0]
    if log:
        parts = log.split("/")
        if "logs" in parts:
            idx = parts.index("logs")
            return "/".join(parts[:idx])
            
    outputs = job_properties.get("output", [])
    for out in outputs:
        # Check if the output has subdirectories like limits, workspace, gof, etc.
        parts = out.split("/")
        for subd in ["workspace", "limits", "significance", "likelihood_scan", "gof", "impacts", "postfit"]:
            if subd in parts:
                idx = parts.index(subd)
                return "/".join(parts[:idx])
    return "output"

def main():
    jobscript = sys.argv[-1]
    job_properties = read_job_properties(jobscript)
    

    rule = job_properties.get("rule", "unknown")
    jobid = job_properties.get("jobid", 0)

    # Determine if this rule should run on HTCondor or locally
    config = job_properties.get("config", {})
    default_condor = shutil.which("condor_submit") is not None
    run_on_condor_val = config.get("run_on_condor", default_condor)
    run_on_condor = str(run_on_condor_val).lower() in ("true", "1", "yes")

    condor_rules = get_condor_rules(config)

    if not (run_on_condor and rule in condor_rules):
        print(f"[submit_wrapper] Running rule '{rule}' locally on login node (run_on_condor={run_on_condor})...", file=sys.stderr)
        try:
            result = subprocess.run(["/bin/bash", jobscript], stdout=sys.stderr)
            print(f"local_job_{rule}_{jobid}")
            sys.exit(result.returncode)
        except Exception as e:
            print(f"[submit_wrapper] Local execution of rule '{rule}' failed: {e}", file=sys.stderr)
            sys.exit(1)
    
    # Track inputs/outputs
    raw_inputs = job_properties.get("input", [])
    inputs = list(raw_inputs.values()) if isinstance(raw_inputs, dict) else list(raw_inputs)
    raw_outputs = job_properties.get("output", [])
    outputs = list(raw_outputs.values()) if isinstance(raw_outputs, dict) else list(raw_outputs)
    log = job_properties.get("log", [""])[0]
    
    # Route Condor logs to output log directory dynamically
    output_base_dir = get_output_base_dir(job_properties)
    if log:
        log_dir = os.path.join(os.path.dirname(log), "condor")
    else:
        log_dir = os.path.join(output_base_dir, "logs", "condor")
        
    # Create necessary directories
    os.makedirs(log_dir, exist_ok=True)
    job_dir = os.path.join(output_base_dir, "condor_jobs")
    os.makedirs(job_dir, exist_ok=True)
    
    if log:
        outputs.append(log)
    params = job_properties.get("params", {})
    threads = job_properties.get("threads", 1)
    resources = job_properties.get("resources", {})
    
    # We do NOT need to transfer the Snakemake jobscript since we run raw command directly!
    transfer_inputs = []
    
    # For relative directory mapping on worker node
    input_rel_paths = []
    output_rel_paths = []
    
    # 1. Process inputs
    for inp in inputs:
        inp_norm = os.path.normpath(inp)
        if os.path.exists(inp_norm):
            transfer_inputs.append(os.path.realpath(inp_norm))
            input_rel_paths.append(inp_norm)
            
            # Special case: if this is the workspace rule, we parse the datacard for shapes
            if rule == "workspace" and inp_norm.endswith(".txt"):
                shapes = parse_datacard_shapes(inp_norm)
                for shape in shapes:
                    real_shape = os.path.realpath(shape)
                    if real_shape not in transfer_inputs:
                        transfer_inputs.append(real_shape)
                        input_rel_paths.append(shape)

    # 2. Process auxiliary workspace files needed by Combine rules on worker nodes
    if rule in ("impacts_initial_fit", "gof_toys_chunk", "fit_diagnostics_sb") and inputs:
        workspace_dir = os.path.dirname(os.path.normpath(inputs[0]))
        extra_patterns = ["*.txt"]
        if rule == "fit_diagnostics_sb":
            extra_patterns.append("shapes*.root")
        for pat in extra_patterns:
            for extra in sorted(glob.glob(os.path.join(workspace_dir, pat))):
                extra_norm = os.path.normpath(extra)
                real_extra = os.path.realpath(extra_norm)
                if real_extra not in transfer_inputs:
                    transfer_inputs.append(real_extra)
                    input_rel_paths.append(extra_norm)

    # Make transfer inputs unique while preserving order
    seen = set()
    transfer_inputs = [x for x in transfer_inputs if not (x in seen or seen.add(x))]
    
    # 4. Process outputs
    for out in outputs:
        out_norm = os.path.normpath(out)
        output_rel_paths.append(out_norm)
        
    output_transfers = list(output_rel_paths)

    # Directories to create on execute node
    execute_dirs = set()
    for rel_path in input_rel_paths + output_rel_paths:
        dirname = os.path.dirname(rel_path)
        if dirname:
            execute_dirs.add(dirname)
            
    # Sorted by depth so parents are created first
    execute_dirs = sorted(list(execute_dirs), key=len)
    
    # Unique names for the wrapper script and JDL
    wrapper_path = os.path.join(job_dir, f"job_{rule}_{jobid}.sh")
    jdl_path = os.path.join(job_dir, f"job_{rule}_{jobid}.jdl")
    
    # Extract and format the rule shell command directly from src/stat_analysis/combine.smk
    rule_template = extract_rule_shell(rule)
    if not rule_template:
        print(f"Error: No shell block found for rule {rule} in {COMBINE_SNAKEFILE}", file=sys.stderr)
        sys.exit(1)
        
    rule_command = format_template(rule_template, job_properties)
    
    # Write wrapper script
    with open(wrapper_path, "w") as f:
        f.write("#!/bin/bash\n")
        f.write("set -eo pipefail\n")
        f.write("echo '=================== HOST INFO =================== '\n")
        f.write("uname -a\n")
        f.write("pwd\n")
        f.write("ls -la\n")
        f.write("echo '================================================= '\n\n")
        
        # Set up CMSSW environment inside container on worker node
        f.write("# Set up CMSSW environment\n")
        f.write("if [ -f /cvmfs/cms.cern.ch/cmsset_default.sh ]; then\n")
        f.write("    echo '[$(date)] Sourcing CMSSW environment...'\n")
        f.write("    source /cvmfs/cms.cern.ch/cmsset_default.sh\n")
        f.write("    cd /home/cmsusr/CMSSW_14_1_0_pre4/\n")
        f.write("    eval $(scramv1 runtime -sh)\n")
        f.write("    cd - > /dev/null\n")
        f.write("fi\n\n")
        
        # Create directories
        if execute_dirs:
            f.write("# Recreate directories\n")
            for d in execute_dirs:
                f.write(f"mkdir -p {d}\n")
            f.write("\n")
            
        # Move transferred inputs to their relative directories
        if input_rel_paths:
            f.write("# Move transferred input files to relative paths\n")
            for path in input_rel_paths:
                basename = os.path.basename(path)
                f.write(f"if [ -f {basename} ]; then\n")
                f.write(f"    mv {basename} {path}\n")
                f.write(f"fi\n")
            f.write("\n")
            
        # Execute the raw rule command
        f.write("# Run the actual rule command\n")
        f.write(rule_command)
        f.write("\n")
        
    os.chmod(wrapper_path, 0o755)
    
    # Write JDL file
    memory = resources.get("mem_mb", 4000)
    transfer_inputs_str = ", ".join(transfer_inputs)
    transfer_outputs_str = ", ".join(output_transfers)
    
    jdl_content = f"""universe = vanilla
executable = {wrapper_path}
arguments = 
should_transfer_files = YES
when_to_transfer_output = ON_EXIT
preserve_relative_paths = True
"""
    if transfer_inputs:
        jdl_content += f"transfer_input_files = {transfer_inputs_str}\n"
        
    if output_transfers:
        jdl_content += f"transfer_output_files = {transfer_outputs_str}\n"
        
    jdl_content += f"""output = {log_dir}/job_{rule}_{jobid}_$(Cluster).out
error = {log_dir}/job_{rule}_{jobid}_$(Cluster).err
log = {log_dir}/job_{rule}_{jobid}_$(Cluster).log
request_cpus = {threads}
request_memory = {memory}
requirements = TARGET.HasSingularity
+HasSingularity = True
+SingularityImage = "/cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/cms-analysis/general/combine-container:CMSSW_14_1_0_pre4-combine_v10.6.0-harvester_v3.1.0"
queue
"""
    with open(jdl_path, "w") as f:
        f.write(jdl_content)
        
    # Submit job to HTCondor
    try:
        cmd = f"condor_submit {jdl_path}"
        result = subprocess.run(cmd, shell=True, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        stdout_str = result.stdout.decode()
        
        # Parse cluster ID from output
        m = re.search(r"submitted to cluster (\d+)\.", stdout_str)
        if m:
            cluster_id = m.group(1)
            # Print the cluster ID to stdout
            print(cluster_id)
            print(f"Submitted rule {rule} job {jobid} to HTCondor, Cluster ID: {cluster_id}", file=sys.stderr)
        else:
            print(f"Error parsing cluster ID from condor_submit output: {stdout_str}", file=sys.stderr)
            sys.exit(1)
    except subprocess.CalledProcessError as e:
        print(f"condor_submit failed with exit code {e.returncode}", file=sys.stderr)
        print(f"stdout: {e.stdout.decode()}", file=sys.stderr)
        print(f"stderr: {e.stderr.decode()}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()

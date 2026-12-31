#!/usr/bin/env bash
# roast declustered_run3_library_16x_an249_20261230_3370326-2283e1b step DeClustered -- generated 2026-12-31 00:10:10
# Everything lives in main() so bash parses the whole file before executing: a later
# regeneration of this script cannot derail a run that is already in progress.
main() {
cd "$HOME/nobackup/HH4b/prod/declustered_run3_library_16x_an249_20261230_3370326-2283e1b/barista" || exit 97


LOG=logs/DeClustered.log
EXIT=logs/DeClustered.exit
rm -f "$EXIT"
echo "=== roast declustered_run3_library_16x_an249_20261230_3370326-2283e1b step DeClustered start $(date) on $(hostname) ===" | tee -a "$LOG"
echo "=== barista $(git rev-parse --short HEAD) coffea4bees $(cd coffea4bees && git rev-parse --short HEAD) ===" | tee -a "$LOG"
# Grid proxy: run_container binds ./proxy/x509_proxy into the container; seed it from the
# user's standard proxy (voms-proxy-init writes /tmp/x509up_u<uid>) or the shared copy
# `roast proxy` leaves in ~/.roast (LPC /tmp is node-local), whichever is newer than the
# checkout's. run_container `touch`es a missing proxy, so an empty file counts as none.
mkdir -p proxy
for _p in "${X509_USER_PROXY:-}" "$HOME/.roast/x509_proxy" "$HOME/nobackup/HH4b/Run3/barista/proxy/x509_proxy" "/tmp/x509up_u$(id -u)"; do
    if [ -n "$_p" ] && [ -s "$_p" ] && voms-proxy-info -exists -valid 0:05 -file "$_p" >/dev/null 2>&1; then
        cp -f "$_p" proxy/x509_proxy && echo "=== proxy copied from $_p ===" | tee -a "$LOG"
        break
    fi
done
[ -s proxy/x509_proxy ] && export X509_USER_PROXY="${PWD}/proxy/x509_proxy"
if [ -s proxy/kubeconfig ]; then
    export KUBECONFIG="${PWD}/proxy/kubeconfig"
elif [ -s "$HOME/.kube/config" ]; then
    export KUBECONFIG="$HOME/.kube/config"
fi
command -v voms-proxy-info >/dev/null && voms-proxy-info --file proxy/x509_proxy --timeleft 2>/dev/null | sed 's/^/=== proxy seconds left: /' | tee -a "$LOG"
./run_container snakemake -s coffea4bees/workflows/Snakefile_DeClustered.smk all_D1 all_D3 all_D4 all_D6 D5_plots D5_cutflow_page D5_seed_study --configfile roasts/declustered_run3_library_16x_an249_20261230_3370326-2283e1b/config.yml --cores 8 --printshellcmds --config roast_id=declustered_run3_library_16x_an249_20261230_3370326-2283e1b eos_prod=root://cmseos.fnal.gov//store/user/jda102/HH4b_prod web_prod=root://eosuser.cern.ch//eos/user/j/johnda/www/HH4b/prod --unlock || true
# 1. Capture visual rulegraph before execution
echo "=== generating rulegraph SVG ===" | tee -a "$LOG"
./run_container snakemake --rulegraph -s coffea4bees/workflows/Snakefile_DeClustered.smk all_D1 all_D3 all_D4 all_D6 D5_plots D5_cutflow_page D5_seed_study --configfile roasts/declustered_run3_library_16x_an249_20261230_3370326-2283e1b/config.yml --config roast_id=declustered_run3_library_16x_an249_20261230_3370326-2283e1b eos_prod=root://cmseos.fnal.gov//store/user/jda102/HH4b_prod web_prod=root://eosuser.cern.ch//eos/user/j/johnda/www/HH4b/prod 2>/dev/null | sed -n '/^digraph /,$p' | dot -Tsvg > "logs/DeClustered_rulegraph.svg" 2>/dev/null || true
# 2. Run workflow
./run_container snakemake -s coffea4bees/workflows/Snakefile_DeClustered.smk all_D1 all_D3 all_D4 all_D6 D5_plots D5_cutflow_page D5_seed_study --configfile roasts/declustered_run3_library_16x_an249_20261230_3370326-2283e1b/config.yml --cores 8 --printshellcmds --config roast_id=declustered_run3_library_16x_an249_20261230_3370326-2283e1b eos_prod=root://cmseos.fnal.gov//store/user/jda102/HH4b_prod web_prod=root://eosuser.cern.ch//eos/user/j/johnda/www/HH4b/prod --rerun-incomplete 2>&1 | tee -a "$LOG"
RC=${PIPESTATUS[0]}
echo "=== roast declustered_run3_library_16x_an249_20261230_3370326-2283e1b step DeClustered exit $RC $(date) ===" | tee -a "$LOG"
echo "$RC" > "$EXIT"
if [ "$RC" = "0" ]; then
    # 3. Capture snakemake execution summary on success
    echo "=== generating snakemake execution summary ===" | tee -a "$LOG"
    ./run_container snakemake --summary -s coffea4bees/workflows/Snakefile_DeClustered.smk all_D1 all_D3 all_D4 all_D6 D5_plots D5_cutflow_page D5_seed_study --configfile roasts/declustered_run3_library_16x_an249_20261230_3370326-2283e1b/config.yml --config roast_id=declustered_run3_library_16x_an249_20261230_3370326-2283e1b eos_prod=root://cmseos.fnal.gov//store/user/jda102/HH4b_prod web_prod=root://eosuser.cern.ch//eos/user/j/johnda/www/HH4b/prod > "logs/DeClustered_summary.txt" 2>/dev/null || true
fi
if [ "$RC" != "0" ]; then
    echo "step DeClustered FAILED (rc=$RC). Shell kept open for inspection; exit to close."
    exec bash
fi
sleep 5
}
main "$@"

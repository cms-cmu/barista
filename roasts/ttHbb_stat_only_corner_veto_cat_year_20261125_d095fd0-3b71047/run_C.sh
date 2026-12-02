#!/usr/bin/env bash
# roast ttHbb_stat_only_corner_veto_cat_year_20261125_d095fd0-3b71047 step C -- generated 2026-11-26 09:37:03
# Everything lives in main() so bash parses the whole file before executing: a later
# regeneration of this script cannot derail a run that is already in progress.
main() {
cd /home/export/tgomezes/workingArea/roast_prod/ttHbb_stat_only_corner_veto_cat_year_20261125_d095fd0-3b71047/barista || exit 97

LOG=logs/C.log
EXIT=logs/C.exit
rm -f "$EXIT"
echo "=== roast ttHbb_stat_only_corner_veto_cat_year_20261125_d095fd0-3b71047 step C start $(date) on $(hostname) ===" | tee -a "$LOG"
echo "=== barista $(git rev-parse --short HEAD) coffea4bees $(cd coffea4bees && git rev-parse --short HEAD) ===" | tee -a "$LOG"
# Grid proxy: run_container binds ./proxy/x509_proxy into the container; seed it from the
# user's standard proxy (voms-proxy-init writes /tmp/x509up_u<uid>) or the shared copy
# `roast proxy` leaves in ~/.roast (LPC /tmp is node-local), whichever is newer than the
# checkout's. run_container `touch`es a missing proxy, so an empty file counts as none.
mkdir -p proxy
for _p in "${X509_USER_PROXY:-}" "$HOME/.roast/x509_proxy" /home/export/tgomezes/workingArea/ref/barista/proxy/x509_proxy "/tmp/x509up_u$(id -u)"; do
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
./run_container snakemake -s coffea4bees/workflows/Snakefile_PhaseC.smk --configfile roasts/ttHbb_stat_only_corner_veto_cat_year_20261125_d095fd0-3b71047/config.yml --cores 4 --jobs 4 --printshellcmds --config roast_id=ttHbb_stat_only_corner_veto_cat_year_20261125_d095fd0-3b71047 eos_prod=root://cmseos.fnal.gov//store/user/algomez/ttHbb_prod web_prod=root://eosuser.cern.ch//eos/user/a/algomez/www/ttHbb/prod --unlock || true
# 1. Capture visual rulegraph before execution
echo "=== generating rulegraph SVG ===" | tee -a "$LOG"
./run_container snakemake --rulegraph -s coffea4bees/workflows/Snakefile_PhaseC.smk --configfile roasts/ttHbb_stat_only_corner_veto_cat_year_20261125_d095fd0-3b71047/config.yml --config roast_id=ttHbb_stat_only_corner_veto_cat_year_20261125_d095fd0-3b71047 eos_prod=root://cmseos.fnal.gov//store/user/algomez/ttHbb_prod web_prod=root://eosuser.cern.ch//eos/user/a/algomez/www/ttHbb/prod 2>/dev/null | sed -n '/^digraph /,$p' | dot -Tsvg > "logs/C_rulegraph.svg" 2>/dev/null || true
# 2. Run workflow
./run_container snakemake -s coffea4bees/workflows/Snakefile_PhaseC.smk --configfile roasts/ttHbb_stat_only_corner_veto_cat_year_20261125_d095fd0-3b71047/config.yml --cores 4 --jobs 4 --printshellcmds --config roast_id=ttHbb_stat_only_corner_veto_cat_year_20261125_d095fd0-3b71047 eos_prod=root://cmseos.fnal.gov//store/user/algomez/ttHbb_prod web_prod=root://eosuser.cern.ch//eos/user/a/algomez/www/ttHbb/prod --rerun-incomplete 2>&1 | tee -a "$LOG"
RC=${PIPESTATUS[0]}
echo "=== roast ttHbb_stat_only_corner_veto_cat_year_20261125_d095fd0-3b71047 step C exit $RC $(date) ===" | tee -a "$LOG"
echo "$RC" > "$EXIT"
if [ "$RC" = "0" ]; then
    # 3. Capture snakemake execution summary on success
    echo "=== generating snakemake execution summary ===" | tee -a "$LOG"
    ./run_container snakemake --summary -s coffea4bees/workflows/Snakefile_PhaseC.smk --configfile roasts/ttHbb_stat_only_corner_veto_cat_year_20261125_d095fd0-3b71047/config.yml --config roast_id=ttHbb_stat_only_corner_veto_cat_year_20261125_d095fd0-3b71047 eos_prod=root://cmseos.fnal.gov//store/user/algomez/ttHbb_prod web_prod=root://eosuser.cern.ch//eos/user/a/algomez/www/ttHbb/prod > "logs/C_summary.txt" 2>/dev/null || true
fi
if [ "$RC" != "0" ]; then
    echo "step C FAILED (rc=$RC). Shell kept open for inspection; exit to close."
    exec bash
fi
sleep 5
}
main "$@"

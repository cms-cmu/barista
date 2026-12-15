#!/usr/bin/env bash
# roast ttHbb_stat_only_Run3_2022_2023_btagFixedWP_20261210_5363ab0-95d163d step D -- generated 2026-12-11 15:26:31
# Everything lives in main() so bash parses the whole file before executing: a later
# regeneration of this script cannot derail a run that is already in progress.
main() {
cd /afs/cern.ch/work/m/mmarcheg/ttHbb/prod/ttHbb_stat_only_Run3_2022_2023_btagFixedWP_20261210_5363ab0-95d163d/barista || exit 97

export BARISTA_LXPLUS_SITE="/afs/cern.ch/user/m/mmarcheg/.barista/lxplus_site"; export PIXI_CACHE_DIR="/tmp/$USER/pixi_cache"; mkdir -p "$PIXI_CACHE_DIR" 2>/dev/null || true; export XDG_CACHE_HOME="/tmp/$USER/xdg_cache"; mkdir -p "$XDG_CACHE_HOME" 2>/dev/null || true
LOG=logs/D.log
EXIT=logs/D.exit
rm -f "$EXIT"
echo "=== roast ttHbb_stat_only_Run3_2022_2023_btagFixedWP_20261210_5363ab0-95d163d step D start $(date) on $(hostname) ===" | tee -a "$LOG"
echo "=== barista $(git rev-parse --short HEAD) coffea4bees $(cd coffea4bees && git rev-parse --short HEAD) ===" | tee -a "$LOG"
# Grid proxy: run_container binds ./proxy/x509_proxy into the container; seed it from the
# user's standard proxy (voms-proxy-init writes /tmp/x509up_u<uid>) or the shared copy
# `roast proxy` leaves in ~/.roast (LPC /tmp is node-local), whichever is newer than the
# checkout's. run_container `touch`es a missing proxy, so an empty file counts as none.
mkdir -p proxy
for _p in "${X509_USER_PROXY:-}" "$HOME/.roast/x509_proxy" /afs/cern.ch/work/m/mmarcheg/ttHbb/barista/proxy/x509_proxy "/tmp/x509up_u$(id -u)"; do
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

# 1. Capture visual rulegraph before execution
echo "=== generating rulegraph SVG ===" | tee -a "$LOG"
./run_container snakemake --rulegraph -s coffea4bees/workflows/Snakefile_PhaseD.smk --configfile roasts/ttHbb_stat_only_Run3_2022_2023_btagFixedWP_20261210_5363ab0-95d163d/config.yml --config roast_id=ttHbb_stat_only_Run3_2022_2023_btagFixedWP_20261210_5363ab0-95d163d eos_prod=root://eoscms.cern.ch//eos/cms/store/group/phys_higgs/ttHbb/mmarcheg/4b/output web_prod=root://eosuser.cern.ch//eos/user/m/mmarcheg/www/ttHbb/prod 2>/dev/null | sed -n '/^digraph /,$p' | dot -Tsvg > "logs/D_rulegraph.svg" 2>/dev/null || true
# 2. Run workflow
./run_container snakemake -s coffea4bees/workflows/Snakefile_PhaseD.smk --configfile roasts/ttHbb_stat_only_Run3_2022_2023_btagFixedWP_20261210_5363ab0-95d163d/config.yml --cores 16 --jobs 16 --printshellcmds --config roast_id=ttHbb_stat_only_Run3_2022_2023_btagFixedWP_20261210_5363ab0-95d163d eos_prod=root://eoscms.cern.ch//eos/cms/store/group/phys_higgs/ttHbb/mmarcheg/4b/output web_prod=root://eosuser.cern.ch//eos/user/m/mmarcheg/www/ttHbb/prod --set-resources train:mem_mb=48000 train:runtime=1440 evaluate_split:mem_mb=24000 evaluate_split:runtime=1440 --set-threads train=16 evaluate_split=8 --apptainer-args "--nv -B /cvmfs -B /cvmfs/grid.cern.ch/etc/grid-security:/etc/grid-security -B /afs -B /eos --env X509_USER_PROXY=proxy/x509_proxy --env TMPDIR=/tmp --env _CONDOR_SCRATCH_DIR=/tmp" 2>&1 | tee -a "$LOG"
RC=${PIPESTATUS[0]}
echo "=== roast ttHbb_stat_only_Run3_2022_2023_btagFixedWP_20261210_5363ab0-95d163d step D exit $RC $(date) ===" | tee -a "$LOG"
echo "$RC" > "$EXIT"
if [ "$RC" = "0" ]; then
    # 3. Capture snakemake execution summary on success
    echo "=== generating snakemake execution summary ===" | tee -a "$LOG"
    ./run_container snakemake --summary -s coffea4bees/workflows/Snakefile_PhaseD.smk --configfile roasts/ttHbb_stat_only_Run3_2022_2023_btagFixedWP_20261210_5363ab0-95d163d/config.yml --config roast_id=ttHbb_stat_only_Run3_2022_2023_btagFixedWP_20261210_5363ab0-95d163d eos_prod=root://eoscms.cern.ch//eos/cms/store/group/phys_higgs/ttHbb/mmarcheg/4b/output web_prod=root://eosuser.cern.ch//eos/user/m/mmarcheg/www/ttHbb/prod > "logs/D_summary.txt" 2>/dev/null || true
fi
if [ "$RC" != "0" ]; then
    echo "step D FAILED (rc=$RC). Shell kept open for inspection; exit to close."
    exec bash
fi
sleep 5
}
main "$@"

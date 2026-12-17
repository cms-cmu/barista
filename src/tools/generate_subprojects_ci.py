#!/usr/bin/env python3
"""Generate dynamic child pipeline YAMLs for subprojects (coffea4bees & bbreww).

Resolves the target branch for each subproject:
- Uses the current branch ($CI_MERGE_REQUEST_SOURCE_BRANCH_NAME or $CI_COMMIT_REF_NAME)
  if it exists on the remote repository.
- Otherwise falls back to 'master'.

Generates dedicated, decoupled child pipeline YAMLs:
- coffea4bees-ci.yml: runs coffea4bees workflows and tests
- bbreww-ci.yml:      runs bbreww workflows and tests
- subprojects-ci.yml: combines both (for backwards compatibility)

Each child pipeline is self-contained with its own base jobs (voms_proxy, setup, base templates)
and explicit workflow:rules block so it can run independently as a downstream child pipeline.
"""
import os
import subprocess
import sys


def resolve_branch(repo_name, target_branch):
    """Check if target_branch exists in gitlab.cern.ch/cms-cmu/<repo_name>.

    Returns target_branch if found, else 'master'.
    """
    token = os.environ.get("CI_JOB_TOKEN")
    if token:
        remote_url = f"https://gitlab-ci-token:{token}@gitlab.cern.ch/cms-cmu/{repo_name}.git"
    else:
        user = os.environ.get(f"DEPLOY_TOKEN_USERNAME_{repo_name.upper()}")
        pwd = os.environ.get(f"DEPLOY_TOKEN_PASSWORD_{repo_name.upper()}")
        if user and pwd:
            remote_url = f"https://{user}:{pwd}@gitlab.cern.ch/cms-cmu/{repo_name}.git"
        else:
            remote_url = f"ssh://git@gitlab.cern.ch:7999/cms-cmu/{repo_name}.git"

    cmd = ["git", "ls-remote", "--exit-code", "--heads", remote_url, target_branch]
    try:
        res = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
        )
        if res.returncode == 0:
            print(f"[{repo_name}] Branch '{target_branch}' exists. Using ref: '{target_branch}'")
            return target_branch
    except Exception as e:
        print(f"[{repo_name}] Warning: git ls-remote check encountered an issue: {e}")

    print(f"[{repo_name}] Branch '{target_branch}' not found. Falling back to ref: 'master'")
    return "master"


VOMS_PROXY_JOB = """
voms_proxy:
  stage: setup
  needs: []
  image: gitlab-registry.cern.ch/cms-cloud/cmssw-docker/al9-cms:latest
  tags:
    - k8s-cvmfs
  artifacts:
    paths:
      - proxy
  script:
    - mkdir -p ${HOME}/.globus
    - printf "${GRID_USERCERT}" | base64 -d > ${HOME}/.globus/usercert.pem
    - printf "${GRID_USERKEY}" | base64 -d > ${HOME}/.globus/userkey.pem
    - chmod 400 ${HOME}/.globus/userkey.pem
    - printf "${GRID_PASSWORD}" | base64 -d | voms-proxy-init --voms cms --pwstdin
    - voms-proxy-info --all
    - export VOMSPROXY=$(voms-proxy-info -path)
    - mkdir proxy
    - cp ${VOMSPROXY} proxy/x509_proxy
"""

COFFEA4BEES_BASE_DEFINITIONS = """
setup_coffea4bees:
  stage: setup
  image: gitlab-registry.cern.ch/cms-cmu/barista:${ANALYSIS_IMAGE_TAG}
  needs:
    - voms_proxy
  script:
    - COFFEA4BEES_DEFAULT_BRANCH="master"
    - echo "Checking for branch '$COFFEA4BEES_BRANCH' in coffea4bees..."
    - git ls-remote --exit-code --heads https://gitlab-ci-token:${CI_JOB_TOKEN}@gitlab.cern.ch/cms-cmu/coffea4bees.git "$COFFEA4BEES_BRANCH" || COFFEA4BEES_BRANCH="$COFFEA4BEES_DEFAULT_BRANCH"
    - echo "Cloning coffea4bees from branch '$COFFEA4BEES_BRANCH'"
    - git clone --depth=1 --branch $COFFEA4BEES_BRANCH https://${DEPLOY_TOKEN_USERNAME_COFFEA4BEES}:${DEPLOY_TOKEN_PASSWORD_COFFEA4BEES}@gitlab.cern.ch/cms-cmu/coffea4bees.git coffea4bees/
    - ls coffea4bees/
    # Fetch pinned CoReNet package (or CORENET_REF override) into .corenet/
    - |
      RESOLVED_CORENET_REF="${CORENET_REF:-}"
      if [ -z "$RESOLVED_CORENET_REF" ] && [ -f software/corenet_ref.txt ]; then
        RESOLVED_CORENET_REF=$(tr -d '[:space:]' < software/corenet_ref.txt)
      fi
      if [ -n "$RESOLVED_CORENET_REF" ]; then
        echo "Fetching CoReNet at ref $RESOLVED_CORENET_REF"
        mkdir -p ".corenet/${RESOLVED_CORENET_REF}"
        curl -fsSL "https://github.com/cms-cmu/CoReNet/archive/${RESOLVED_CORENET_REF}.tar.gz" \
          | tar -xz --strip-components=1 -C ".corenet/${RESOLVED_CORENET_REF}"
      fi
    # Bootstrap Pixi environment
    - echo "Installing Pixi and dependencies"
    - export PIXI_NO_PATH_UPDATE=1
    - curl -fsSL https://pixi.sh/install.sh | PIXI_HOME=$CI_PROJECT_DIR/.pixi-bin bash
    - export PATH="$CI_PROJECT_DIR/.pixi-bin/bin:$PATH"
    - pixi install
  artifacts:
    paths:
      - coffea4bees/
      - proxy/
      - .corenet/
      - .pixi/
      - .pixi-bin/
    expire_in: 4 hours

.base_analysis_coffea4bees:
  needs:
    - setup_coffea4bees
    - job: build_container
      optional: true
      artifacts: true
  image: ${CI_REGISTRY_IMAGE}:${ANALYSIS_IMAGE_TAG}
  variables:
    CLASSIFIER_WFS: "coffea4bees/classifier/test/config/workflow/CI"
    CLASSIFIER_CONFIG_PATHS: "coffea4bees"
  before_script:
    - echo "Add error handling flags"
    - set -e
    - set -o pipefail
    - export CONTAINER_PYTHON=$(which python)
    - export PATH="$PWD/.pixi-bin/bin:$PATH"
    - |
      if [ -d "$PWD/CoReNet/src/corenet" ]; then
        export PYTHONPATH="$PWD/CoReNet/src:${PYTHONPATH:-}"
      else
        for _cn in "$PWD"/.corenet/*/src; do
          if [ -d "$_cn/corenet" ]; then
            export PYTHONPATH="$_cn:${PYTHONPATH:-}"
            break
          fi
        done
      fi
    - if [ -f ./proxy/x509_proxy ]; then export X509_USER_PROXY="$PWD/proxy/x509_proxy"; echo "Configured X509_USER_PROXY=$X509_USER_PROXY"; fi
    - echo "Checking output directory"
    - ls $CI_PROJECT_PATH/output/ || true
    - echo "Setting analysis framework"
    - pwd && ls -la
  tags:
    - k8s-cvmfs
  retry: 2

.base_combine_coffea4bees:
  image: gitlab-registry.cern.ch/cms-analysis/general/combine-container:CMSSW_11_3_4-combine_v9.1.0-harvester_v2.1.0
  needs:
    - setup_coffea4bees
  before_script:
    - echo "Checking output directory"
    - ls $CI_PROJECT_DIR/output/ || true
    - echo "Setting combine framework"
    - source /cvmfs/cms.cern.ch/cmsset_default.sh
    - cd /home/cmsusr/CMSSW_11_3_4/
    - cmsenv || true
    - cd $CI_PROJECT_DIR/
    - pwd && ls -la
    - ls -la coffea4bees/
  tags:
    - k8s-cvmfs
  retry: 2
"""

BBREWW_BASE_DEFINITIONS = """
setup_bbreww:
  stage: setup
  image: gitlab-registry.cern.ch/cms-cmu/barista:${ANALYSIS_IMAGE_TAG}
  needs:
    - voms_proxy
  script:
    - BBREWW_DEFAULT_BRANCH="master"
    - echo "Checking for branch '$BBREWW_BRANCH' in bbreww..."
    - git ls-remote --exit-code --heads https://gitlab-ci-token:${CI_JOB_TOKEN}@gitlab.cern.ch/cms-cmu/bbreww.git "$BBREWW_BRANCH" || BBREWW_BRANCH="$BBREWW_DEFAULT_BRANCH"
    - echo "Cloning bbreww from branch '$BBREWW_BRANCH'"
    - git clone --depth=1 --branch $BBREWW_BRANCH https://${DEPLOY_TOKEN_USERNAME_BBREWW}:${DEPLOY_TOKEN_PASSWORD_BBREWW}@gitlab.cern.ch/cms-cmu/bbreww.git bbreww/
    - ls bbreww/
    # Bootstrap Pixi environment
    - echo "Installing Pixi and dependencies"
    - export PIXI_NO_PATH_UPDATE=1
    - curl -fsSL https://pixi.sh/install.sh | PIXI_HOME=$CI_PROJECT_DIR/.pixi-bin bash
    - export PATH="$CI_PROJECT_DIR/.pixi-bin/bin:$PATH"
    - pixi install
  artifacts:
    paths:
      - bbreww/
      - proxy/
      - .pixi/
      - .pixi-bin/
    expire_in: 4 hours

.base_analysis_bbreww:
  needs:
    - setup_bbreww
    - job: build_container
      optional: true
      artifacts: true
  image: ${CI_REGISTRY_IMAGE}:${ANALYSIS_IMAGE_TAG}
  variables:
    CLASSIFIER_WFS: "bbreww/classifier/test/config/workflow/CI"
    CLASSIFIER_CONFIG_PATHS: "bbreww"
  before_script:
    - echo "Add error handling flags"
    - set -e
    - set -o pipefail
    - export CONTAINER_PYTHON=$(which python)
    - export PATH="$PWD/.pixi-bin/bin:$PATH"
    - |
      if [ -d "$PWD/CoReNet/src/corenet" ]; then
        export PYTHONPATH="$PWD/CoReNet/src:${PYTHONPATH:-}"
      else
        for _cn in "$PWD"/.corenet/*/src; do
          if [ -d "$_cn/corenet" ]; then
            export PYTHONPATH="$_cn:${PYTHONPATH:-}"
            break
          fi
        done
      fi
    - if [ -f ./proxy/x509_proxy ]; then export X509_USER_PROXY="$PWD/proxy/x509_proxy"; echo "Configured X509_USER_PROXY=$X509_USER_PROXY"; fi
    - echo "Checking output directory"
    - ls $CI_PROJECT_PATH/output/ || true
    - echo "Setting analysis framework"
    - pwd && ls -la
  tags:
    - k8s-cvmfs
  retry: 2
"""


def build_coffea4bees_yaml(target_branch, coffea4bees_ref):
    return f"""# Dynamic Child Pipeline for coffea4bees
# Auto-generated by src/tools/generate_subprojects_ci.py
# Target branch:   {target_branch}
# coffea4bees ref: {coffea4bees_ref}

workflow:
  rules:
    - when: always

variables:
  CONTAINER_HOST: cms-cmu
  RECREATE_CONTAINERS: "false"
  DEFAULT_ANALYSIS_IMAGE_TAG: "latest"
  ANALYSIS_IMAGE_TAG: ${{DEFAULT_ANALYSIS_IMAGE_TAG}}
  GIT_SUBMODULE_STRATEGY: recursive
  GIT_SUBMODULE_DEPTH: 1
  GIT_SUBMODULE_FORCE_HTTPS: "true"
  COFFEA4BEES_BRANCH: '{coffea4bees_ref}'
  DATASET: coffea4bees/metadata/datasets/
  CLASSIFIER_WFS: "coffea4bees/classifier/test/config/workflow/CI"
  CLASSIFIER_CONFIG_PATHS: "coffea4bees"
  MKL_CBWR: "COMPATIBLE"
  ATEN_CPU_CAPABILITY: "avx2"
  OMP_NUM_THREADS: "1"
  MKL_NUM_THREADS: "1"

stages:
  - setup
  - code
  - workflows
  - phaseA
  - phaseB
  - phaseC
  - phaseD
  - phaseF
  - skimmer  # kept until coffea4bees retires stages_skimmer.yml
  - analysis
  - tools
  - extras
  - plot
  - cutflow

include:
  - project: 'cms-cmu/coffea4bees'
    ref: '{coffea4bees_ref}'
    file: 'workflows/gitlab-CI/stages_for_barista.yml'

{VOMS_PROXY_JOB}
{COFFEA4BEES_BASE_DEFINITIONS}
"""


def build_bbreww_yaml(target_branch, bbreww_ref):
    return f"""# Dynamic Child Pipeline for bbreww
# Auto-generated by src/tools/generate_subprojects_ci.py
# Target branch: {target_branch}
# bbreww ref:    {bbreww_ref}

workflow:
  rules:
    - when: always

variables:
  CONTAINER_HOST: cms-cmu
  RECREATE_CONTAINERS: "false"
  DEFAULT_ANALYSIS_IMAGE_TAG: "latest"
  ANALYSIS_IMAGE_TAG: ${{DEFAULT_ANALYSIS_IMAGE_TAG}}
  GIT_SUBMODULE_STRATEGY: recursive
  GIT_SUBMODULE_DEPTH: 1
  GIT_SUBMODULE_FORCE_HTTPS: "true"
  BBREWW_BRANCH: '{bbreww_ref}'
  CLASSIFIER_WFS: "bbreww/classifier/test/config/workflow/CI"
  CLASSIFIER_CONFIG_PATHS: "bbreww"

stages:
  - setup
  - skimmer
  - classifier
  - analysis
  - plot
  - cutflow

include:
  - project: 'cms-cmu/bbreww'
    ref: '{bbreww_ref}'
    file: 'workflows/gitlab-CI/stages_for_barista.yml'

{VOMS_PROXY_JOB}
{BBREWW_BASE_DEFINITIONS}
"""


def build_combined_yaml(target_branch, coffea4bees_ref, bbreww_ref):
    return f"""# Dynamic Child Pipeline for Subprojects
# Auto-generated by src/tools/generate_subprojects_ci.py
# Target branch:   {target_branch}
# coffea4bees ref: {coffea4bees_ref}
# bbreww ref:      {bbreww_ref}

workflow:
  rules:
    - when: always

variables:
  CONTAINER_HOST: cms-cmu
  RECREATE_CONTAINERS: "false"
  DEFAULT_ANALYSIS_IMAGE_TAG: "latest"
  ANALYSIS_IMAGE_TAG: ${{DEFAULT_ANALYSIS_IMAGE_TAG}}
  GIT_SUBMODULE_STRATEGY: recursive
  GIT_SUBMODULE_DEPTH: 1
  GIT_SUBMODULE_FORCE_HTTPS: "true"
  COFFEA4BEES_BRANCH: '{coffea4bees_ref}'
  BBREWW_BRANCH: '{bbreww_ref}'
  DATASET: coffea4bees/metadata/datasets/
  MKL_CBWR: "COMPATIBLE"
  ATEN_CPU_CAPABILITY: "avx2"
  OMP_NUM_THREADS: "1"
  MKL_NUM_THREADS: "1"

stages:
  - setup
  - code
  - workflows
  - phaseA
  - phaseB
  - phaseC
  - phaseD
  - phaseF
  - skimmer
  - analysis
  - tools
  - extras
  - plot
  - cutflow
  - classifier

include:
  - project: 'cms-cmu/coffea4bees'
    ref: '{coffea4bees_ref}'
    file: 'workflows/gitlab-CI/stages_for_barista.yml'
  - project: 'cms-cmu/bbreww'
    ref: '{bbreww_ref}'
    file: 'workflows/gitlab-CI/stages_for_barista.yml'

{VOMS_PROXY_JOB}
{COFFEA4BEES_BASE_DEFINITIONS}
{BBREWW_BASE_DEFINITIONS}
"""


def main():
    target_branch = (
        os.environ.get("CI_MERGE_REQUEST_SOURCE_BRANCH_NAME")
        or os.environ.get("CI_COMMIT_REF_NAME")
        or "master"
    )
    print(f"Resolving subproject branches for target branch: '{target_branch}'")

    coffea4bees_ref = resolve_branch("coffea4bees", target_branch)
    bbreww_ref = resolve_branch("bbreww", target_branch)

    coffea4bees_yaml = build_coffea4bees_yaml(target_branch, coffea4bees_ref)
    bbreww_yaml = build_bbreww_yaml(target_branch, bbreww_ref)
    combined_yaml = build_combined_yaml(target_branch, coffea4bees_ref, bbreww_ref)

    with open("coffea4bees-ci.yml", "w") as f:
        f.write(coffea4bees_yaml)
    print("Generated coffea4bees-ci.yml successfully.")

    with open("bbreww-ci.yml", "w") as f:
        f.write(bbreww_yaml)
    print("Generated bbreww-ci.yml successfully.")

    with open("subprojects-ci.yml", "w") as f:
        f.write(combined_yaml)
    print("Generated subprojects-ci.yml successfully.")

    if len(sys.argv) > 1 and sys.argv[1] not in ("coffea4bees-ci.yml", "bbreww-ci.yml", "subprojects-ci.yml"):
        with open(sys.argv[1], "w") as f:
            f.write(combined_yaml)
        print(f"Generated {sys.argv[1]} successfully.")


if __name__ == "__main__":
    main()

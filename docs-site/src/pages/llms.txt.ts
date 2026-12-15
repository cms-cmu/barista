import type { APIRoute } from 'astro';

export const GET: APIRoute = async () => {
  const content = `# Barista Analysis Framework

> Barista is a base class library and workflow framework for CMS physics analyses at CMU (HH->4b in \`coffea4bees/\`, ttH->bb / bbWW in \`bbreww/\`), built on Coffea, Snakemake, and CMS Combine.

## Start Here (Canonical Agent Rules & Handbook)

- [Repository Agent Rules (AGENTS.md)](/agents/rules/): Canonical rules for all AI agents working in \`barista\`
- [Barista & bbreww Repository Map](/agents/repo-map/): Full directory and module map
- [coffea4bees Repository Map](/agents/coffea4bees-map/): HH4b/ttHbb processors, Snakefiles, and physics locations
- [Tools Catalogue](/agents/tools/): "Need X -> use tool Y" command reference
- [coffea4bees Agent Rules](/agents/coffea4bees-rules/): HH->4b and ttH->bb physics invariants and test commands
- [Full Agent Context (/llms-full.txt)](/llms-full.txt): Consolidated single-file reference

## Core Documentation

- [Home](/)
- [Getting Started: Setup](/getting-started/setup/)
- [Getting Started: First Analysis](/getting-started/first-analysis/)
- [Getting Started: Testing](/getting-started/testing/)
- [Concepts: Architecture](/concepts/architecture/)
- [Concepts: Configuration](/concepts/configuration/)
- [Guides: Running Analysis](/guides/running-analysis/)
- [Guides: Classifier Training](/guides/classifier/)
- [Guides: Snakemake Workflows](/guides/snakemake-workflows/)
- [Production: Using Roast CLI](/prod/using_roast/)
- [Production: Cupping Notes Dashboard](/prod/)
- [API: Roasts JSON](/api/roasts.json)
`;

  return new Response(content, {
    headers: {
      'Content-Type': 'text/plain; charset=utf-8',
      'Cache-Control': 'public, max-age=3600',
    },
  });
};

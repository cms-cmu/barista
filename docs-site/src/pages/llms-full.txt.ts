import type { APIRoute } from 'astro';
import fs from 'node:fs';
import path from 'node:path';

export const GET: APIRoute = async () => {
  const repoRoot = path.resolve('..');
  const readOrEmpty = (relPath: string) => {
    const p = path.join(repoRoot, relPath);
    return fs.existsSync(p) ? fs.readFileSync(p, 'utf-8').trim() : '';
  };

  const parts = [
    '# Barista - Consolidated Agent Context',
    '',
    'This file aggregates the canonical `AGENTS.md` files and `docs/agents/` handbook from `barista` and `coffea4bees`.',
    '',
    '---',
    '',
    readOrEmpty('AGENTS.md'),
    '',
    '---',
    '',
    readOrEmpty('docs/agents/repo-map.md'),
    '',
    '---',
    '',
    readOrEmpty('docs/agents/coffea4bees-map.md'),
    '',
    '---',
    '',
    readOrEmpty('docs/agents/tools.md'),
    '',
    '---',
    '',
    readOrEmpty('coffea4bees/AGENTS.md'),
  ].filter(Boolean);

  return new Response(parts.join('\n'), {
    headers: {
      'Content-Type': 'text/plain; charset=utf-8',
      'Cache-Control': 'public, max-age=3600',
    },
  });
};

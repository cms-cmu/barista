import type { APIRoute } from 'astro';
import fs from 'node:fs';
import path from 'node:path';

export const GET: APIRoute = async () => {
  const candidateDirs = [
    path.resolve('../coffea4bees/roasts'),
    path.resolve('../bbreww/roasts'),
    path.resolve('../roasts'),
  ];
  const roasts = [];
  const seenIds = new Set<string>();

  for (const roastsDir of candidateDirs) {
    if (fs.existsSync(roastsDir)) {
      const entries = fs.readdirSync(roastsDir);
      for (const entry of entries) {
        if (seenIds.has(entry)) continue;
        const manifestPath = path.join(roastsDir, entry, 'roast.json');
        if (fs.existsSync(manifestPath)) {
          try {
            const raw = fs.readFileSync(manifestPath, 'utf-8');
            const data = JSON.parse(raw);
            const roastId = data.id || entry;
            if (seenIds.has(roastId)) continue;
            seenIds.add(roastId);

            roasts.push({
              id: roastId,
              label: data.label || entry,
              analysis: data.analysis || 'Unknown',
              created: data.created || '',
              owner: data.owner || '',
              baristaSha: (data.barista?.sha || '').slice(0, 7),
              coffea4beesSha: (data.coffea4bees?.sha || '').slice(0, 7),
            });
          } catch {
            // ignore corrupted json
          }
        }
      }
    }
  }
  // Sort descending by created date
  roasts.sort((a, b) => b.created.localeCompare(a.created));

  return new Response(JSON.stringify(roasts, null, 2), {
    headers: {
      'Content-Type': 'application/json; charset=utf-8',
      'Cache-Control': 'public, max-age=3600',
    },
  });
};

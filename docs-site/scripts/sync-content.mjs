#!/usr/bin/env node
/**
 * Sync documentation from barista `docs/`, repo READMEs, AGENTS.md, and subprojects
 * into `docs-site/src/content/docs/` (gitignored, generated on prebuild/predev).
 */
import fs from 'node:fs';
import path from 'node:path';
import { execSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SITE_DIR = path.resolve(__dirname, '..');
const REPO_ROOT = path.resolve(SITE_DIR, '..');
const CONTENT_DIR = path.join(SITE_DIR, 'src', 'content', 'docs');
const SITE_PAGES_DIR = path.join(SITE_DIR, 'src', 'site-pages');

const IMAGE_EXTS = new Set(['.png', '.jpg', '.jpeg', '.gif', '.svg', '.webp']);
const SKIP_DIRS = new Set(['.git', 'node_modules', 'archive', 'output', 'roasts', 'docs-site', '.astro', 'dist', '__pycache__', '.claude', '.agents']);
const SKIP_NON_README_MD = new Set(['AGENTS.md', 'CLAUDE.md', 'GEMINI.md', 'REFACTOR_NOTES.md', 'PhaseE_MixedData_Closure.md']);
const SKIP_DOCS_FILES = new Set([
  'mkdocs.yml',
  'requirements.txt',
  'serve.sh',
  'update_mkdocs_nav.sh',
  'sync_readmes.sh',
  'readme.md',
]);

function ensureDir(dir) {
  fs.mkdirSync(dir, { recursive: true });
}

function walkFiles(dir, filterFn = () => true) {
  const results = [];
  if (!fs.existsSync(dir)) return results;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    if (SKIP_DIRS.has(entry.name)) continue;
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      results.push(...walkFiles(full, filterFn));
    } else if (entry.isFile() && filterFn(full, entry.name)) {
      results.push(full);
    }
  }
  return results;
}

function toPosix(p) {
  return p.split(path.sep).join('/');
}

function destPathToSlug(relDest) {
  let s = toPosix(relDest).replace(/\.(md|mdx)$/i, '');
  if (s === 'index') return '';
  if (s.endsWith('/index')) s = s.slice(0, -'/index'.length);
  return s;
}

function titleFromFilename(filePath) {
  const base = path.basename(filePath, path.extname(filePath));
  if (base.toLowerCase() === 'index' || base.toLowerCase() === 'readme') {
    const parent = path.basename(path.dirname(filePath));
    return parent.replace(/[_-]+/g, ' ').replace(/\b\w/g, c => c.toUpperCase());
  }
  return base.replace(/[_-]+/g, ' ').replace(/\b\w/g, c => c.toUpperCase());
}

function injectFrontmatter(content, srcPath, options = {}) {
  const { fixedTitle, forcedSlug } = options;
  const trimmed = content.trimStart();
  const hasFm = trimmed.startsWith('---\n') || trimmed.startsWith('---\r\n');

  if (hasFm) {
    const endIdx = trimmed.indexOf('\n---', 3);
    if (endIdx !== -1) {
      let fmBlock = trimmed.slice(4, endIdx);
      const body = trimmed.slice(endIdx + 4);
      if (forcedSlug && !/^slug:/m.test(fmBlock)) {
        fmBlock += `\nslug: ${JSON.stringify(forcedSlug)}`;
      }
      if (fixedTitle && !/^title:/m.test(fmBlock)) {
        fmBlock += `\ntitle: ${JSON.stringify(fixedTitle)}`;
      }
      return `---\n${fmBlock.trim()}\n---\n${body}`;
    }
  }

  let body = content;
  let title = fixedTitle;
  if (!title) {
    const h1Match = body.match(/^#\s+(.+?)\s*$/m);
    if (h1Match) {
      title = h1Match[1].replace(/`/g, '').trim();
      body = body.replace(/^#\s+.+?\r?\n?/, '');
    } else {
      title = titleFromFilename(srcPath);
    }
  }

  const fmLines = [`title: ${JSON.stringify(title)}`];
  if (forcedSlug) {
    fmLines.push(`slug: ${JSON.stringify(forcedSlug)}`);
  }
  return `---\n${fmLines.join('\n')}\n---\n\n${body.trimStart()}`;
}

// 1. Clean and recreate src/content/docs
fs.rmSync(CONTENT_DIR, { recursive: true, force: true });
ensureDir(CONTENT_DIR);

// 2. Regenerate roast prod docs if roasts/ exists
const roastsDir = path.join(REPO_ROOT, 'roasts');
if (fs.existsSync(roastsDir)) {
  try {
    execSync('python3 src/tools/roast.py index', { cwd: REPO_ROOT, stdio: 'pipe' });
    console.log('[sync] Regenerated docs/prod via src/tools/roast.py index');
  } catch (err) {
    console.warn(`[sync] Warning: roast.py index failed (${err.message}); continuing with existing docs/prod`);
  }
}

// Track all copy operations for link rewriting:
// { srcAbs, srcRepo ('barista'|'coffea4bees'|'bbreww'), srcRepoRel, destRel, slug, isRoast, fixedTitle }
const syncedDocs = [];
const copiedImages = new Set(); // destRel posix

function addSyncDoc(srcAbs, destRel, opts = {}) {
  if (!fs.existsSync(srcAbs)) return;
  let srcRepo = 'barista';
  let srcRepoRel = toPosix(path.relative(REPO_ROOT, srcAbs));
  if (srcRepoRel.startsWith('coffea4bees/')) {
    srcRepo = 'coffea4bees';
    srcRepoRel = srcRepoRel.slice('coffea4bees/'.length);
  } else if (srcRepoRel.startsWith('bbreww/')) {
    srcRepo = 'bbreww';
    srcRepoRel = srcRepoRel.slice('bbreww/'.length);
  }
  const slug = opts.forcedSlug ?? destPathToSlug(destRel);
  syncedDocs.push({
    srcAbs,
    srcRepo,
    srcRepoRel,
    destRel: toPosix(destRel),
    slug,
    isRoast: Boolean(opts.isRoast),
    fixedTitle: opts.fixedTitle,
    forcedSlug: opts.forcedSlug,
  });
}

// 3. Copy ../docs/**
const docsRoot = path.join(REPO_ROOT, 'docs');
if (fs.existsSync(docsRoot)) {
  for (const full of walkFiles(docsRoot)) {
    const rel = toPosix(path.relative(docsRoot, full));
    if (rel.startsWith('stylesheets/')) continue;
    if (SKIP_DOCS_FILES.has(rel)) continue;

    if (rel.startsWith('prod/')) {
      const base = path.basename(rel);
      const stem = base.replace(/\.(md|mdx)$/i, '');
      if (base.startsWith('using_roast')) {
        addSyncDoc(full, rel);
      } else if (fs.existsSync(path.join(roastsDir, stem, 'roast.json'))) {
        addSyncDoc(full, rel, { isRoast: true, forcedSlug: `prod/${stem}` });
      }
      continue;
    }

    const ext = path.extname(full).toLowerCase();
    if (ext === '.md' || ext === '.mdx') {
      addSyncDoc(full, rel);
    } else if (IMAGE_EXTS.has(ext)) {
      const destAbs = path.join(CONTENT_DIR, rel);
      ensureDir(path.dirname(destAbs));
      fs.copyFileSync(full, destAbs);
      copiedImages.add(rel);
    }
  }
}

// Overlay src/site-pages/**
if (fs.existsSync(SITE_PAGES_DIR)) {
  for (const full of walkFiles(SITE_PAGES_DIR)) {
    const rel = toPosix(path.relative(SITE_PAGES_DIR, full));
    const destAbs = path.join(CONTENT_DIR, rel);
    ensureDir(path.dirname(destAbs));
    fs.copyFileSync(full, destAbs);
  }
}

// 4. Copy READMEs and AGENTS.md
function copyReadmeTreeImages(srcDir, destBaseDir) {
  if (!fs.existsSync(srcDir)) return;
  for (const entry of fs.readdirSync(srcDir, { withFileTypes: true })) {
    if (SKIP_DIRS.has(entry.name)) continue;
    const full = path.join(srcDir, entry.name);
    if (entry.isDirectory()) {
      // Do not descend into subdirs that have their own README.md (they get their own page)
      if (fs.existsSync(path.join(full, 'README.md'))) continue;
      copyReadmeTreeImages(full, path.join(destBaseDir, entry.name));
    } else if (entry.isFile() && IMAGE_EXTS.has(path.extname(entry.name).toLowerCase())) {
      const destRel = toPosix(path.join(destBaseDir, entry.name));
      const destAbs = path.join(CONTENT_DIR, destRel);
      ensureDir(path.dirname(destAbs));
      fs.copyFileSync(full, destAbs);
      copiedImages.add(destRel);
    }
  }
}

// Root README.md -> about-repo.md (unless docs/index.md is absent, in which case keep it)
if (fs.existsSync(path.join(REPO_ROOT, 'README.md'))) {
  addSyncDoc(path.join(REPO_ROOT, 'README.md'), 'about-repo.md');
}

// Root AGENTS.md -> agents/rules.md
if (fs.existsSync(path.join(REPO_ROOT, 'AGENTS.md'))) {
  addSyncDoc(path.join(REPO_ROOT, 'AGENTS.md'), 'agents/rules.md', {
    fixedTitle: 'Repository agent rules (AGENTS.md)',
  });
}

// src/README.md -> code/src/index.md, src/<path>/README.md -> code/src/<path>.md,
// and non-README *.md in src/ -> code/src/<path>/<name>.md
const srcDir = path.join(REPO_ROOT, 'src');
if (fs.existsSync(srcDir)) {
  for (const full of walkFiles(srcDir, (_, name) => name.endsWith('.md'))) {
    const base = path.basename(full);
    if (SKIP_NON_README_MD.has(base)) continue;
    const rel = toPosix(path.relative(srcDir, full));
    if (base === 'README.md') {
      if (rel === 'README.md') {
        addSyncDoc(full, 'code/src/index.md');
        copyReadmeTreeImages(path.dirname(full), 'code/src');
      } else {
        const sub = rel.slice(0, -'/README.md'.length);
        addSyncDoc(full, `code/src/${sub}.md`);
        copyReadmeTreeImages(path.dirname(full), path.dirname(`code/src/${sub}.md`));
      }
    } else {
      addSyncDoc(full, `code/src/${rel}`);
    }
  }
}

// software/README.md -> code/software.md
if (fs.existsSync(path.join(REPO_ROOT, 'software', 'README.md'))) {
  addSyncDoc(path.join(REPO_ROOT, 'software', 'README.md'), 'code/software.md');
}

// coffea4bees
const c4bDir = path.join(REPO_ROOT, 'coffea4bees');
if (fs.existsSync(c4bDir)) {
  for (const full of walkFiles(c4bDir, (_, name) => name.endsWith('.md'))) {
    const base = path.basename(full);
    if (SKIP_NON_README_MD.has(base)) continue;
    const rel = toPosix(path.relative(c4bDir, full));
    if (rel.startsWith('docs/')) {
      const name = path.basename(full);
      addSyncDoc(full, `hh4b/${name}`);
    } else if (base === 'README.md') {
      if (rel === 'README.md') {
        addSyncDoc(full, 'hh4b/index.md');
        copyReadmeTreeImages(path.dirname(full), 'hh4b');
      } else {
        const sub = rel.slice(0, -'/README.md'.length);
        addSyncDoc(full, `hh4b/${sub}.md`);
        copyReadmeTreeImages(path.dirname(full), path.dirname(`hh4b/${sub}.md`));
      }
    } else {
      addSyncDoc(full, `hh4b/${rel}`);
    }
  }
  if (fs.existsSync(path.join(c4bDir, 'AGENTS.md'))) {
    addSyncDoc(path.join(c4bDir, 'AGENTS.md'), 'agents/coffea4bees-rules.md', {
      fixedTitle: 'coffea4bees agent rules (AGENTS.md)',
    });
  }
} else {
  console.warn('[sync] Warning: coffea4bees/ not found; skipping HH4b READMEs');
}

// bbreww
const bbwwDir = path.join(REPO_ROOT, 'bbreww');
if (fs.existsSync(bbwwDir)) {
  if (fs.existsSync(path.join(bbwwDir, 'README.md'))) {
    addSyncDoc(path.join(bbwwDir, 'README.md'), 'bbww/index.md');
    copyReadmeTreeImages(bbwwDir, 'bbww');
  }
} else {
  console.warn('[sync] Warning: bbreww/ not found; skipping bbWW README');
}

// Build lookup map: "<repo>:<repoRel>" -> slug
const routeMap = new Map();
for (const doc of syncedDocs) {
  routeMap.set(`${doc.srcRepo}:${doc.srcRepoRel}`, doc.slug);
}

// 5 & 6 & 7. Process content, inject frontmatter, rewrite links, and write files
const unresolvedLinks = [];
const GITLAB_BASE = 'https://gitlab.cern.ch/cms-cmu';

function repoRootFor(repoName) {
  if (repoName === 'coffea4bees') return c4bDir;
  if (repoName === 'bbreww') return bbwwDir;
  return REPO_ROOT;
}

function rewriteLinks(body, doc) {
  // Protect fenced code blocks and inline code from link rewriting
  const codeSpans = [];
  let protectedBody = body.replace(/```[\s\S]*?```|`[^`\n]+`/g, match => {
    const token = `\x00CODE_${codeSpans.length}\x00`;
    codeSpans.push(match);
    return token;
  });

  const srcDirAbs = path.dirname(doc.srcAbs);
  const srcRepoRoot = repoRootFor(doc.srcRepo);

  protectedBody = protectedBody.replace(/(!?)\[([^\]]*)\]\(([^)\s]+)(?:\s+"([^"]*)")?\)/g, (full, bang, label, rawTarget, titleAttr) => {
    if (/^(https?:|mailto:|data:|#)/i.test(rawTarget) || rawTarget.startsWith('/')) {
      return full;
    }

    const hashIdx = rawTarget.indexOf('#');
    const filePart = hashIdx === -1 ? rawTarget : rawTarget.slice(0, hashIdx);
    const anchor = hashIdx === -1 ? '' : rawTarget.slice(hashIdx);
    if (!filePart) return full;

    const resolvedAbs = path.resolve(srcDirAbs, filePart);
    const titleSuffix = titleAttr ? ` "${titleAttr}"` : '';

    // Image handling
    if (bang === '!') {
      const destDirRel = path.posix.dirname(doc.destRel);
      const candidateDestImg = toPosix(path.posix.normalize(path.posix.join(destDirRel === '.' ? '' : destDirRel, filePart)));
      if (copiedImages.has(candidateDestImg)) {
        return full;
      }
      if (fs.existsSync(resolvedAbs)) {
        const relInRepo = toPosix(path.relative(srcRepoRoot, resolvedAbs));
        if (!relInRepo.startsWith('..')) {
          return `![${label}](${GITLAB_BASE}/${doc.srcRepo}/-/raw/master/${relInRepo}${titleSuffix})`;
        }
      }
      // Fallback for stale docs/bbbb/ copies referencing ikappa/readme/
      if (doc.destRel.startsWith('bbbb/') && filePart.startsWith('readme/')) {
        return `![${label}](${GITLAB_BASE}/coffea4bees/-/raw/master/analysis/tools/ikappa/${filePart}${titleSuffix})`;
      }
      unresolvedLinks.push({ page: doc.destRel, target: rawTarget, kind: 'image' });
      return full;
    }

    // Markdown link -> synced route
    // Determine which repo resolvedAbs lives in
    let targetRepo = doc.srcRepo;
    let targetRepoRel = toPosix(path.relative(srcRepoRoot, resolvedAbs));
    if (targetRepoRel.startsWith('..')) {
      // Cross-repo check from REPO_ROOT
      const fromBarista = toPosix(path.relative(REPO_ROOT, resolvedAbs));
      if (fromBarista.startsWith('coffea4bees/')) {
        targetRepo = 'coffea4bees';
        targetRepoRel = fromBarista.slice('coffea4bees/'.length);
      } else if (fromBarista.startsWith('bbreww/')) {
        targetRepo = 'bbreww';
        targetRepoRel = fromBarista.slice('bbreww/'.length);
      } else if (!fromBarista.startsWith('..')) {
        targetRepo = 'barista';
        targetRepoRel = fromBarista;
      }
    }

    const key = `${targetRepo}:${targetRepoRel}`;
    if (routeMap.has(key)) {
      const targetSlug = routeMap.get(key);
      const route = targetSlug ? `/${targetSlug}/` : '/';
      return `[${label}](${route}${anchor}${titleSuffix})`;
    }

    // Non-synced file that exists in repo -> GitLab blob URL
    if (fs.existsSync(resolvedAbs) && !targetRepoRel.startsWith('..')) {
      return `[${label}](${GITLAB_BASE}/${targetRepo}/-/blob/master/${targetRepoRel}${anchor}${titleSuffix})`;
    }
    // Fallback: if doc is in docs/, check relative to REPO_ROOT
    if (doc.srcRepo === 'barista') {
      const fromRootAbs = path.resolve(REPO_ROOT, filePart);
      if (fs.existsSync(fromRootAbs)) {
        const relRoot = toPosix(path.relative(REPO_ROOT, fromRootAbs));
        if (relRoot.startsWith('coffea4bees/')) {
          return `[${label}](${GITLAB_BASE}/coffea4bees/-/blob/master/${relRoot.slice('coffea4bees/'.length)}${anchor}${titleSuffix})`;
        }
        return `[${label}](${GITLAB_BASE}/barista/-/blob/master/${relRoot}${anchor}${titleSuffix})`;
      }
    }

    // Only report broken .md/.mdx or relative file links
    unresolvedLinks.push({ page: doc.destRel, target: rawTarget, kind: 'link' });
    return full;
  });

  return protectedBody.replace(/\x00CODE_(\d+)\x00/g, (_, idx) => codeSpans[Number(idx)]);
}

for (const doc of syncedDocs) {
  const raw = fs.readFileSync(doc.srcAbs, 'utf-8');
  const withFm = injectFrontmatter(raw, doc.srcAbs, {
    fixedTitle: doc.fixedTitle,
    forcedSlug: doc.forcedSlug,
  });
  const rewritten = rewriteLinks(withFm, doc);
  const destAbs = path.join(CONTENT_DIR, doc.destRel);
  ensureDir(path.dirname(destAbs));
  fs.writeFileSync(destAbs, rewritten, 'utf-8');
}

console.log(`[sync] Synced ${syncedDocs.length} markdown pages and ${copiedImages.size} images into src/content/docs/`);
if (unresolvedLinks.length > 0) {
  console.log(`[sync] Unresolved relative links (${unresolvedLinks.length}):`);
  for (const u of unresolvedLinks) {
    console.log(`  - ${u.page}: (${u.kind}) ${u.target}`);
  }
} else {
  console.log('[sync] All relative links resolved cleanly.');
}

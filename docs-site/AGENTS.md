# docs-site Agent Instructions

- `docs-site/src/content/docs/` is **generated and gitignored**. Do NOT edit files inside it.
- Edit source prose in `../docs/` or module `README.md` files (or `src/site-pages/` for custom Astro MDX pages).
- Run `pixi run -e docs docs-build` from the repository root (or `npm run build` in `docs-site/`) to sync content and build the static site.
- Run `pixi run -e docs docs-preview` to preview locally on `http://localhost:4321/`.

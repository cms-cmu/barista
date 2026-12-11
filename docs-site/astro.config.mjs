// @ts-check
import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import remarkMermaid from './scripts/remark-mermaid.mjs';

export default defineConfig({
	site: 'https://barista.docs.cern.ch',
	markdown: {
		remarkPlugins: [remarkMermaid, remarkMath],
		rehypePlugins: [rehypeKatex],
	},
	integrations: [
		starlight({
			title: 'Barista Docs',
			description: 'CMS HH->4b & ttH->bb Physics Analysis Framework at CMU',
			components: {
				Footer: './src/components/MermaidFooter.astro',
			},
			customCss: [
				'katex/dist/katex.min.css',
				'./src/styles/custom.css',
			],
			social: [
				{ icon: 'github', label: 'GitLab', href: 'https://gitlab.cern.ch/cms-cmu/barista' },
			],
			sidebar: [
				{ label: 'Home', slug: 'index' },
				{
					label: 'Getting started',
					items: [{ autogenerate: { directory: 'getting-started' } }],
				},
				{
					label: 'Production (Cupping notes)',
					badge: { text: 'Roasts', variant: 'success' },
					items: [
						{ label: 'Roast Dashboard', slug: 'prod' },
						{ label: 'Using Roast CLI', slug: 'prod/using_roast' },
					],
				},
				{
					label: 'Concepts',
					items: [{ autogenerate: { directory: 'concepts' } }],
				},
				{
					label: 'Guides',
					items: [{ autogenerate: { directory: 'guides' } }],
				},
				{
					label: 'Compute & software',
					items: [{ autogenerate: { directory: 'software' } }],
				},
				{
					label: 'HH4b analysis (coffea4bees)',
					items: [{ autogenerate: { directory: 'hh4b' } }],
				},
				{
					label: 'bbWW',
					items: [{ autogenerate: { directory: 'bbww' } }],
				},
				{
					label: 'Code reference',
					items: [
						{ autogenerate: { directory: 'reference' } },
						{ autogenerate: { directory: 'code' } },
					],
				},
				{
					label: 'For agents',
					badge: { text: 'AGENTS.md', variant: 'tip' },
					items: [{ autogenerate: { directory: 'agents' } }],
				},
			],
		}),
	],
});

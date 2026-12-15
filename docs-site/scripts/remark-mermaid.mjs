/**
 * Remark plugin to convert ```mermaid code fences into <pre class="mermaid">
 * before Starlight's Expressive Code plugin processes code blocks.
 */
function visitCodeNodes(node, fn) {
  if (!node || typeof node !== 'object') return;
  if (Array.isArray(node.children)) {
    for (let i = 0; i < node.children.length; i++) {
      const child = node.children[i];
      if (child.type === 'code' && child.lang === 'mermaid') {
        node.children[i] = fn(child);
      } else {
        visitCodeNodes(child, fn);
      }
    }
  }
}

function escapeHtml(str) {
  return str
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
}

export default function remarkMermaid() {
  return (tree) => {
    visitCodeNodes(tree, (node) => ({
      type: 'html',
      value: `<div class="mermaid-wrapper"><pre class="mermaid">${escapeHtml(node.value)}</pre></div>`,
    }));
  };
}

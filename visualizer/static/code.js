const KW = new Set(['def', 'class', 'return', 'if', 'else', 'elif', 'for', 'in', 'while', 'import', 'from', 'as', 'not', 'and', 'or',
  'None', 'True', 'False', 'raise', 'try', 'except', 'with', 'lambda', 'yield', 'break', 'continue', 'pass', 'is', 'global']);
const esc = (s) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

function highlight(line) {
  const re = /(#.*$)|('(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*")|(\b\d+(?:\.\d+)?(?:e-?\d+)?\b)|(\b[A-Za-z_]\w*\b)/g;
  let out = '', last = 0, m, prev = '';
  while ((m = re.exec(line))) {
    out += esc(line.slice(last, m.index));
    const [tok] = m;
    if (m[1]) out += `<span class="tok-c">${esc(tok)}</span>`;
    else if (m[2]) out += `<span class="tok-s">${esc(tok)}</span>`;
    else if (m[3]) out += `<span class="tok-n">${tok}</span>`;
    else if (KW.has(tok)) out += `<span class="tok-k">${tok}</span>`;
    else if (tok === 'self') out += `<span class="tok-self">${tok}</span>`;
    else if (prev === 'def' || prev === 'class') out += `<span class="tok-f">${tok}</span>`;
    else out += tok;
    if (m[4]) prev = tok;
    last = m.index + tok.length;
  }
  return out + esc(line.slice(last));
}

async function init() {
  const ref = new URLSearchParams(location.search).get('ref') || '';
  const r = await fetch(`/api/code?ref=${encodeURIComponent(ref)}`);
  const c = await r.json();
  if (c.error) { document.getElementById('title').textContent = c.error; return; }
  document.title = c.path.split('/').pop();
  document.getElementById('title').textContent = c.qualname || c.path;
  document.getElementById('path').textContent = `${c.path} · строки ${c.start}–${c.end}`;
  const hl = c.qualname ? [c.start, c.end] : [0, -1];
  document.getElementById('code').innerHTML = c.lines.map((l, i) =>
    `<span class="ln${i + 1 >= hl[0] && i + 1 <= hl[1] ? ' hl' : ''}" id="L${i + 1}"><i>${i + 1}</i>${highlight(l)}</span>`).join('');
  const first = document.getElementById(`L${c.start}`);
  if (first && c.qualname) first.scrollIntoView({ block: 'center' });
}

init();

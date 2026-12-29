/**
 * "Draw others" buttons: replace a tier's sample (partials/tier_sample.html)
 * with a new random one, using names from search-data.json. Loaded on the first
 * click, since it lists every author and work.
 */
(function () {
  // Resolved from this script's own URL, so it works at any depth and base path.
  const root = new URL('../../', document.currentScript.src);
  let index = null;

  function loadIndex() {
    index = index || fetch(new URL('search-data.json', root))
      .then(r => { if (!r.ok) throw new Error(r.status); return r.json(); })
      .then(data => ({
        authors: new Map(data.authors.map(a => [a.pk, a])),
        works: new Map(data.works.map(w => [w.pk, w])),
      }))
      .catch(err => { index = null; throw err; });  // let the next click retry
    return index;
  }

  /** `size` random elements of `pool` (partial Fisher–Yates). */
  function draw(pool, size) {
    const a = pool.slice();
    const n = Math.min(size, a.length);
    for (let i = 0; i < n; i++) {
      const j = i + Math.floor(Math.random() * (a.length - i));
      [a[i], a[j]] = [a[j], a[i]];
    }
    return a.slice(0, n);
  }

  function listItem(mode, item) {
    const li = document.createElement('li');
    const a = li.appendChild(document.createElement('a'));
    a.href = new URL((mode === 'works' ? 'work/' : 'author/') + item.pk + '/', root).href;
    a.textContent = mode === 'works' ? item.title : item.name;
    if (mode === 'works') {
      const by = document.createElement('span');
      by.className = 'muted';
      by.textContent = item.author_name;
      li.append(' ', by);
    }
    return li;
  }

  document.querySelectorAll('.tier-sample').forEach(box => {
    const button = box.querySelector('button');
    if (!button) return;
    const list = box.querySelector('ul');
    const { mode } = box.dataset;
    const size = Number(box.dataset.size);
    const members = box.dataset.members.split(',').map(Number);
    let shown = new Set(Array.from(list.querySelectorAll('a'), a => Number(a.pathname.match(/(\d+)\/?$/)[1])));

    button.hidden = false;
    button.addEventListener('click', async () => {
      let items;
      try {
        items = (await loadIndex())[mode];
      } catch {
        button.textContent = 'Couldn’t load the list. Try again';
        return;
      }
      button.textContent = 'Draw others';
      // Prefer ones not on screen; top up with repeats in a small tier.
      const fresh = draw(members.filter(pk => !shown.has(pk) && items.has(pk)), size);
      const repeats = draw(members.filter(pk => shown.has(pk) && items.has(pk)), size - fresh.length);
      const picked = fresh.concat(repeats);
      list.replaceChildren(...picked.map(pk => listItem(mode, items.get(pk))));
      shown = new Set(picked);
    });
  });
})();

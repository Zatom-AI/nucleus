/**
 * Zatom-2 (ICLR 2027) — Read-the-Docs Python API Reference Interactivity
 * Theme sync · Command-palette search (⌘K / '/') · Sidebar tree filter ·
 * Dynamic "On This Page" TOC & scroll-spy · WAI-ARIA tabs · Checkpoint explorer · Copy
 */

(() => {
  'use strict';

  const THEME_STORAGE_KEY = 'zatom2-theme';

  function announce(msg) {
    const live = document.getElementById('api-live-region');
    if (live) live.textContent = msg;
  }

  async function copyText(text) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(text);
      return;
    }
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    document.execCommand('copy');
    document.body.removeChild(ta);
  }

  /* 1. Theme switcher synced with index.html */
  function initTheme() {
    const toggle = document.getElementById('theme-toggle');
    if (!toggle) return;

    const getTheme = () => {
      const explicit = document.documentElement.getAttribute('data-theme');
      if (explicit === 'dark' || explicit === 'light') return explicit;
      return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
    };

    const applyTheme = (theme, persist) => {
      document.documentElement.setAttribute('data-theme', theme);
      toggle.setAttribute('aria-pressed', String(theme === 'dark'));
      toggle.title = theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme';
      if (persist) {
        try {
          localStorage.setItem(THEME_STORAGE_KEY, theme);
        } catch (_) {}
      }
    };

    applyTheme(getTheme(), false);

    toggle.addEventListener('click', () => {
      applyTheme(getTheme() === 'dark' ? 'light' : 'dark', true);
    });
  }

  /* 2. Mobile drawer navigation */
  function initMobileDrawer() {
    const sidebar = document.getElementById('docs-sidebar');
    const backdrop = document.getElementById('sidebar-backdrop');
    const menuBtn = document.getElementById('mobile-menu-btn');
    if (!sidebar || !backdrop || !menuBtn) return;

    const setOpen = (open) => {
      sidebar.classList.toggle('is-open', open);
      backdrop.classList.toggle('is-open', open);
      menuBtn.setAttribute('aria-expanded', String(open));
      if (!open) menuBtn.focus();
    };

    menuBtn.addEventListener('click', () => {
      const isOpen = sidebar.classList.contains('is-open');
      sidebar.classList.toggle('is-open', !isOpen);
      backdrop.classList.toggle('is-open', !isOpen);
      menuBtn.setAttribute('aria-expanded', String(!isOpen));
    });

    backdrop.addEventListener('click', () => setOpen(false));

    sidebar.addEventListener('click', (e) => {
      if (e.target.closest('a.sidebar-link') && window.innerWidth <= 920) {
        sidebar.classList.remove('is-open');
        backdrop.classList.remove('is-open');
        menuBtn.setAttribute('aria-expanded', 'false');
      }
    });

    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && sidebar.classList.contains('is-open')) {
        setOpen(false);
      }
    });
  }

  /* 3. Sidebar instant tree filter */
  function initSidebarFilter() {
    const input = document.getElementById('sidebar-filter');
    const sidebar = document.getElementById('docs-sidebar');
    if (!input || !sidebar) return;

    const groups = Array.from(sidebar.querySelectorAll('.nav-group'));

    input.addEventListener('input', () => {
      const q = input.value.trim().toLowerCase();
      groups.forEach(group => {
        const items = Array.from(group.querySelectorAll('li'));
        let visibleCount = 0;
        items.forEach(li => {
          const text = li.textContent.toLowerCase();
          const match = !q || text.includes(q);
          li.classList.toggle('is-hidden', !match);
          if (match) visibleCount += 1;
        });
        group.classList.toggle('is-hidden', Boolean(q) && visibleCount === 0);
        if (q && visibleCount > 0) {
          group.setAttribute('open', '');
        }
      });
    });
  }

  /* 4. Build Right-Hand "On This Page" TOC & Dual Scroll-Spy */
  function initTocAndScrollSpy() {
    const tocList = document.getElementById('toc-list');
    const main = document.getElementById('docs-main-content');
    if (!tocList || !main) return;

    const sections = Array.from(main.querySelectorAll('section.api-section[id]'));
    const objects = Array.from(main.querySelectorAll('.api-object[id]'));

    const frag = document.createDocumentFragment();
    const tocMap = new Map();

    sections.forEach(sec => {
      const h2 = sec.querySelector(':scope > h2');
      if (!h2) return;
      const li = document.createElement('li');
      const a = document.createElement('a');
      a.className = 'toc-link';
      a.href = `#${sec.id}`;
      a.textContent = h2.textContent.trim();
      li.appendChild(a);
      frag.appendChild(li);
      tocMap.set(sec, a);

      sec.querySelectorAll(':scope > .api-object[id]').forEach(obj => {
        const sym = obj.getAttribute('data-api-short') || obj.getAttribute('data-api-symbol');
        if (!sym) return;
        const subLi = document.createElement('li');
        const subA = document.createElement('a');
        subA.className = 'toc-link is-sub';
        subA.href = `#${obj.id}`;
        subA.textContent = sym;
        subLi.appendChild(subA);
        frag.appendChild(subLi);
        tocMap.set(obj, subA);
      });
    });

    tocList.innerHTML = '';
    tocList.appendChild(frag);

    const sidebarLinks = Array.from(document.querySelectorAll('.sidebar-link[href^="#"]'));
    const sidebarMap = new Map();
    sidebarLinks.forEach(link => {
      const target = document.getElementById(link.getAttribute('href').slice(1));
      if (target && !sidebarMap.has(target)) {
        sidebarMap.set(target, link);
      }
    });

    if (typeof IntersectionObserver === 'undefined') return;

    const tracked = Array.from(new Set([...sections, ...objects, ...sidebarMap.keys()]));
    const tocLinks = Array.from(tocList.querySelectorAll('.toc-link'));

    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach(entry => {
          if (!entry.isIntersecting) return;
          const el = entry.target;

          const activeToc = tocMap.get(el);
          if (activeToc) {
            tocLinks.forEach(l => l.classList.toggle('is-active', l === activeToc));
          }

          const activeSide = sidebarMap.get(el);
          if (activeSide) {
            sidebarLinks.forEach(l => l.classList.toggle('is-active', l === activeSide));
            const parentDetails = activeSide.closest('details.nav-group');
            if (parentDetails && !parentDetails.open) {
              parentDetails.setAttribute('open', '');
            }
          }
        });
      },
      { rootMargin: '-12% 0px -74% 0px', threshold: 0 }
    );

    tracked.forEach(el => observer.observe(el));
  }

  /* 5. WAI-ARIA Tablists for Code Recipes */
  function initTabs() {
    document.querySelectorAll('.doc-tabs').forEach(container => {
      const tabs = Array.from(container.querySelectorAll('[role="tab"]'));
      const panels = tabs
        .map(t => document.getElementById(t.getAttribute('aria-controls')))
        .filter(Boolean);

      const activate = (tab, focus) => {
        const targetId = tab.getAttribute('aria-controls');
        tabs.forEach(t => {
          const sel = t === tab;
          t.setAttribute('aria-selected', String(sel));
          t.setAttribute('tabindex', sel ? '0' : '-1');
        });
        panels.forEach(p => p.classList.toggle('is-active', p.id === targetId));
        if (focus) tab.focus();
      };

      tabs.forEach((tab, idx) => {
        tab.addEventListener('click', () => activate(tab, false));
        tab.addEventListener('keydown', (e) => {
          let next = null;
          if (e.key === 'ArrowRight') next = (idx + 1) % tabs.length;
          else if (e.key === 'ArrowLeft') next = (idx - 1 + tabs.length) % tabs.length;
          else if (e.key === 'Home') next = 0;
          else if (e.key === 'End') next = tabs.length - 1;
          if (next !== null) {
            e.preventDefault();
            activate(tabs[next], true);
          }
        });
      });
    });
  }

  /* 6. Command-Palette Search Dialog (⌘K / Ctrl+K / '/') */
  function initSearchModal() {
    const dialog = document.getElementById('api-search-modal');
    const trigger = document.getElementById('header-search-btn');
    const input = document.getElementById('api-search-input');
    const list = document.getElementById('api-search-results');
    const closeBtn = document.getElementById('api-search-close');
    const countLabel = document.getElementById('api-search-count');
    const kindBtns = Array.from(document.querySelectorAll('[data-search-kind]'));
    if (!dialog || !input || !list) return;

    // Auto-build search index from DOM so it never drifts out of sync
    const index = [];

    document.querySelectorAll('.api-object[id], .api-method[id]').forEach(el => {
      const symbol = el.getAttribute('data-api-symbol') || el.id;
      const kind = el.getAttribute('data-api-kind') || 'function';
      const summary = el.getAttribute('data-api-summary')
        || (el.querySelector('.api-body > p')?.textContent || '').trim().slice(0, 140);
      index.push({
        id: el.id,
        title: symbol,
        kind,
        summary,
        haystack: `${symbol} ${kind} ${summary} ${el.textContent.slice(0, 400)}`.toLowerCase()
      });
    });

    document.querySelectorAll('section.api-section[id]').forEach(sec => {
      const h2 = sec.querySelector(':scope > h2');
      const title = h2 ? h2.textContent.trim() : sec.id;
      const desc = (sec.querySelector(':scope > p')?.textContent || '').trim().slice(0, 140);
      index.push({
        id: sec.id,
        title,
        kind: 'section',
        summary: desc,
        haystack: `${title} ${desc}`.toLowerCase()
      });
    });

    document.querySelectorAll('#checkpoint-table tbody tr[data-ckpt-key]').forEach(row => {
      const key = row.getAttribute('data-ckpt-key');
      const desc = row.getAttribute('data-ckpt-desc') || '';
      const cat = row.getAttribute('data-ckpt-cat') || '';
      index.push({
        id: 'checkpoint-registry',
        title: key,
        kind: 'checkpoint',
        summary: `${cat.toUpperCase()} checkpoint · ${desc}`,
        haystack: `${key} ${desc} ${cat} checkpoint hub`.toLowerCase()
      });
    });

    let activeKind = 'all';
    let selectedIdx = 0;
    let currentMatches = [];

    const kindBadgeClass = (kind) => {
      if (kind === 'class' || kind === 'dataclass') return 'kind-class';
      if (kind === 'method') return 'kind-method';
      if (kind === 'cli') return 'kind-cli';
      if (kind === 'config') return 'kind-config';
      return 'kind-function';
    };

    const renderResults = () => {
      const q = input.value.trim().toLowerCase();
      const terms = q ? q.split(/\s+/).filter(Boolean) : [];

      currentMatches = index.filter(entry => {
        if (activeKind !== 'all') {
          if (activeKind === 'class' && entry.kind !== 'class' && entry.kind !== 'dataclass') return false;
          if (activeKind === 'function' && entry.kind !== 'function' && entry.kind !== 'method') return false;
          if (activeKind !== 'class' && activeKind !== 'function' && entry.kind !== activeKind) return false;
        }
        return terms.every(t => entry.haystack.includes(t));
      });

      // Rank exact / prefix title matches first
      if (q) {
        currentMatches.sort((a, b) => {
          const at = a.title.toLowerCase();
          const bt = b.title.toLowerCase();
          const aScore = at === q ? 0 : (at.includes(q) ? 1 : 2);
          const bScore = bt === q ? 0 : (bt.includes(q) ? 1 : 2);
          return aScore - bScore;
        });
      }

      const shown = currentMatches.slice(0, 30);
      selectedIdx = 0;

      if (countLabel) {
        countLabel.textContent = `${currentMatches.length} result${currentMatches.length === 1 ? '' : 's'}`;
      }

      list.innerHTML = '';
      if (!shown.length) {
        list.innerHTML = '<li class="search-empty">No matching symbols, configs, or checkpoints found.</li>';
        return;
      }

      const frag = document.createDocumentFragment();
      shown.forEach((entry, idx) => {
        const li = document.createElement('li');
        const a = document.createElement('a');
        a.className = 'search-result-item' + (idx === 0 ? ' is-selected' : '');
        a.href = `#${entry.id}`;
        a.innerHTML = `
          <span class="search-result-top">
            <span class="api-kind ${kindBadgeClass(entry.kind)}">${entry.kind}</span>
            <span>${entry.title}</span>
          </span>
          <span class="search-result-desc">${entry.summary}</span>
        `;
        a.addEventListener('click', () => {
          if (entry.kind === 'checkpoint') {
            const ckptInput = document.getElementById('ckpt-search-input');
            if (ckptInput) {
              ckptInput.value = entry.title;
              ckptInput.dispatchEvent(new Event('input'));
            }
          }
          closeModal();
        });
        li.appendChild(a);
        frag.appendChild(li);
      });
      list.appendChild(frag);
    };

    const updateSelection = () => {
      const items = list.querySelectorAll('.search-result-item');
      items.forEach((el, idx) => {
        el.classList.toggle('is-selected', idx === selectedIdx);
        if (idx === selectedIdx) el.scrollIntoView({ block: 'nearest' });
      });
    };

    const openModal = () => {
      if (typeof dialog.showModal === 'function') dialog.showModal();
      else dialog.setAttribute('open', '');
      renderResults();
      input.focus();
      input.select();
    };

    const closeModal = () => {
      if (typeof dialog.close === 'function') dialog.close();
      else dialog.removeAttribute('open');
    };

    if (trigger) trigger.addEventListener('click', openModal);
    if (closeBtn) closeBtn.addEventListener('click', closeModal);

    // Light-dismiss fallback for browsers without native closedby="any"
    dialog.addEventListener('click', (e) => {
      if (e.target === dialog) closeModal();
    });

    input.addEventListener('input', renderResults);

    kindBtns.forEach(btn => {
      btn.addEventListener('click', () => {
        activeKind = btn.getAttribute('data-search-kind') || 'all';
        kindBtns.forEach(b => b.setAttribute('aria-pressed', String(b === btn)));
        renderResults();
        input.focus();
      });
    });

    input.addEventListener('keydown', (e) => {
      const items = list.querySelectorAll('.search-result-item');
      if (!items.length) return;
      if (e.key === 'ArrowDown') {
        e.preventDefault();
        selectedIdx = (selectedIdx + 1) % items.length;
        updateSelection();
      } else if (e.key === 'ArrowUp') {
        e.preventDefault();
        selectedIdx = (selectedIdx - 1 + items.length) % items.length;
        updateSelection();
      } else if (e.key === 'Enter') {
        e.preventDefault();
        items[selectedIdx].click();
      }
    });

    document.addEventListener('keydown', (e) => {
      const tag = (document.activeElement?.tagName || '').toLowerCase();
      const inInput = tag === 'input' || tag === 'textarea' || document.activeElement?.isContentEditable;
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        if (dialog.open) closeModal();
        else openModal();
      } else if (e.key === '/' && !inInput && !dialog.open) {
        e.preventDefault();
        openModal();
      }
    });
  }

  /* 7. Interactive 25-Checkpoint Table Filter */
  function initCheckpointExplorer() {
    const table = document.getElementById('checkpoint-table');
    const searchInput = document.getElementById('ckpt-search-input');
    const pills = Array.from(document.querySelectorAll('[data-ckpt-filter]'));
    const countEl = document.getElementById('ckpt-count-label');
    if (!table) return;

    const rows = Array.from(table.querySelectorAll('tbody tr[data-ckpt-key]'));
    let activeCat = 'all';

    const applyFilter = () => {
      const q = (searchInput?.value || '').trim().toLowerCase();
      let shown = 0;
      rows.forEach(row => {
        const cat = row.getAttribute('data-ckpt-cat') || '';
        const text = row.textContent.toLowerCase();
        const catOk = activeCat === 'all' || cat === activeCat;
        const qOk = !q || text.includes(q);
        const visible = catOk && qOk;
        row.classList.toggle('is-hidden', !visible);
        if (visible) shown += 1;
      });
      if (countEl) {
        countEl.textContent = `Showing ${shown} of ${rows.length} verified checkpoints`;
      }
    };

    pills.forEach(pill => {
      pill.addEventListener('click', () => {
        activeCat = pill.getAttribute('data-ckpt-filter') || 'all';
        pills.forEach(p => p.setAttribute('aria-pressed', String(p === pill)));
        applyFilter();
      });
    });

    if (searchInput) searchInput.addEventListener('input', applyFilter);
    applyFilter();
  }

  /* 8. Copy Code, Install Commands & Permalink Anchors */
  function initCopyAndPermalinks() {
    document.querySelectorAll('.code-copy-btn').forEach(btn => {
      btn.addEventListener('click', async () => {
        const pre = btn.closest('.code-block')?.querySelector('pre');
        if (!pre) return;
        try {
          await copyText(pre.innerText.trim());
          const orig = btn.textContent;
          btn.classList.add('is-copied');
          btn.textContent = 'Copied';
          announce('Code copied to clipboard.');
          setTimeout(() => {
            btn.classList.remove('is-copied');
            btn.textContent = orig;
          }, 1600);
        } catch (err) {
          console.error('Copy failed:', err);
        }
      });
    });

    document.querySelectorAll('.ckpt-install-btn[data-copy-cmd]').forEach(btn => {
      btn.addEventListener('click', async () => {
        const cmd = btn.getAttribute('data-copy-cmd');
        if (!cmd) return;
        try {
          await copyText(cmd);
          const orig = btn.textContent;
          btn.classList.add('is-copied');
          btn.textContent = 'Copied!';
          announce(`Copied command: ${cmd}`);
          setTimeout(() => {
            btn.classList.remove('is-copied');
            btn.textContent = orig;
          }, 1500);
        } catch (err) {
          console.error('Copy failed:', err);
        }
      });
    });

    document.querySelectorAll('.sig-anchor-btn[data-anchor-id]').forEach(btn => {
      btn.addEventListener('click', async () => {
        const id = btn.getAttribute('data-anchor-id');
        if (!id) return;
        const url = `${window.location.origin}${window.location.pathname}#${id}`;
        window.history.replaceState(null, '', `#${id}`);
        try {
          await copyText(url);
          btn.textContent = '✓';
          announce(`Copied link to #${id}`);
          setTimeout(() => { btn.textContent = '#'; }, 1200);
        } catch (_) {}
      });
    });
  }

  document.addEventListener('DOMContentLoaded', () => {
    initTheme();
    initMobileDrawer();
    initSidebarFilter();
    initTocAndScrollSpy();
    initTabs();
    initSearchModal();
    initCheckpointExplorer();
    initCopyAndPermalinks();
  });
})();

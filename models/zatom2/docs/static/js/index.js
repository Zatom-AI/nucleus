/**
 * Zatom-2 (ICLR 2027) Project Page Interactions
 * Theme switcher · Scroll-spy · Accessible WAI-ARIA tablist · Native <dialog> lightbox · Clipboard
 */

(() => {
  'use strict';

  const STORAGE_KEY = 'zatom2-theme';

  function initTheme() {
    const toggle = document.getElementById('theme-toggle');
    if (!toggle) return;

    const getEffectiveTheme = () => {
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
          localStorage.setItem(STORAGE_KEY, theme);
        } catch (_) {
          // Ignore storage errors in private browsing modes.
        }
      }
    };

    applyTheme(getEffectiveTheme(), false);

    toggle.addEventListener('click', () => {
      const next = getEffectiveTheme() === 'dark' ? 'light' : 'dark';
      applyTheme(next, true);
    });
  }

  function initTabs() {
    const tablist = document.querySelector('[role="tablist"]');
    if (!tablist) return;

    const tabs = Array.from(tablist.querySelectorAll('[role="tab"]'));
    const panels = tabs
      .map(tab => document.getElementById(tab.getAttribute('aria-controls')))
      .filter(Boolean);

    const activateTab = (tab, moveFocus) => {
      const targetId = tab.getAttribute('aria-controls');
      tabs.forEach(t => {
        const selected = t === tab;
        t.setAttribute('aria-selected', String(selected));
        t.setAttribute('tabindex', selected ? '0' : '-1');
      });
      panels.forEach(panel => {
        panel.classList.toggle('is-active', panel.id === targetId);
      });
      if (moveFocus) tab.focus();
    };

    tabs.forEach((tab, idx) => {
      tab.addEventListener('click', () => activateTab(tab, false));
      tab.addEventListener('keydown', (e) => {
        let nextIdx = null;
        if (e.key === 'ArrowRight') nextIdx = (idx + 1) % tabs.length;
        else if (e.key === 'ArrowLeft') nextIdx = (idx - 1 + tabs.length) % tabs.length;
        else if (e.key === 'Home') nextIdx = 0;
        else if (e.key === 'End') nextIdx = tabs.length - 1;
        if (nextIdx !== null) {
          e.preventDefault();
          activateTab(tabs[nextIdx], true);
        }
      });
    });

    // Direct jump links (e.g. nav link to Protein & Ligand-Binder Transfer)
    document.querySelectorAll('[data-open-tab]').forEach(link => {
      link.addEventListener('click', () => {
        const panelId = link.getAttribute('data-open-tab');
        const matchingTab = tabs.find(t => t.getAttribute('aria-controls') === panelId);
        if (matchingTab) activateTab(matchingTab, false);
      });
    });
  }

  function initSegmentedViews() {
    document.querySelectorAll('[data-segmented-group]').forEach(group => {
      const buttons = Array.from(group.querySelectorAll('[data-view-target]'));
      const targets = buttons
        .map(btn => document.getElementById(btn.getAttribute('data-view-target')))
        .filter(Boolean);

      buttons.forEach(btn => {
        btn.addEventListener('click', () => {
          const targetId = btn.getAttribute('data-view-target');
          buttons.forEach(b => b.setAttribute('aria-pressed', String(b === btn)));
          targets.forEach(el => {
            el.classList.toggle('is-hidden-panel', el.id !== targetId);
          });
        });
      });
    });
  }

  function initLightbox() {
    const dialog = document.getElementById('image-zoom-modal');
    const img = document.getElementById('zoom-modal-img');
    const caption = document.getElementById('zoom-modal-caption');
    const closeBtn = document.getElementById('modal-btn-close');
    if (!dialog || !img) return;

    const openLightbox = (src, alt, capHtml) => {
      img.src = src;
      img.alt = alt || 'Enlarged scientific figure';
      if (caption) {
        caption.innerHTML = capHtml || '';
        if (window.MathJax && window.MathJax.typesetPromise) {
          window.MathJax.typesetPromise([caption]).catch(() => {});
        }
      }
      if (typeof dialog.showModal === 'function') {
        dialog.showModal();
      } else {
        dialog.setAttribute('open', '');
      }
    };

    const closeLightbox = () => {
      if (typeof dialog.close === 'function') {
        dialog.close();
      } else {
        dialog.removeAttribute('open');
      }
    };

    dialog.addEventListener('close', () => {
      img.removeAttribute('src');
    });

    // Light-dismiss fallback for browsers without native `closedby="any"`
    dialog.addEventListener('click', (e) => {
      if (e.target === dialog) {
        closeLightbox();
      }
    });

    if (closeBtn) {
      closeBtn.addEventListener('click', closeLightbox);
    }

    document.querySelectorAll('[data-zoom-src]').forEach(trigger => {
      trigger.addEventListener('click', () => {
        const innerImg = trigger.querySelector('img');
        const src = trigger.getAttribute('data-zoom-src') || (innerImg ? innerImg.src : '');
        const alt = innerImg ? innerImg.alt : '';
        const cap = trigger.getAttribute('data-caption') || alt;
        if (src) openLightbox(src, alt, cap);
      });
    });
  }

  function initCopyButtons() {
    const liveRegion = document.getElementById('copy-status-live');

    document.querySelectorAll('[data-copy-target]').forEach(btn => {
      btn.addEventListener('click', async () => {
        const targetId = btn.getAttribute('data-copy-target');
        const sourceEl = document.getElementById(targetId);
        if (!sourceEl) return;

        const text = sourceEl.innerText.trim();
        try {
          if (navigator.clipboard && navigator.clipboard.writeText) {
            await navigator.clipboard.writeText(text);
          } else {
            const ta = document.createElement('textarea');
            ta.value = text;
            ta.style.position = 'fixed';
            ta.style.opacity = '0';
            document.body.appendChild(ta);
            ta.select();
            document.execCommand('copy');
            document.body.removeChild(ta);
          }

          const labelEl = btn.querySelector('.copy-label');
          const prevLabel = labelEl ? labelEl.textContent : btn.textContent;
          btn.classList.add('is-copied');
          if (labelEl) labelEl.textContent = 'Copied';
          if (liveRegion) liveRegion.textContent = 'Copied to clipboard.';

          setTimeout(() => {
            btn.classList.remove('is-copied');
            if (labelEl) labelEl.textContent = prevLabel;
          }, 1800);
        } catch (err) {
          console.error('Copy failed:', err);
        }
      });
    });
  }

  function initScrollSpy() {
    const links = Array.from(document.querySelectorAll('.nav-link[href^="#"]'));
    if (!links.length || typeof IntersectionObserver === 'undefined') return;

    const sectionMap = new Map();
    links.forEach(link => {
      if (link.hasAttribute('data-open-tab')) return;
      const id = link.getAttribute('href').slice(1);
      const section = document.getElementById(id);
      if (section && !sectionMap.has(section)) sectionMap.set(section, link);
    });

    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach(entry => {
          if (entry.isIntersecting) {
            const activeLink = sectionMap.get(entry.target);
            if (!activeLink) return;
            links.forEach(l => l.classList.toggle('is-active', l === activeLink));
          }
        });
      },
      { rootMargin: '-25% 0px -65% 0px', threshold: 0 }
    );

    sectionMap.forEach((_, section) => observer.observe(section));
  }

  document.addEventListener('DOMContentLoaded', () => {
    initTheme();
    initTabs();
    initSegmentedViews();
    initLightbox();
    initCopyButtons();
    initScrollSpy();
  });
})();

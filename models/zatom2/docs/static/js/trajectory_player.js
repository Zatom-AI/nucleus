/**
 * Zatom-2 Interactive MolStar Trajectory Player
 * Handles multi-model mmCIF flow matching trajectories across molecules (OMol25),
 * periodic materials (OMat24), protein monomers (SCOPe), and ligand binders (SPINDR).
 */

(function () {
  'use strict';

  const ICONS = {
    play: '<svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M8 5.14v13.72a1 1 0 0 0 1.53.85l10.67-6.86a1 1 0 0 0 0-1.7L9.53 4.29A1 1 0 0 0 8 5.14z"/></svg>',
    pause: '<svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><rect x="6" y="4" width="4" height="16" rx="1"/><rect x="14" y="4" width="4" height="16" rx="1"/></svg>',
    expand: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="15 3 21 3 21 9"/><polyline points="9 21 3 21 3 15"/><line x1="21" y1="3" x2="14" y2="10"/><line x1="3" y1="21" x2="10" y2="14"/></svg>',
    compress: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="4 14 10 14 10 20"/><polyline points="20 10 14 10 14 4"/><line x1="14" y1="10" x2="21" y2="3"/><line x1="3" y1="21" x2="10" y2="14"/></svg>'
  };

  const DOMAINS = {
    molecule: {
      id: 'molecule',
      dotClass: 'mol',
      label: 'Small Molecule (OMol25)',
      formula: 'C₉H₂₀N₂ (31 atoms)',
      checkpoint: 'paper-table1-omol25-omat24-joint-properties-force-conditioned',
      checkpointUrl: 'https://huggingface.co/Zatom-AI/Zatom-2/tree/main/paper-ready-checkpoints/paper-table1-omol25-omat24-joint-properties-force-conditioned',
      description: 'Watch Zatom-2 assemble a 31-atom organic molecule from a cloud of random 3D points. As time progresses from t = 0 to t = 1, the model smoothly moves every atom into realistic chemical bonds and angles without any post-processing.',
      files: {
        denoised: 'static/trajectories/molecule_omol25_denoised.cif',
        noisy: 'static/trajectories/molecule_omol25_noisy.cif',
        final: 'static/trajectories/molecule_omol25_final.cif'
      },
      format: 'mmcif',
      totalFrames: 49,
      cameraRadius: {
        denoised: 8.5,
        noisy: 45.0,
        final: 6.5
      },
      representation: {
        type: 'ball-and-stick',
        params: { sizeFactor: 0.35, quality: 'highest' },
        color: 'element-symbol'
      },
      hasUnitCell: false,
      dynamicBonds: true
    },
    material: {
      id: 'material',
      dotClass: 'mat',
      label: 'Repeating Crystal (OMat24)',
      formula: 'AlBe₃CoNi₄V (10 atoms per repeating box)',
      checkpoint: 'paper-table1-omol25-omat24-joint-properties-force-conditioned',
      checkpointUrl: 'https://huggingface.co/Zatom-AI/Zatom-2/tree/main/paper-ready-checkpoints/paper-table1-omol25-omat24-joint-properties-force-conditioned',
      description: 'Watch Zatom-2 build a repeating 3D inorganic crystal from scratch. The model generates both the 3D positions of the atoms and the shape of the surrounding crystal box at the same time, shown here as a 2×2×2 repeating block.',
      files: {
        denoised: 'static/trajectories/material_omat24_denoised.cif',
        noisy: 'static/trajectories/material_omat24_noisy.cif',
        final: 'static/trajectories/material_omat24_final.cif'
      },
      format: 'mmcif',
      totalFrames: 49,
      cameraRadius: {
        denoised: 11.5,
        noisy: 42.0,
        final: 11.5
      },
      representation: {
        type: 'spacefill',
        params: { sizeFactor: 0.38, quality: 'highest' },
        color: 'element-symbol'
      },
      hasUnitCell: true,
      dynamicBonds: false
    },
    protein: {
      id: 'protein',
      dotClass: 'prot',
      isPolymer: true,
      reversedModels: true,
      label: 'Protein Fold (SCOPe)',
      formula: '256 amino acids',
      checkpoint: 'paper-table3-scope-from-joint-properties-force-conditioned',
      checkpointUrl: 'https://huggingface.co/Zatom-AI/Zatom-2/tree/main/paper-ready-checkpoints/paper-table3-scope-from-joint-properties-force-conditioned',
      description: 'A brand-new 256-amino-acid protein generated after fine-tuning Zatom-2 on only 2,000 short proteins. All 8 independent sequence-and-refolding checks recover almost the exact same 3D fold (0.73 Å error), yet its overall shape is genuinely novel compared to the training set.',
      files: {
        denoised: 'static/trajectories/protein_scope_denoised.cif',
        noisy: 'static/trajectories/protein_scope_noisy.cif',
        final: 'static/trajectories/protein_scope_final.cif'
      },
      format: 'mmcif',
      totalFrames: 49,
      cameraRadius: {
        denoised: 48.0,
        noisy: 75.0,
        final: 48.0
      },
      representation: {
        type: 'cartoon',
        params: { quality: 'highest' },
        color: 'sequence-id',
        colorParams: {
          list: {
            kind: 'interpolate',
            colors: [0x3155a4, 0x26a6c7, 0x58b86b, 0xf2d34f, 0xd63b36]
          }
        }
      },
      hasUnitCell: false,
      dynamicBonds: true
    },
    spindr: {
      id: 'spindr',
      dotClass: 'spindr',
      isPolymer: true,
      reversedModels: true,
      label: 'Drug-Binding Pocket (SPINDR)',
      formula: '132 amino acids · 7K5M drug molecule (26 atoms)',
      checkpoint: 'paper-table24-spindr-from-joint-properties-force-conditioned',
      checkpointUrl: 'https://huggingface.co/Zatom-AI/Zatom-2/tree/main/paper-ready-checkpoints/paper-table24-spindr-from-joint-properties-force-conditioned',
      description: 'A 132-amino-acid protein pocket built from random noise around a fixed small-molecule drug (from PDB 7K5M) over 200 generation steps. The protein ribbon is colored from start (blue) to end (red), while the fixed target molecule sits inside the pocket as a ball-and-stick model.',
      files: {
        denoised: 'static/trajectories/protein_spindr_denoised.cif',
        noisy: 'static/trajectories/protein_spindr_noisy.cif',
        final: 'static/trajectories/protein_spindr_final.cif'
      },
      format: 'mmcif',
      totalFrames: 200,
      cameraRadius: {
        denoised: 40.0,
        noisy: 75.0,
        final: 32.0
      },
      representation: {
        type: 'cartoon',
        params: { quality: 'highest' },
        color: 'sequence-id',
        colorParams: {
          list: {
            kind: 'interpolate',
            colors: [0x3155a4, 0x26a6c7, 0x58b86b, 0xf2d34f, 0xd63b36]
          }
        }
      },
      hasUnitCell: false,
      dynamicBonds: true
    }
  };

  let viewer = null;
  let currentDomainKey = 'molecule';
  let currentMode = 'denoised';
  let currentFrameIndex = 0;
  let totalFrames = 49;
  let isPlaying = false;
  let playbackSpeed = 1.0;
  let playInterval = null;
  let currentModelRef = null;
  let currentTrajectory = null;
  let isDwell = false;
  let dwellTimeout = null;
  let isUpdatingFrame = false;
  let nextFrameToUpdate = null;
  let loadGeneration = 0;
  let currentFocusCenter = [0, 0, 0];
  let currentFocusRadius = 8.5;
  let finalFocusCenter = [0, 0, 0];
  let finalFocusRadius = 6.5;
  let defaultLoadingHtml = '';
  let dom = {};

  function clearDwell() {
    if (dwellTimeout) {
      clearTimeout(dwellTimeout);
      dwellTimeout = null;
    }
    isDwell = false;
  }

  async function initPlayer() {
    dom.container = document.getElementById('molstar-container');
    dom.viewport = document.getElementById('molstar-app');
    dom.loading = document.getElementById('viewer-loading');
    dom.badgeTitle = document.getElementById('badge-title');
    dom.badgeStep = document.getElementById('badge-step');
    dom.badgeInfo = document.getElementById('badge-info');
    dom.playBtn = document.getElementById('btn-play');
    dom.stopBtn = document.getElementById('btn-stop');
    dom.prevBtn = document.getElementById('btn-prev');
    dom.nextBtn = document.getElementById('btn-next');
    dom.slider = document.getElementById('timeline-slider');
    dom.timeLabel = document.getElementById('timeline-label');
    dom.cardTitle = document.getElementById('card-domain-title');
    dom.cardDesc = document.getElementById('card-domain-desc');
    dom.cardCkpt = document.getElementById('card-domain-ckpt');
    dom.btnRefresh = document.getElementById('btn-refresh');
    dom.iconRefresh = document.getElementById('icon-refresh');
    dom.btnFullscreen = document.getElementById('btn-fullscreen');

    if (!dom.viewport || typeof molstar === 'undefined') {
      return;
    }

    if (dom.loading) {
      defaultLoadingHtml = dom.loading.innerHTML;
    }

    document.querySelectorAll('.domain-tab-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        const domain = btn.getAttribute('data-domain');
        if (domain && domain !== currentDomainKey) {
          switchDomain(domain);
        }
      });
    });

    document.querySelectorAll('.mode-pill-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        const mode = btn.getAttribute('data-mode');
        if (mode && mode !== currentMode) {
          switchMode(mode);
        }
      });
    });

    document.querySelectorAll('.speed-pill-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        const speed = parseFloat(btn.getAttribute('data-speed'));
        if (speed) {
          setPlaybackSpeed(speed, btn);
        }
      });
    });

    if (dom.playBtn) dom.playBtn.addEventListener('click', togglePlay);
    if (dom.stopBtn) dom.stopBtn.addEventListener('click', stop);
    if (dom.prevBtn) dom.prevBtn.addEventListener('click', () => stepFrame(-1));
    if (dom.nextBtn) dom.nextBtn.addEventListener('click', () => stepFrame(1));
    if (dom.slider) {
      dom.slider.addEventListener('input', (e) => {
        pause();
        const frame = parseInt(e.target.value, 10);
        goToFrame(frame);
      });
    }

    if (dom.btnRefresh) dom.btnRefresh.addEventListener('click', refreshTrajectory);
    if (dom.btnFullscreen) dom.btnFullscreen.addEventListener('click', toggleFullscreen);

    ['fullscreenchange', 'webkitfullscreenchange', 'mozfullscreenchange', 'MSFullscreenChange'].forEach(evt => {
      document.addEventListener(evt, updateFullscreenUi);
    });

    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && isFullscreenActive()) {
        toggleFullscreen();
      }
    });

    try {
      showLoading(true);
      viewer = await molstar.Viewer.create('molstar-app', {
        layoutIsExpanded: false,
        layoutShowControls: false,
        layoutShowRemoteState: false,
        layoutShowSequence: false,
        layoutShowLog: false,
        viewportShowExpand: false,
        viewportShowControls: true,
        viewportShowSelectionMode: false,
        viewportShowAnimation: true,
        viewportBackgroundColor: 'white'
      });

      applyCanvasProps(viewer.plugin);
      await loadCurrentTrajectory();
    } catch (err) {
      console.error('Failed to initialize MolStar viewer:', err);
      if (dom.loading) {
        dom.loading.innerHTML = `<p style="color:#b91c1c;padding:1rem;text-align:center;">Failed to initialize 3D viewer: ${err.message}</p>`;
      }
    }
  }

  function applyCanvasProps(plugin) {
    if (!plugin || !plugin.canvas3d) return;
    plugin.canvas3d.setProps({
      renderer: { backgroundColor: 0xffffff },
      camera: {
        mode: 'orthographic',
        manualReset: true,
        helper: { axes: { name: 'off', params: {} } }
      },
      cameraClipping: { radius: 100, far: false, minNear: 0.1 },
      cameraFog: { name: 'off', params: {} },
      sceneRadiusFactor: 3.0
    });
  }

  function showLoading(show) {
    if (!dom.loading) return;
    if (show && defaultLoadingHtml && !dom.loading.querySelector('.spinner-ring')) {
      dom.loading.innerHTML = defaultLoadingHtml;
    }
    dom.loading.classList.toggle('is-hidden', !show);
  }

  function getModelIndexForFrame(frameIndex, domain, mode) {
    if (mode === 'final' || totalFrames <= 1) return 0;
    const isReversed = Boolean(domain && (domain.isPolymer || domain.reversedModels));
    return isReversed ? (totalFrames - 1 - frameIndex) : frameIndex;
  }

  async function loadCurrentTrajectory() {
    const myGen = ++loadGeneration;
    nextFrameToUpdate = null;
    showLoading(true);
    pause();

    const domain = DOMAINS[currentDomainKey];
    totalFrames = (currentMode === 'final') ? 1 : domain.totalFrames;
    currentFrameIndex = 0;

    updateMetadataDisplay();
    updateTimelineDisplay();

    const isFinal = currentMode === 'final';
    if (dom.slider) {
      dom.slider.max = totalFrames - 1;
      dom.slider.value = 0;
      dom.slider.disabled = isFinal;
    }
    if (dom.playBtn) dom.playBtn.disabled = isFinal;
    if (dom.stopBtn) dom.stopBtn.disabled = isFinal;
    if (dom.prevBtn) dom.prevBtn.disabled = isFinal;
    if (dom.nextBtn) dom.nextBtn.disabled = isFinal;

    const fileUrl = domain.files[currentMode] || domain.files.denoised;

    try {
      const p = viewer.plugin;
      if (p.canvas3d) p.canvas3d.clear();
      await p.clear(true);
      if (myGen !== loadGeneration) return;
      applyCanvasProps(p);

      const data = await p.builders.data.download({ url: fileUrl, isBinary: false });
      if (myGen !== loadGeneration) return;
      currentTrajectory = await p.builders.structure.parseTrajectory(data, domain.format);
      if (myGen !== loadGeneration) return;

      const isReversed = Boolean(domain.isPolymer || domain.reversedModels);
      const targetInitModelIndex = isReversed ? 0 : ((totalFrames > 1) ? (totalFrames - 1) : 0);
      const model = await p.builders.structure.createModel(currentTrajectory, { modelIndex: targetInitModelIndex });
      if (myGen !== loadGeneration) return;
      currentModelRef = model.ref;

      const isDynamicBonds = (domain.dynamicBonds !== undefined)
        ? domain.dynamicBonds
        : (domain.id === 'molecule' || domain.id === 'protein');

      const structure = await p.builders.structure.createStructure(
        model,
        domain.id === 'material'
          ? { name: 'symmetry', params: { ijkMin: [0, 0, 0], ijkMax: [1, 1, 1] } }
          : { name: 'model', params: { dynamicBonds: isDynamicBonds } }
      );
      if (myGen !== loadGeneration) return;

      const component = await p.builders.structure.tryCreateComponentStatic(
        structure,
        domain.isPolymer ? 'polymer' : 'all'
      );
      if (myGen !== loadGeneration) return;

      await p.builders.structure.representation.addRepresentation(component, {
        type: domain.representation.type,
        typeParams: domain.representation.params || {},
        color: domain.representation.color,
        colorParams: domain.representation.colorParams || {}
      });
      if (myGen !== loadGeneration) return;

      if (domain.id === 'spindr') {
        const ligand = await p.builders.structure.tryCreateComponentFromExpression(
          structure,
          {
            head: { name: 'structure-query.generator.atom-groups' },
            args: {
              'chain-test': {
                head: { name: 'core.rel.eq' },
                args: [
                  { head: { name: 'structure-query.atom-property.macromolecular.label_asym_id' }, args: [] },
                  'L'
                ]
              }
            }
          },
          'ligand'
        );
        if (myGen !== loadGeneration) return;
        await p.builders.structure.representation.addRepresentation(ligand, {
          type: 'ball-and-stick',
          typeParams: { sizeFactor: 0.26, quality: 'highest' },
          color: 'element-symbol',
          colorParams: { carbonColor: { name: 'uniform', params: { value: 0x555b66 } } }
        });
        if (myGen !== loadGeneration) return;
      }

      if (domain.hasUnitCell) {
        try {
          await p.builders.structure.tryCreateUnitcell(model, {
            cellColor: 0x515967,
            cellScale: 1.2,
            ref: 'origin',
            attachment: 'corner'
          });
        } catch (e) {
          console.warn('Unit cell skipped:', e);
        }
        if (myGen !== loadGeneration) return;
      }

      const targetRadius = (domain.cameraRadius && domain.cameraRadius[currentMode])
        ? domain.cameraRadius[currentMode]
        : (domain.id === 'protein' ? 48.0 : 6.5);
      const defaultFinalRadius = (domain.cameraRadius)
        ? (domain.id === 'protein' ? 48.0 : (domain.cameraRadius.final || targetRadius))
        : 6.5;

      currentFocusCenter = [0, 0, 0];
      currentFocusRadius = targetRadius;
      finalFocusCenter = [0, 0, 0];
      finalFocusRadius = defaultFinalRadius;

      // Center periodic 2x2x2 crystal supercell on its actual rendered bounding sphere
      if (domain.id === 'material' && p.canvas3d) {
        const sphere = p.canvas3d.boundingSphereVisible;
        if (sphere && sphere.radius > 0) {
          const matCenter = [sphere.center[0], sphere.center[1], sphere.center[2]];
          const matRadius = Math.max(sphere.radius * 1.18, defaultFinalRadius);
          finalFocusCenter = matCenter;
          finalFocusRadius = matRadius;
          if (currentMode !== 'noisy') {
            currentFocusCenter = matCenter;
            currentFocusRadius = matRadius;
          }
        }
      }

      p.managers.camera.focusSphere(
        { center: currentFocusCenter, radius: currentFocusRadius },
        { durationMs: 0 }
      );

      const frame0ModelIndex = getModelIndexForFrame(0, domain, currentMode);
      if (targetInitModelIndex !== frame0ModelIndex) {
        await goToFrame(0);
        if (myGen !== loadGeneration) return;
      }

      showLoading(false);

      const prefersReducedMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
      if (!isFinal && !prefersReducedMotion) {
        start();
      } else {
        updatePlaybackUi();
      }
    } catch (err) {
      if (myGen !== loadGeneration) return;
      console.error('Error loading trajectory:', err);
      showLoading(false);
      if (dom.loading) {
        dom.loading.classList.remove('is-hidden');
        dom.loading.innerHTML = `<p style="color:#b45309;padding:1rem;text-align:center;">Could not load ${domain.label} trajectory: ${err.message}</p>`;
      }
    }
  }

  async function goToFrame(frameIndex) {
    if (frameIndex < 0 || frameIndex >= totalFrames) return;
    currentFrameIndex = frameIndex;
    updateTimelineDisplay();
    updatePlaybackUi();

    if (!viewer || !currentModelRef) return;

    if (isUpdatingFrame) {
      nextFrameToUpdate = frameIndex;
      return;
    }

    isUpdatingFrame = true;
    const myGen = loadGeneration;
    try {
      const p = viewer.plugin;
      const domain = DOMAINS[currentDomainKey];
      const targetModelIndex = getModelIndexForFrame(currentFrameIndex, domain, currentMode);
      const update = p.state.data.build().to(currentModelRef).update({ modelIndex: targetModelIndex });
      await p.runTask(p.state.data.updateTree(update));
      if (myGen !== loadGeneration) return;

      if (currentMode === 'noisy') {
        if (currentFrameIndex === totalFrames - 1) {
          p.managers.camera.focusSphere(
            { center: finalFocusCenter, radius: finalFocusRadius },
            { durationMs: 0 }
          );
        } else if (currentFrameIndex === 0) {
          p.managers.camera.focusSphere(
            { center: currentFocusCenter, radius: currentFocusRadius },
            { durationMs: 0 }
          );
        }
      }
    } catch (err) {
      console.warn('Frame update error:', err);
    } finally {
      isUpdatingFrame = false;
      if (myGen === loadGeneration && nextFrameToUpdate !== null) {
        const target = nextFrameToUpdate;
        nextFrameToUpdate = null;
        if (target !== frameIndex) {
          goToFrame(target);
        }
      }
    }
  }

  function stepFrame(delta) {
    pause();
    clearDwell();
    let next = (currentFrameIndex + delta) % totalFrames;
    if (next < 0) next += totalFrames;
    goToFrame(next);
  }

  function updatePlaybackUi() {
    if (!dom.playBtn) return;
    dom.playBtn.classList.toggle('is-active', isPlaying);
    dom.playBtn.title = isPlaying ? 'Pause Animation' : 'Play Animation';
    dom.playBtn.setAttribute('aria-label', isPlaying ? 'Pause Animation' : 'Play Animation');
    dom.playBtn.innerHTML = isPlaying ? ICONS.pause : ICONS.play;
  }

  function start() {
    if (currentMode === 'final') return;
    clearDwell();
    if (currentFrameIndex >= totalFrames - 1) {
      goToFrame(0);
    }
    play();
  }

  function play() {
    if (currentMode === 'final') return;
    isPlaying = true;
    updatePlaybackUi();

    clearInterval(playInterval);
    clearDwell();
    const intervalMs = Math.max(30, Math.round(75 / playbackSpeed));
    playInterval = setInterval(() => {
      if (isDwell) return;
      if (currentFrameIndex >= totalFrames - 1) {
        isDwell = true;
        const dwellMs = Math.round(1200 / playbackSpeed);
        dwellTimeout = setTimeout(() => {
          isDwell = false;
          if (isPlaying) {
            goToFrame(0);
          }
        }, dwellMs);
      } else {
        goToFrame(currentFrameIndex + 1);
      }
    }, intervalMs);
  }

  function pause() {
    isPlaying = false;
    updatePlaybackUi();
    clearInterval(playInterval);
    playInterval = null;
    clearDwell();
  }

  function stop() {
    pause();
    goToFrame(0);
    updatePlaybackUi();
  }

  function togglePlay() {
    if (isPlaying) pause();
    else start();
  }

  function setPlaybackSpeed(speed, activeBtn) {
    playbackSpeed = speed;
    document.querySelectorAll('.speed-pill-btn').forEach(btn => {
      const isCurrent = btn === activeBtn;
      btn.classList.toggle('is-active', isCurrent);
      btn.setAttribute('aria-pressed', String(isCurrent));
    });
    if (isPlaying) {
      play();
    }
  }

  function switchDomain(domainKey) {
    if (!DOMAINS[domainKey]) return;
    currentDomainKey = domainKey;
    document.querySelectorAll('.domain-tab-btn').forEach(btn => {
      const active = btn.getAttribute('data-domain') === domainKey;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', String(active));
    });
    loadCurrentTrajectory();
  }

  function switchMode(mode) {
    currentMode = mode;
    document.querySelectorAll('.mode-pill-btn').forEach(btn => {
      const active = btn.getAttribute('data-mode') === mode;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', String(active));
    });
    loadCurrentTrajectory();
  }

  async function refreshTrajectory() {
    if (dom.btnRefresh) dom.btnRefresh.classList.add('is-active');
    if (dom.iconRefresh) dom.iconRefresh.classList.add('is-spinning');
    try {
      await loadCurrentTrajectory();
    } finally {
      if (dom.iconRefresh) dom.iconRefresh.classList.remove('is-spinning');
      if (dom.btnRefresh) dom.btnRefresh.classList.remove('is-active');
    }
  }

  function isFullscreenActive() {
    return !!(
      document.fullscreenElement ||
      document.webkitFullscreenElement ||
      document.mozFullScreenElement ||
      document.msFullscreenElement ||
      (dom.container && dom.container.classList.contains('is-fullscreen'))
    );
  }

  async function toggleFullscreen() {
    const container = dom.container;
    if (!container) return;

    if (!isFullscreenActive()) {
      try {
        if (container.requestFullscreen) {
          await container.requestFullscreen();
        } else if (container.webkitRequestFullscreen) {
          await container.webkitRequestFullscreen();
        } else {
          container.classList.add('is-fullscreen');
          updateFullscreenUi();
        }
      } catch (err) {
        container.classList.add('is-fullscreen');
        updateFullscreenUi();
      }
    } else {
      try {
        if (document.fullscreenElement || document.webkitFullscreenElement) {
          if (document.exitFullscreen) await document.exitFullscreen();
          else if (document.webkitExitFullscreen) await document.webkitExitFullscreen();
        }
      } catch (err) {
        console.warn('Error exiting fullscreen:', err);
      }
      container.classList.remove('is-fullscreen');
      updateFullscreenUi();
    }
  }

  function updateFullscreenUi() {
    const active = isFullscreenActive();
    if (dom.btnFullscreen) {
      dom.btnFullscreen.classList.toggle('is-active', active);
      dom.btnFullscreen.title = active ? 'Exit Fullscreen' : 'Toggle Fullscreen';
      dom.btnFullscreen.setAttribute('aria-label', active ? 'Exit Fullscreen' : 'Toggle Fullscreen');
      dom.btnFullscreen.innerHTML = active ? ICONS.compress : ICONS.expand;
    }
    setTimeout(() => {
      window.dispatchEvent(new Event('resize'));
      if (viewer && viewer.plugin && viewer.plugin.canvas3d) {
        viewer.plugin.canvas3d.handleResize();
      }
      resetCamera();
    }, 100);
  }

  function resetCamera() {
    if (!viewer) return;
    viewer.plugin.managers.camera.focusSphere(
      { center: currentFocusCenter, radius: currentFocusRadius },
      { durationMs: 250 }
    );
  }

  function updateMetadataDisplay() {
    const domain = DOMAINS[currentDomainKey];
    if (dom.badgeTitle) {
      dom.badgeTitle.innerHTML = `<span class="domain-dot ${domain.dotClass}" aria-hidden="true"></span><span>${domain.label}</span>`;
    }
    if (dom.cardTitle) dom.cardTitle.textContent = `${domain.label}: ${domain.formula}`;
    if (dom.cardDesc) dom.cardDesc.textContent = domain.description;
    if (dom.cardCkpt) {
      dom.cardCkpt.innerHTML = `Checkpoint: <a href="${domain.checkpointUrl}" target="_blank" rel="noopener noreferrer">${domain.checkpoint}</a>`;
    }
  }

  function updateTimelineDisplay() {
    const domain = DOMAINS[currentDomainKey];
    const tVal = (totalFrames > 1) ? (currentFrameIndex / (totalFrames - 1)).toFixed(2) : '1.00';

    if (dom.slider) dom.slider.value = currentFrameIndex;
    if (dom.timeLabel) {
      dom.timeLabel.textContent = `t = ${tVal} (${currentFrameIndex + 1}/${totalFrames})`;
    }
    if (dom.badgeStep) {
      dom.badgeStep.textContent = `t = ${tVal} (Step ${currentFrameIndex + 1}/${totalFrames})`;
    }
    if (dom.badgeInfo) {
      const modeLabel = currentMode === 'denoised'
        ? 'Clean Preview (x̂₀|ₜ)'
        : (currentMode === 'noisy' ? 'Noisy State (xₜ)' : 'Final Structure');
      dom.badgeInfo.textContent = `${modeLabel} · ${domain.formula}`;
    }
  }

  window.addEventListener('DOMContentLoaded', initPlayer);
})();

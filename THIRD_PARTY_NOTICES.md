# Third-party notices

Nucleus, Zatom-2, and Zevals retain their original license files. The root BSD
license does not override third-party software, checkpoint, dataset, or webpage
terms.

- **AtomWorks** and **RosettaCommons Foundry/RFdiffusion3** are installed from
  the public revisions pinned in `pyproject.toml` and `uv.lock`. Their licenses
  remain with their distributions.
- **ProteinMPNN and NA-MPNN** code is vendored under
  `models/zevals/src/zevals/oracles/inverse_folders/`; accompanying LICENSE files
  are retained. Follow upstream terms for downloaded weights.
- **ipSAE2** (`DunbrackLab/IPSAE2`) is referenced as an opt-in evaluation extra
  in `models/zevals/pyproject.toml` and retains its upstream license.
- **Mol\*** is distributed with its embedded MIT copyright/license header in
  `models/zatom2/docs/static/js/molstar.js`.
- LaTeX style files in the manuscript directory retain their original notices.
- Datasets and derived reference structures (including OMol25, OMat24, QM9,
  MP20, GEOM-Drugs, SCOPe, and SPINDR) remain subject to the source dataset
  licenses in [data.md](docs/data.md) and the manuscript's license table.
- External UMA, ESMFold2, AFD/CT, Boltz, LeMat, CHGNet, ORB, and MACE weights and
  tools retain their respective upstream terms. Some require gated model access.

The model checkpoint registry records filenames and hashes; distributing code
under BSD does not itself grant additional rights to third-party weights.

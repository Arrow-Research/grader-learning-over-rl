// Where the static viewer reads its data (docs/viewer/README.md). `data` and `corpora` are base URLs under which the
// dataset repositories' files are fetched by their repository paths (index.json, rollouts/..., universes/..., ...);
// `figures` is the directory of the figure pages (docs/figures/).
// Override per page load with ?data=<url>&corpora=<url> (e.g. a local copy served by python3 -m http.server).
window.VIEWER_CONFIG = {
  data: "https://huggingface.co/datasets/arrow-research/grader-learning-rollouts/resolve/main",
  corpora: "https://huggingface.co/datasets/arrow-research/grader-learning-sdf-corpora/resolve/main",
  figures: "../figures",
};

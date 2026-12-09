"""Minimal documentation build; never import training code or inspect runs."""

import os
import subprocess

project = "Fine-Tuning a Particle Transformer for ILC Jet-Flavour Tagging"
extensions = [
    "sphinx.ext.extlinks",
    "sphinx.ext.githubpages",
]
# Records of finished experiments are linked at a fixed commit, so that the links keep working if the repository is
# reorganised later. ``:head:`` links to the current default branch (files added after that commit).
STABLE_REF = "664f7f6a1bef34092214afb6480956b35d9454e2"
extlinks = {
    "repo": (f"https://github.com/marchexe/ilc-dynamic-training/blob/{STABLE_REF}/%s", "%s"),
    "head": ("https://github.com/marchexe/ilc-dynamic-training/blob/main/%s", "%s"),
}
root_doc = "index"
source_suffix = ".rst"
exclude_patterns = ["_build", ".venv", ".venv-*", "Thumbs.db", ".DS_Store"]
html_theme = "furo"
html_theme_options = {
    "source_repository": "https://github.com/marchexe/ilc-dynamic-training/",
    "source_branch": "main",
    "source_directory": "docs/",
}
html_title = project
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_extra_path = ["_extra"]


def _commit():
    sha = os.environ.get("GITHUB_SHA", "")
    if not sha:
        try:
            sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            sha = "unknown"
    return sha.strip()[:7] or "unknown"


rst_epilog = f".. |build_commit| replace:: ``{_commit()}``\n"
today_fmt = "%d %B %Y"
html_last_updated_fmt = "%d %B %Y"
# The hand-written pages in _extra are invisible to linkcheck; check them separately.
linkcheck_ignore = [
    r"^overview\.html",
    r"^log\.html",
    # Links into this repository (about 100) are many requests to one host and are rate-limited; they are
    # fixed commit links and are checked locally before each release.
    r"^https://github\.com/marchexe/ilc-dynamic-training/(blob|tree)/",
]
linkcheck_timeout = 15
linkcheck_retries = 1
linkcheck_workers = 8
linkcheck_anchors = False

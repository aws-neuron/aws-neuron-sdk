# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.

import datetime
import os
import re
import sys

sys.path.append(os.path.abspath("./_ext"))
sys.path.append(os.path.abspath("./nki/api"))
sys.path.append(os.path.abspath("./nki/_ext"))
sys.path.append(os.path.abspath("./frameworks/torch/torch-neuron/"))
sys.path.append(os.path.abspath("./_static"))


# get environment variables
def get_env_vars_from_gh():
    project_name = os.environ.get("GIT_PROJECT_NAME", "aws-neuron-sdk")
    branch_name = os.environ.get("GIT_BRANCH_NAME", "master")
    branch_name = "master" if branch_name == "latest" else branch_name

    return project_name, branch_name


def get_env_vars_from_rtd():
    branch_name = os.environ.get("READTHEDOCS_VERSION_NAME", "master")
    branch_name = "master" if branch_name == "latest" else branch_name

    project_name = "aws-neuron-sdk"
    if os.environ.get("READTHEDOCS_PROJECT") == "awsdocs-neuron-staging":
        project_name = "private-aws-neuron-sdk-staging"

    return project_name, branch_name


def get_env_vars():
    """Configure project and branch names based on environment"""
    if os.environ.get("READTHEDOCS") == "True":
        return get_env_vars_from_rtd()
    return get_env_vars_from_gh()


project_name, branch_name = get_env_vars()

# NOTE: NKI docs pinned from the private-nki-staging submodule (docs-src/nki)
# are copied into /nki by a MANUAL step, not from conf.py -- see the "Build the
# NKI docs" section of CONTRIBUTING.md. Keeping the copy out of conf.py ensures
# a build can never fail on it (e.g. when the submodule is absent, as on the
# public repo). The mount itself is excluded from discovery (exclude_patterns).


# -- NKI Library source-link pinning -----------------------------------------
#
# The NKI Library kernel API reference pages (nki/library/api/*.rst) link their
# "Source code for this kernel API can be found at" URLs into the separate
# aws-neuron/nki-library repo. Those pages are generated upstream and emit a
# git ref (historically `main`) baked into each URL, so the links drift from
# the code that actually shipped with a given Neuron release.
#
# Instead of maintaining the ref by hand across ~70 generated files, we stamp
# it at build time (see the source-read handler in setup()). The ref is derived
# from the docs version being built:
#   * a release build (RTD version "release-2.32.0" or "2.32.0") -> tag "2.32"
#   * master / latest / feature branches            -> NKILIB_LATEST_RELEASE
#
# Per release you only bump NKILIB_LATEST_RELEASE below (same cadence as the
# "Neuron X.YY.0 is released!" banner); release-* branches need no change.
#
# nki-library tags are "X.YY" (e.g. "2.32"); verified against the repo.
NKILIB_LATEST_RELEASE = "2.34"


def get_nkilib_ref():
    """Resolve the nki-library git ref for source links in this build."""
    match = re.match(r"(?:release-)?(\d+\.\d+)", branch_name or "")
    return match.group(1) if match else NKILIB_LATEST_RELEASE


nkilib_ref = get_nkilib_ref()

# Rewrite the ref segment of nki-library kernel-source URLs, scoped to the
# /src/nkilib_src/ path so repo-onboarding links (README.md, CONTRIBUTING.md)
# are left pointing at `main`. Matches whatever ref is currently in the source
# (`main`, a pinned tag, etc.) so it stays correct across regenerations.
_NKILIB_SRC_RE = re.compile(r"(nki-library/blob/)[^/]+(/src/nkilib_src/)")


def pin_nkilib_source_links(app, docname, source):
    """Sphinx 'source-read' handler: stamp the nki-library ref at build time."""
    if source and source[0]:
        source[0] = _NKILIB_SRC_RE.sub(rf"\g<1>{nkilib_ref}\g<2>", source[0])


# -- Project information -----------------------------------------------------

project = "AWS Neuron"
copyright = "{}, Amazon.com".format(datetime.datetime.now().year)
author = "AWS"
master_doc = "index"
html_title = "AWS Neuron Documentation"

# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    "sphinxcontrib.contentui",
    "nbsphinx",
    "sphinx.ext.extlinks",
    "sphinx.ext.intersphinx",
    "sphinx_plotly_directive",
    "df_tables",
    "sphinxcontrib.programoutput",
    "neuron_tag",
    "sphinx_design",
    "ablog",
    "sphinx.ext.viewcode",
    "sphinx.ext.napoleon",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "local_documenter",
    "archive",
    "sphinx_copybutton",
    "nki_directives",
    "sphinxcontrib.googleanalytics",
    "sphinxcontrib.datatemplates",
    "sphinxcontrib.spelling",
    "sphinx_tabs.tabs",
    "myst_parser",
    "sphinxext.opengraph",
]

# MyST (Markdown) support for vLLM Neuron docs (vllm-neuron/docs/).
# myst-parser registers the .md source suffix on load; we use include_patterns
# below to restrict Markdown discovery to vllm-neuron/docs/ only.
myst_enable_extensions = [
    "colon_fence",
    "deflist",
    "fieldlist",
    "substitution",
    "tasklist",
]
myst_heading_anchors = 4

# Restrict Markdown source discovery to vllm-neuron/docs/ so that root-level
# README.md, CONTRIBUTING.md, etc. are not accidentally built as Sphinx pages.
include_patterns = [
    '*.rst', '**/*.rst',
    '*.ipynb', '**/*.ipynb',
    'vllm-neuron/docs/**',
    'vllm-omni-neuron/docs/**',
]


_announcements_sidebar = [
    "navbar-logo.html",
    "search-field.html",
    "ablog/postcard.html",
    "ablog/recentposts.html",
    "ablog/tagcloud.html",
    "ablog/categories.html",
    "ablog/archives.html",
    "sbt-sidebar-nav.html",
]

_default_sidebar = [
    "navbar-logo.html",
    "search-field.html",
    "sbt-sidebar-nav.html",
]

html_sidebars = {
    # The announcements index (the ABlog "All Posts" page) matches both "**" and
    # "about-neuron/announcements/*". When two wildcard patterns match, Sphinx
    # warns and keeps the first one ("**"), so the index has always shown the
    # site navigation sidebar. This exact (no-wildcard) entry keeps that
    # behavior and removes the ambiguity warning. Do not point it at
    # _announcements_sidebar: the ABlog widgets push the site nav off-screen.
    "about-neuron/announcements/index": _default_sidebar,
    "**": _default_sidebar,
    "about-neuron/announcements/*": _announcements_sidebar,
}


# Add any paths that contain templates here, relative to this directory.
templates_path = [
    "_templates",
    "nki/_templates/",
    "_content-types/",
    "archive/inference-legacy/nxd-inference/_templates",
]

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = [
    '_build',
    '_backup-rn',
    '_backup-setup',
    '_content-types',
    '**.ipynb_checkpoints',
    '.venv',
    '_utilities',
    'nki/_templates',
    'neuron-runtime/explore/work-with-neff-files.rst',
    '.kiro', 
    '.git',
    # Content pinned from other repos is mounted under /docs-src (e.g. the
    # private-nki-staging submodule at docs-src/nki, sparse-checked-out to
    # docs/public/nki). These mounts are NOT built directly; their content is
    # copied to the site tree by a MANUAL pre-build step (e.g.
    # `python _utilities/nki_docs.py sync` copies docs-src/nki/docs/public/nki/**
    # -> nki/**; see CONTRIBUTING.md). Exclude /docs-src so Sphinx doesn't
    # discover the pinned trees twice (which would collide on labels/anchors).
    'docs-src',
    'docs-src/**',
    # Include fragments with no title. Sphinx also built each one as a page of
    # its own, which GA4 reported as "<no title>". `.. include::` still reads
    # excluded files, so the pages that include them are unaffected.
    'setup/install-templates/inf2/note-setup-libnrt-warning.rst',
    'setup/install-templates/trn1/dlami-notes.rst',
    'archive/setup/install-templates/inf1/note-setup-libnrt-warning.rst',
    'archive/setup/install-templates/inf1/neuron-pip-install.rst',
]
# llms.txt lives at the repo root and must be copied into the HTML output so
# Read the Docs serves it at /en/latest/llms.txt and, for the default version,
# at the project root (/llms.txt). Without this entry the file is never built.
html_extra_path = ['static', 'llms.txt']

# remove bash/python/ipython/jupyter prompts and continuations
copybutton_prompt_text = r">>> |\.\.\. |\$ |In \[\d*\]: | {2,5}\.\.\.: | {5,8}: "
copybutton_prompt_is_regexp = True

# nbsphinx_allow_errors = True
nbsphinx_execute = "never"

html_logo = "images/Site-Merch_Neuron-ML-SDK_Editorial.png"

# Site icon for browser tabs, bookmarks, search results, and link unfurls
# (Slack, Teams, and similar). Generated from images/NeuronStandalone.png at
# 48x48, the minimum size Google Search uses for result favicons.
html_favicon = "_static/favicon.ico"

# -- Open Graph (link preview cards) -----------------------------------------
# sphinxext-opengraph adds og:* tags to every page so Slack, Teams, LinkedIn,
# and similar apps show a preview card with the page title, a description from
# the page text, and the image below.
#
# On Read the Docs, READTHEDOCS_CANONICAL_URL is the URL of the version being
# built, so the staging project points at staging and public at public. Local
# builds fall back to the public "latest" URL.
ogp_site_url = os.environ.get(
    "READTHEDOCS_CANONICAL_URL",
    "https://awsdocs-neuron.readthedocs-hosted.com/en/latest/",
)
ogp_site_name = "AWS Neuron Documentation"

# Canonical URLs. Sphinx writes <link rel="canonical" href="{html_baseurl}{page}.html">
# into every page when html_baseurl is set. Point every build (latest, release
# versions, staging, PR previews) at the public "latest" copy of the same page, so
# search engines rank latest instead of old versioned copies. On latest itself
# this is a self-referencing canonical. Archived pages get no canonical tag (see
# noindex_archive_pages): they are noindex, and noindex should not be combined
# with a canonical that points at another URL. Unlike ogp_site_url, this is
# deliberately NOT READTHEDOCS_CANONICAL_URL, which is the URL of the version
# being built. Only builds made after this change carry the tag; published
# versions keep their existing HTML.
html_baseurl = "https://awsdocs-neuron.readthedocs-hosted.com/en/latest/"
# 1200x630 card generated from images/NeuronStandalone.png. Relative paths are
# resolved against ogp_site_url.
ogp_image = "_static/neuron-social-card.jpg"
ogp_image_alt = "AWS Neuron logo"
# Use the single site card, not per-page auto-generated cards (which need
# matplotlib and would replace ogp_image).
ogp_social_cards = {"enable": False}
# Keep each page's existing ".. meta:: :description:" as the only
# <meta name="description"> tag.
ogp_enable_meta_description = False
ogp_custom_meta_tags = [
    '<meta property="og:image:width" content="1200" />',
    '<meta property="og:image:height" content="630" />',
    '<meta name="twitter:card" content="summary_large_image" />',
]

napoleon_google_docstring = True

# Turn on figure/table numbering
numfig = True

# -- autodoc/autosummary options -------------------------------------------------

autosummary_generate = True  # Turn on sphinx.ext.autosummary


# -- more options -------------------------------------------------


projectblob = project_name + "/blob/" + branch_name
projecttree = project_name + "/tree/" + branch_name

extlinks = {
    "mxnet-neuron": (
        "https://github.com/aws-neuron/" + projectblob + "/neuron-guide/neuron-frameworks/mxnet-neuron/%s",
        None,
    ),
    "pytorch-neuron": (
        "https://github.com/aws-neuron/" + projectblob + "/neuron-guide/neuron-frameworks/pytorch-neuron/%s",
        None,
    ),
    "tensorflow-neuron": (
        "https://github.com/aws-neuron/" + projectblob + "/neuron-guide/neuron-frameworks/tensorflow-neuron/%s",
        None,
    ),
    "neuron-deploy": (
        "https://github.com/aws-neuron/" + projectblob + "/neuron-deploy/%s",
        None,
    ),
    "neuron-tools-tree": (
        "https://github.com/aws-neuron/" + projecttree + "/neuron-guide/neuron-tools/%s",
        None,
    ),
    "mxnet-neuron-src": (
        "https://github.com/aws-neuron/" + projectblob + "/src/examples/mxnet/%s",
        None,
    ),
    "pytorch-neuron-src": (
        "https://github.com/aws-neuron/" + projectblob + "/src/examples/pytorch/%s",
        None,
    ),
    "tensorflow-neuron-src": (
        "https://github.com/aws-neuron/" + projectblob + "/src/examples/tensorflow/%s",
        None,
    ),
    "neuron-gatherinfor-src": (
        "https://github.com/aws-neuron/" + projectblob + "/src/examples/neuron-gatherinfo/%s",
        None,
    ),
    "neuron-monitor-src": (
        "https://github.com/aws-neuron/" + projectblob + "/src/examples/neuron-monitor/%s",
        None,
    ),
    "compile-pt": (
        "https://github.com/aws-neuron/" + projectblob + "/archive/src/benchmark/pytorch/%s_compile.py",
        None,
    ),
    "benchmark-pt": (
        "https://github.com/aws-neuron/" + projectblob + "/archive/src/benchmark/pytorch/%s_benchmark.py",
        None,
    ),
    "llama-sample": (
        "https://github.com/aws-neuron/aws-neuron-samples/blob/master/torch-neuronx/transformers-neuronx/inference/%s.ipynb",
        None,
    ),
    'github':(f'https://github.com/aws-neuron/{project_name}/blob/{branch_name}/%s', None)
}


intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "torch": ("https://pytorch.org/docs/master/", None),
    "transformers": ("https://huggingface.co/docs/transformers/master/en/", None),
}

# -- sphinxcontrib.spelling options  --------------------------------------

spelling_lang='en_US'
tokenizer_lang='en_US'
spelling_word_list_filename='spelling_wordlist.txt' # acceptable dictionary words

# to run the spellcheck: sphinx-build -b spelling . _build/html 2>&1 | tee result_spelling.log
# and search for "Spell check:" in the result_spelling.log
# or search per sub-project ex: ".*nki.*Spell check:"
# keep adding known words into spelling_wordlist.txt

# -- Options for Theme  -------------------------------------------------

top_banner_message = "<b>Neuron 2.34.1 is released!</b> Check the <a class='reference internal' style='color:white;' href='https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/whats-new.html'>What's New</a> and <a class='reference internal' style='color:white;' href='https://awsdocs-neuron.readthedocs-hosted.com/en/latest/release-notes/index.html'>Release Notes</a> for more details."

html_theme = "sphinx_book_theme"
html_theme_options = {
    "repository_url": "https://github.com/aws-neuron/" + project_name,
    "use_issues_button": True,
    "use_repository_button": True,
    "use_download_button": True,
    "use_fullscreen_button": True,
    "use_edit_page_button": True,
    "home_page_in_toc": False,
    "repository_branch": branch_name,
    "announcement": top_banner_message,
    # "navbar_persistent": [],
}

html_additional_pages = {
    "search-google": "search-google.html",
}

html_context = {
    # ...
    "default_mode": "light"
}

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
# html_theme = 'sphinx_rtd_theme'

# html_theme_options = {
#
#    'navigation_depth': 3
# }


# html_theme = "pydata_sphinx_theme"
# html_theme_options = {
#   "use_edit_page_button": True,
# }

# html_context = {
#    "github_url": "https://github.com",
#    "github_user": "aws-neuron",
#    "github_repo": "private-aws-neuron-sdk-staging",
#    "github_version": "master",
#    "doc_path": "/",
# }

# -- Options for HTML output -------------------------------------------------

html_css_files = ["css/custom.css", "styles/sphinx-book-theme.css"]

# def setup(app):
#   app.add_css_file('css/custom.css')

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ["_static"]

plotly_include_source = False
plotly_html_show_source_link = False
plotly_html_show_formats = False
plotly_include_directive_source = False


# -- ABlog config -------------------------------------------------
blog_path = "about-neuron/announcements/index"
blog_post_pattern = "about-neuron/appnotes/*.rst"
blog_feed_length = 5
fontawesome_included = True
post_show_prev_next = False
post_auto_image = 1
post_auto_excerpt = 2
execution_show_tb = "READTHEDOCS" in os.environ

# --- Google Analytics Sphinx extension ---

googleanalytics_id = "G-2Q13EGB80H"

# --- for neuron-tag directive ---

rst_prolog = """

.. neuron-tag::


"""

rst_epilog = """

.. neuron-tag::

"""

# Exclude private github from linkcheck. Readthedocs only exposes the ssh-agent to the 'checkout' build step, which is too early for the linkchecker to run.
linkcheck_ignore = [
    r"http://localhost:\d+/",
    r"https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/announcements/neuron2.x/dlami-pytorch-introduce.html",
    r"https://github\.com/aws-neuron/private-aws-neuron-sdk-staging/",
    r"https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/announcements/neuron2.x/dlami-pytorch-introduce.html",
    r"https://awsdocs-neuron-staging.readthedocs-hosted.com/en/latest/frameworks/tensorflow/tensorflow-neuronx/setup/tensorflow-neuronx-install.html#install-tensorflow-neuronx",
    r"https://github.com/aws-neuron/aws-neuron-samples/tree/master/torch-neuronx#inference",
    r"https://github.com/aws-neuron/aws-neuron-samples/tree/master/torch-neuronx#training",
    r"https://github.com/aws/deep-learning-containers/blob/master/available_images.md#neuron-containers",
    r"https://github.com/aws-neuron/aws-neuron-sagemaker-samples/tree/master/inference/inf2-bert-on-sagemaker",
    r"https://github.com/awslabs/multi-model-server/blob/master/docs/management_api.md",
    r"https://github.com/aws-neuron/aws-neuron-samples/blob/master/torch-neuronx/training/dp_bert_hf_pretrain/run_dp_bert_large_hf_pretrain_bf16_s128.sh",
    r" https://github.com/pytorch/xla/blob/master/test/test_train_mp_mnist.py",
    r"https://github.com/pytorch/xla/blob/v1.10.0/TROUBLESHOOTING.md",
    r"https://github.com/tensorflow/docs/blob/master/site/en/r1/guide/saved_model.md",
    r"https://github.com/tensorflow/tensorflow/blob/master/tensorflow/compiler/xla/g3doc/index.md",
    r"https://github.com/pytorch/xla/blob/master/test/test_train_mp_mnist.py",
    r"https://github.com/aws-neuron/aws-neuron-samples/blob/master/torch-neuronx/transformers-neuronx/inference/meta-llama-2-13b-sampling.ipynb",
    r"https://github.com/aws-neuron/aws-neuron-sdk/blob/master/src/examples/pytorch/torch-neuronx/t5-inference-tutorial.ipynb",
    r"https://github.com/aws-neuron/aws-neuron-parallelcluster-samples/blob/master/examples/jobs/neuronx-nemo-megatron-llamav2-job.md",
    r"https://github.com/pytorch/PiPPy/blob/main/pippy/IR.py#L697",
    r"https://github.com/pytorch/pytorch/blob/main/torch/fx/_symbolic_trace.py#L241",
    r"https://github.com/pytorch/xla/blob/master/torch_xla/utils/checkpoint.py#L129",
    r"https://github.com/aws-neuron/neuronx-distributed/blob/main/src/neuronx_distributed/parallel_layers/layer_norm.py#L32",
    r"https://github.com/aws-neuron/aws-neuron-samples/blob/master/torch-neuronx/training/tp_dp_gpt_neox_hf_pretrain/tp_dp_gpt_neox_20b_hf_pretrain/tp_dp_gpt_neox_20b_hf_pretrain.py#L273C1-L289C55",
    r"https://awsdocs-neuron.readthedocs-hosted.com/en/latest/frameworks/torch/torch-neuronx/setup/pytorch-install.html#pytorch-neuronx-install",
    r"https://github.com/google-research/bert#user-content-pre-trained-models",
    r"https://github.com/google-research/bert#user-content-sentence-and-sentence-pair-classification-tasks",
    r"https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/instance-retirement.html",
    r"https://repost.aws/knowledge-center/eventbridge-notification-scheduled-events",
    r"https://github.com/aws-neuron/aws-neuron-samples/blob/master/torch-neuronx/training/tp_dp_gpt_neox_hf_pretrain/tp_dp_gpt_neox_20b_hf_pretrain/modeling_gpt_neox_nxd.py",
    r"https://github.com/aws-neuron/aws-neuron-samples/blob/master/torch-neuronx/training/tp_dp_gpt_neox_hf_pretrain/tp_dp_gpt_neox_20b_hf_pretrain/tp_dp_gpt_neox_20b_hf_pretrain.py",
    r"https://github.com/aws-neuron/aws-neuron-samples/blob/master/torch-neuronx/transformers-neuronx/inference/llama-3-8b-32k-sampling.ipynb",
]
linkcheck_exclude_documents = [
    r"src/examples/.*",
    "about-neuron/announcements/neuron1.x/announcements",
    r"release-notes/.*",
    r"containers/.*",
]
nitpicky = False


# -- Archived pages: keep them out of search engine indexes ------------------
# Every page under archive/ gets <meta name="robots" content="noindex, nofollow">.
# Pages that already set `:robots:` in their `.. meta::` block are skipped, so no
# page renders the tag twice. This also covers archived notebooks and any page
# moved into archive/ later. Do not use robots.txt for this: a Disallow stops
# crawlers from reading the page, so they never see the noindex tag.

ARCHIVE_ROBOTS = '<meta name="robots" content="noindex, nofollow" />\n'


# ABlog generates "Posts tagged ...", "Posts in ...", and similar collection
# pages under <blog_path>/ (for example about-neuron/announcements/index/tag/eol).
# They duplicate the posts, draw mostly crawler traffic, and get the same tag.
# The announcement posts themselves stay indexed.
NOINDEX_PREFIXES = ("archive/", "about-neuron/announcements/index/")


def noindex_archive_pages(app, pagename, templatename, context, doctree):
    """Add noindex/nofollow to archived pages and ABlog collection pages, and drop their canonical link."""
    if not pagename.startswith(NOINDEX_PREFIXES):
        return
    metatags = context.get("metatags", "")
    if 'name="robots"' not in metatags:
        context["metatags"] = metatags + ARCHIVE_ROBOTS
    # noindex pages should not also declare a canonical URL (see html_baseurl).
    context["pageurl"] = None


# -- Sphinx setup ------------------------------------------------------------


def setup(app):
    # Stamp the nki-library git ref into kernel-source links at build time.
    app.connect("source-read", pin_nkilib_source_links)
    # Add noindex/nofollow to archived pages (see noindex_archive_pages).
    app.connect("html-page-context", noindex_archive_pages)


# AI assistants

An AI assistant can run a test event for you, write an analysis script against the readers, read a job log, or explain what is in a file. It does this well only if it knows how js-contrib is set up. Two things give it that knowledge:

- **instruction files in your two folders**, `AGENTS.md` (with a `CLAUDE.md` that imports it), for assistants that work in your terminal and on your files (Claude Code, OpenAI Codex, Cursor, GitHub Copilot and others): one in your copy of the examples, for **running** X-SCAPE, and one at the top of your [js-analysis](https://github.com/jhputschke/js-analysis) clone, for **analysing** the files;
- **this website as plain Markdown**, [`llms.txt`](https://jhputschke.github.io/js-contrib/llms.txt) and [`llms-full.txt`](https://jhputschke.github.io/js-contrib/llms-full.txt), for any assistant that can read a web page or a file: claude.ai, ChatGPT, Gemini and others.

## Coding agents: start them in the folder of the task

Your two folders ([Choose your setup](https://jhputschke.github.io/js-contrib/install/#two-folders-of-yours-the-examples-and-the-analyses)) each hold an instruction file. Start the assistant in the one that fits what you want:

| to                                   | start in                                      | its file tells the assistant                                                                                                                        |
| ------------------------------------ | --------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| run events and productions           | your copy of the examples (`xscape-examples`) | the commands per installation, a first test, the drivers, campaigns and stage 2, the output files, the rules                                        |
| analyse the files, write an analysis | your js-analysis clone                        | the environment per setup, a first check, the map of the analyses, the readers and their building blocks, decay levels and errors, Rivet, the rules |

```bash
xscape-examples ~/xscape/examples      # once; in the container: xscape-examples /work/examples
git clone https://github.com/jhputschke/js-analysis.git ~/xscape/js-analysis   # once
cd ~/xscape/examples                   # to run; or: cd ~/xscape/js-analysis to analyse
claude                                 # Claude Code; or codex, cursor-agent, ...
```

Each file points to the other, so an assistant started for one task can look the other up: the examples' file names js-analysis and where its clone is, and js-analysis's file finds the examples' through `jetscape.paths` in every setup (`$(python -c 'from jetscape import paths; print(paths.examples_dir())')/AGENTS.md`). The rules are the same in both: test with one or two events first, start no campaign without your go, never write into the installation, do not treat oversamples as events, look options up instead of guessing.

Then ask in plain words, for example:

- In the examples: "Run one one-stage Au+Au event, then two Au+Au jet events with seed 1, hadronize them with 200 oversamples, and check the logs."
- In js-analysis: "Analyse the Au+Au event in `~/xscape/out_auau`", "What is in `out/AuAu_0_10_jet_seed0001_particlize.h5`?", "Write a script that reads this campaign and makes the wake in Δφ, with errors."

| assistant                                                          | file it reads                                                                                               |
| ------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------- |
| Claude Code                                                        | `CLAUDE.md`, which imports `AGENTS.md`                                                                      |
| OpenAI Codex, Cursor, GitHub Copilot, and most other coding agents | `AGENTS.md`                                                                                                 |
| Gemini CLI                                                         | `GEMINI.md` by default: set `AGENTS.md` as its context file in the settings, or tell it to read `AGENTS.md` |
| any other                                                          | tell it: "read `AGENTS.md` first"                                                                           |

`CLAUDE.md` is Claude Code's own file name; other assistants do not look for it. `AGENTS.md` is the name most tools share, which is why the text lives there and `CLAUDE.md` only points to it. Change `AGENTS.md` if you want to add rules of your own (your cluster's batch system, where your data are); in the js-analysis clone, keep such changes out of what you commit, or in a branch of your own.

If your copy has no `AGENTS.md`

The files ship with the examples from 2026-11-12 on (later images and wheels). For an older installation, download them into your copy:

```bash
cd ~/xscape/examples
B=https://raw.githubusercontent.com/jhputschke/js-contrib/main/contribs/PyJetscape/example
curl -LO $B/AGENTS.md -LO $B/CLAUDE.md
```

**With the container** the assistant runs on the host and X-SCAPE in the image, so it wraps every command in `docker run` or `apptainer exec`; the instruction file shows how. Tell it your image (`jhputschke/xscape-prod:cu126`, or the `.sif` file) and which host directory is `/work`. **In a source checkout** the examples' files are in `contribs/PyJetscape/example`, and work the same way when the assistant is started there.

## Chat assistants: give them `llms.txt`

An assistant without access to your files can still answer from the documentation. [`llms.txt`](https://jhputschke.github.io/js-contrib/llms.txt) is the index of this site for language models ([llmstxt.org](https://llmstxt.org)): a short description and one line per page, each linking to that page as Markdown.

- **With web access** (claude.ai, ChatGPT, Gemini): put the address in your question. "Using https://jhputschke.github.io/js-contrib/llms.txt, how do I run the O+O production on a SLURM cluster with Apptainer?" The assistant reads the index and then the pages it needs.
- **A single page as Markdown:** add `index.md` to its address, e.g. `https://jhputschke.github.io/js-contrib/run/auau-one-stage/index.md`. This is smaller and cleaner than the HTML page.
- **The whole site in one file:** [`llms-full.txt`](https://jhputschke.github.io/js-contrib/llms-full.txt), 1.2 MB, roughly 300 000 tokens. That is more than most chat models take in one conversation. Use it where the assistant searches an uploaded file instead of reading all of it (a Claude project, a custom GPT, NotebookLM), or with a model that has a context of a million tokens.
- **For commands,** also paste the instruction file of the task: [js-contrib's `AGENTS.md`](https://github.com/jhputschke/js-contrib/blob/main/contribs/PyJetscape/example/AGENTS.md) to run X-SCAPE, [js-analysis's `AGENTS.md`](https://github.com/jhputschke/js-analysis/blob/main/AGENTS.md) to analyse. Each is short and holds the rules and the per-setup command forms.

## What to check yourself

- **Physics numbers.** The analysis scripts are examples, not vetted results ([Analyse](https://jhputschke.github.io/js-contrib/analysis/index.md)). Ask the assistant for the cuts, the number of events and the error it used, and check a result against a second method before you rely on it.
- **Options and names.** Assistants invent plausible options, XML tags and dataset names. The truth is `--help`, the folder's `README.md`, and `h5_inspect.py` for a file.
- **What actually ran.** Ask for the exact command and the log lines that show the result. A line `No CUDA device found` means the run was on the CPU, which is slow and not the same numbers.
- **Cost.** A campaign takes hours of GPU time and many GB of disk. Decide that yourself; the instruction file tells the assistant to ask first.

How the two `llms` files are made: [Building this site](https://jhputschke.github.io/js-contrib/reference/site/#llmstxt).

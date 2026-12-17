What to look at, and why

results/process_notebook.ipynb  The main analysis, already executed. Start here. It follows the assignment sections (abstract through conclusion).
results/helpers.py              Features, models, scoring and bootstrap code that the notebook imports.
src/build_features.py           Rebuilds the clean tables from the nflverse play-by-play and combines them with my original table.
src/Milestone_4_Week_12_Revision.ipynb  My earlier model revision. It shows how the model changed.

To rerun: pip install -r src/requirements.txt, then open results/process_notebook.ipynb (run from the project_glaser folder or from results).
The heavy steps are cached in results/cache. Delete that folder to recompute everything (about 2 minutes).

Raw play-by-play (public, about 350 MB, not copied here):
- https://github.com/nflverse/nflverse-data/releases/tag/pbp
- https://github.com/nflverse/nfldata (games.csv has the spread)
build_features.py downloads these into data/raw/ if they are missing.

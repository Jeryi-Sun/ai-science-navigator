# Question lookup

Run the question browser from the repository root. The data directory contains the extracted analysis archive.

```bash
python3 website/paper_site.py --data ../ai-science-navigator-data --port 8810
```

Enter a public question identifier to compare the original and reviewed ratings, see how the proposed AI output relates to the research goal, and consult published references where available. The standalone browser reads these references from the analysis archive. Add `--library-url` with the base URL of a reviewed, public Navigator installation to enable full dossier links. [Local question lookup](http://127.0.0.1:8810/paper)

## Add the lookup to an existing Navigator installation

The integration patch adds a link from the browser to the analysis and a return link from each public question. The existing installation must serve the matching reviewed library in read-only mode. From that installation's project root, point `RELEASE_WEB` to this repository's `website/` directory and apply the patch.

```bash
git apply --unidiff-zero --check "$RELEASE_WEB/explorer-integration.patch"
git apply --unidiff-zero "$RELEASE_WEB/explorer-integration.patch"
cp "$RELEASE_WEB/paper_site.py" "$RELEASE_WEB/paper.css" "$RELEASE_WEB/paper_links.json" observatory_app/
```

Set `OBSERVATORY_PAPER_DATA` to the analysis directory, `OBSERVATORY_LIBRARY_DB` to the reviewed SQLite database, and `OBSERVATORY_PAPER_SOURCE_RELEASE` to that database's verified release identifier. The server checks the identifier before enabling the links. Start the browser with its normal read-only launch command.

In read-only library mode, question details, filters and exports use the public edition identifier and omit runtime model, cohort and credential fields. Set `OBSERVATORY_PRIVATE_MODEL_NAMES` in the service environment to the comma-separated model identifiers used by the installation. The public view also masks those names in free text. These protections apply when the optional analysis directory is unavailable.

The routes under `/paper/download/` serve the data guide, file index and public question table. To enable ZIP downloads, place the two versioned archives alongside the analysis directory. The optional `github` and `zenodo` entries in `paper_links.json` accept the published software URL and version-specific data DOI URL.

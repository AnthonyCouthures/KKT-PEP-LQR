# Web page

A static page to explore the worst cases of the paper in a browser: no server, no Python, no external
library. `index.html`, `app.js` and `app.css` are the page; `data/*.js` are the stored SDP solutions, written by

```bash
python -m kkt_pep.web
```

from `data/<sweep>/worst_cases.jsonl` (rerun it after recomputing a sweep; `tests/test_web.py` checks that
they agree). The page solves no SDP: it shows the stored ones and computes the closed forms of the paper
and the Riccati recursion itself (ports of `closed_forms.py` and `lqr.py`, checked against them).

## Viewing it

* **From this repository:** open `index.html` in a browser (works from the disk), or serve the folder,
  e.g. `python -m http.server --directory docs`.
* **GitHub Pages:** in the repository settings, Pages, deploy from branch `main`, folder `/docs`. The page is
  then at `https://<user>.github.io/KKT-PEP-LQR/`. (Pages needs a public repository on a free plan.)
* **Inside another website** (this is how it runs on anthonycouthures.github.io): copy `app.js`, `app.css`
  and `data/` into one folder of the site, then put on the page

  ```html
  <link rel="stylesheet" href="app.css">
  <div id="kkt-pep-app"></div>
  <script src="app.js?v=1"></script>
  ```

  The data is loaded from `data/` next to `app.js`, and the `?v=` of the script is passed on to the data
  files: change it after copying new files so browsers do not keep old ones. All classes start with `kkt-`.
  The colors are the `--kkt-*` CSS variables of `app.css`: the neutral ones follow the site's `--site-*`
  variables and Bootstrap's `--bs-primary` when they exist, and a site can override any of them, e.g. the
  series colors in its dark theme.
* **Embedded as a frame:** with GitHub Pages on,

  ```html
  <iframe src="https://anthonycouthures.github.io/KKT-PEP-LQR/" width="100%" height="1500"
          style="border:0" title="Worst-case LQR explorer"></iframe>
  ```

`index.html` follows the reader's light or dark mode.

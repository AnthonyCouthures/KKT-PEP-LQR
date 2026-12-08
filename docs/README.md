# Web page

A static page to explore the worst cases of the paper in a browser: no server, no Python, no external
library. `index.html` and `app.js` are the page; `data/*.js` are the stored SDP solutions, written by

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
* **On another website:** copy the whole folder (`index.html`, `app.js`, `data/`) anywhere and link to it,
  or embed the GitHub Pages version:

  ```html
  <iframe src="https://anthonycouthures.github.io/KKT-PEP-LQR/" width="100%" height="1500"
          style="border:0" title="Worst-case LQR explorer"></iframe>
  ```

The page follows the reader's light or dark mode.

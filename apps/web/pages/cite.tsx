import { useState } from "react";

import Layout from "../components/Layout";
import { useSession } from "../lib/useSession";

const REFERENCE =
  'M. J. T. Tan, V. G. Hinostroza Fuentes, N. Yerra, M. Kapetanaki, P. Rashidi, K. Huang, and P. V. Benos, ' +
  '"DiSTILL: A Hybrid Cloud-HPC Workflow System for Reproducible Spatial Transcriptomics Analysis," in ' +
  "Proc. IEEE Conference on Computational Intelligence in Bioinformatics and Computational Biology (CIBCB), 2026.";

const BIBTEX = `@inproceedings{tan2026distill,
  title     = {{DiSTILL}: A Hybrid Cloud-HPC Workflow System for
               Reproducible Spatial Transcriptomics Analysis},
  author    = {Tan, Myles Joshua Toledo and Hinostroza Fuentes, Vasco Gerardo
               and Yerra, Nikhil and Kapetanaki, Maria and Rashidi, Parisa
               and Huang, Kejun and Benos, Panayiotis V.},
  booktitle = {2026 IEEE Conference on Computational Intelligence in
               Bioinformatics and Computational Biology (CIBCB)},
  year      = {2026}
}`;

type CopyState = "idle" | "copied" | "failed";

async function copyText(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    return false;
  }
}

export default function Cite() {
  const session = useSession();
  const [bibState, setBibState] = useState<CopyState>("idle");
  const [refState, setRefState] = useState<CopyState>("idle");

  async function handleCopy(text: string, setState: (state: CopyState) => void) {
    setState((await copyText(text)) ? "copied" : "failed");
  }

  const label = (state: CopyState, idle: string) =>
    state === "copied" ? "Copied" : state === "failed" ? "Select and copy it by hand" : idle;

  return (
    <Layout title="How to cite" user={session.user} isAdmin={session.isAdmin} onSignedOut={session.clear}>
      <div className="page-header">
        <div>
          <h1>Cite DiSTILL</h1>
          <p className="lede">If DiSTILL ran analyses for your paper, please cite the system paper below.</p>
        </div>
      </div>

      <section className="panel" aria-labelledby="reference-title">
        <div className="panel-header" style={{ maxWidth: 760 }}>
          <h2 id="reference-title" className="section-title">
            Reference
          </h2>
          <button type="button" className="ghost small" onClick={() => handleCopy(REFERENCE, setRefState)}>
            {label(refState, "Copy reference")}
          </button>
        </div>
        <p className="reference">
          M. J. T. Tan, V. G. Hinostroza Fuentes, N. Yerra, M. Kapetanaki, P. Rashidi, K. Huang, and P. V. Benos,
          &ldquo;DiSTILL: A Hybrid Cloud-HPC Workflow System for Reproducible Spatial Transcriptomics Analysis,&rdquo;
          in <em>Proc. IEEE Conference on Computational Intelligence in Bioinformatics and Computational Biology
          (CIBCB)</em>, 2026.
        </p>
        <p className="small muted">
          M. J. T. Tan and V. G. Hinostroza Fuentes contributed equally. Page numbers and DOI will be added once the
          paper is listed in IEEE Xplore.
        </p>
      </section>

      <section className="panel" aria-labelledby="bibtex-title">
        <div className="panel-header" style={{ maxWidth: 860 }}>
          <h2 id="bibtex-title" className="section-title">
            BibTeX
          </h2>
          <button type="button" className="ghost small" onClick={() => handleCopy(BIBTEX, setBibState)}>
            {label(bibState, "Copy BibTeX")}
          </button>
        </div>
        <pre className="bibtex">{BIBTEX}</pre>
      </section>

      <section className="panel" aria-labelledby="code-title">
        <h2 id="code-title" className="section-title">
          Source code
        </h2>
        <p>
          The reference implementation is at{" "}
          <a href="https://github.com/theocsav/DiSTILL">github.com/theocsav/DiSTILL</a>.
        </p>
      </section>
    </Layout>
  );
}

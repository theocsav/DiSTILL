import { useEffect, useState, type FormEvent } from "react";
import Link from "next/link";
import { useRouter } from "next/router";

import Layout from "../components/Layout";
import Tissue from "../components/Tissue";
import { Field, Notice, type NoticeState } from "../components/ui";
import { errorMessage, fetchMe, login } from "../lib/api";

/** Only follow same-site relative redirects such as /runs/3. */
function safeNext(value: unknown): string {
  return typeof value === "string" && value.startsWith("/") && !value.startsWith("//") ? value : "/";
}

export default function Login() {
  const router = useRouter();
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [notice, setNotice] = useState<NoticeState>(null);
  const [loading, setLoading] = useState(false);
  const next = safeNext(router.query.next);

  useEffect(() => {
    if (!router.isReady) {
      return;
    }
    fetchMe()
      .then(() => router.replace(next))
      .catch(() => undefined);
  }, [router, next]);

  async function handleLogin(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!username.trim() || !password) {
      setNotice({ tone: "warn", text: "Enter a username and password to continue." });
      return;
    }
    setNotice(null);
    setLoading(true);
    try {
      await login(username.trim(), password);
      router.push(next);
    } catch (error) {
      setNotice({ tone: "bad", text: errorMessage(error) });
    } finally {
      setLoading(false);
    }
  }

  return (
    <Layout title="Sign in" fullBleed>
      <div className="auth-split">
        <section className="auth-story">
          <Link href="/" className="wordmark">
            DiSTILL
          </Link>
          <Tissue />
          <div>
            <h1>From tissue sections to niche programs, on the cluster.</h1>
            <p className="lede">
              Pick a dataset and a preset, and DiSTILL writes the SLURM job, sends it to HiPerGator and brings the
              report back.
            </p>
          </div>
        </section>
        <section className="auth-form-side">
          <form className="signin-form" onSubmit={handleLogin}>
            <h2>Sign in</h2>
            <Notice notice={notice} />
            <Field label="Username or email" htmlFor="username">
              <input
                id="username"
                autoComplete="username"
                autoFocus
                value={username}
                onChange={(event) => setUsername(event.target.value)}
              />
            </Field>
            <Field label="Password" htmlFor="password">
              <input
                id="password"
                type="password"
                autoComplete="current-password"
                value={password}
                onChange={(event) => setPassword(event.target.value)}
              />
            </Field>
            <button type="submit" className="block" disabled={loading}>
              {loading ? "Signing in…" : "Sign in"}
            </button>
            <p className="muted">No account yet? A lab admin can create one for you.</p>
            <p className="muted">
              Using DiSTILL in a paper? <Link href="/cite">See how to cite it</Link>
            </p>
          </form>
        </section>
      </div>
    </Layout>
  );
}

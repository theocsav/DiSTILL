import Link from "next/link";
import { useRouter } from "next/router";
import { FormEvent, useEffect, useState } from "react";

import Layout from "../../components/Layout";
import { Field, Notice, type NoticeState } from "../../components/ui";
import { createUser, errorMessage } from "../../lib/api";
import { useSession } from "../../lib/useSession";

export default function CreateUserPage() {
  const router = useRouter();
  const session = useSession();
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [role, setRole] = useState<"user" | "admin">("user");
  const [notice, setNotice] = useState<NoticeState>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (session.user === null) {
      router.replace("/login?next=/users/create");
    }
  }, [session.user, router]);

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!username.trim() || !password) {
      setNotice({ tone: "warn", text: "Username and password are required." });
      return;
    }
    if (password !== confirmPassword) {
      setNotice({ tone: "warn", text: "Passwords do not match." });
      return;
    }
    setNotice(null);
    setLoading(true);
    try {
      const created = await createUser({ username: username.trim(), password, role });
      setNotice({ tone: "ok", text: `Created ${created.role} account ${created.username}.` });
      setUsername("");
      setPassword("");
      setConfirmPassword("");
      setRole("user");
    } catch (error) {
      setNotice({ tone: "bad", text: errorMessage(error) });
    } finally {
      setLoading(false);
    }
  }

  return (
    <Layout title="Create user" user={session.user} isAdmin={session.isAdmin} onSignedOut={session.clear}>
      <div className="auth-layout">
        <section className="panel auth-panel">
          <h1>Create user</h1>
          {session.user && !session.isAdmin ? (
            <Notice notice={{ tone: "warn", text: "Only administrators can create accounts." }} />
          ) : (
            <p className="muted">New accounts can sign in immediately.</p>
          )}

          <Notice notice={notice} onDismiss={() => setNotice(null)} />

          <form className="auth-form" onSubmit={handleSubmit}>
            <Field label="Username or email" htmlFor="new-username">
              <input
                id="new-username"
                autoComplete="off"
                value={username}
                onChange={(event) => setUsername(event.target.value)}
              />
            </Field>
            <Field label="Password" htmlFor="new-password">
              <input
                id="new-password"
                type="password"
                autoComplete="new-password"
                value={password}
                onChange={(event) => setPassword(event.target.value)}
              />
            </Field>
            <Field label="Confirm password" htmlFor="confirm-password">
              <input
                id="confirm-password"
                type="password"
                autoComplete="new-password"
                value={confirmPassword}
                onChange={(event) => setConfirmPassword(event.target.value)}
              />
            </Field>
            <Field label="Role">
              <div className="segmented">
                <button type="button" className={role === "user" ? "active" : ""} onClick={() => setRole("user")}>
                  User
                </button>
                <button type="button" className={role === "admin" ? "active" : ""} onClick={() => setRole("admin")}>
                  Admin
                </button>
              </div>
            </Field>
            <button type="submit" className="block" disabled={loading || !session.isAdmin}>
              {loading ? "Creating…" : "Create user"}
            </button>
            <Link className="link center" href="/">
              Back to runs
            </Link>
          </form>
        </section>
      </div>
    </Layout>
  );
}

import Head from "next/head";
import Link from "next/link";
import { useRouter } from "next/router";
import type { ReactNode } from "react";

import { errorMessage, logout } from "../lib/api";

type NavItem = { href: string; label: string; match: (path: string) => boolean };

const NAV: NavItem[] = [
  { href: "/", label: "Runs", match: (path) => path === "/" || path.startsWith("/runs") },
  { href: "/datasets/upload", label: "Datasets", match: (path) => path.startsWith("/datasets") },
];

type LayoutProps = {
  title?: string;
  /** undefined while the session check is in flight. */
  user?: string | null;
  isAdmin?: boolean;
  onSignedOut?: () => void;
  onError?: (message: string) => void;
  /** No side menu (public progress page). */
  bare?: boolean;
  /** The page draws the whole screen itself (sign-in). */
  fullBleed?: boolean;
  children: ReactNode;
};

export default function Layout({
  title,
  user,
  isAdmin,
  onSignedOut,
  onError,
  bare = false,
  fullBleed = false,
  children,
}: LayoutProps) {
  const router = useRouter();
  const pageTitle = title ? `${title} | DiSTILL` : "DiSTILL";

  async function handleSignOut() {
    try {
      await logout();
      onSignedOut?.();
      router.push("/login");
    } catch (error) {
      onError?.(errorMessage(error));
    }
  }

  const head = (
    <Head>
      <title>{pageTitle}</title>
      <meta name="viewport" content="width=device-width, initial-scale=1" />
      <meta name="description" content="DiSTILL: reproducible cloud-HPC workflows for spatial transcriptomics." />
    </Head>
  );

  if (fullBleed) {
    return (
      <>
        {head}
        <main>{children}</main>
      </>
    );
  }

  if (bare) {
    return (
      <>
        {head}
        <div className="bare-top">
          <Link href="/" className="wordmark">
            DiSTILL
          </Link>
        </div>
        <main className="page bare">{children}</main>
      </>
    );
  }

  return (
    <>
      {head}
      <div className="shell">
        <nav className="sidebar" aria-label="Main">
          <Link href="/" className="wordmark">
            DiSTILL
          </Link>
          <div className="nav">
            {NAV.map((item) => {
              const active = item.match(router.pathname);
              return (
                <Link
                  key={item.href}
                  href={item.href}
                  className={`nav-link ${active ? "active" : ""}`}
                  aria-current={active ? "page" : undefined}
                >
                  {item.label}
                </Link>
              );
            })}
          </div>
          <div className="sidebar-foot">
            <Link
              href="/cite"
              className={router.pathname === "/cite" ? "active" : ""}
              aria-current={router.pathname === "/cite" ? "page" : undefined}
            >
              How to cite
            </Link>
            {user ? (
              <>
                <span className="break">Signed in as {user}</span>
                {isAdmin ? <Link href="/users/create">Create user</Link> : null}
                <button type="button" className="text-button" onClick={handleSignOut}>
                  Sign out
                </button>
              </>
            ) : user === null ? (
              <Link href="/login">Sign in</Link>
            ) : null}
          </div>
        </nav>
        <div className="content">
          <main className="page">{children}</main>
          <footer className="site-footer">
            <p>
              <span>Made by Vasco Hinostroza</span>
              <a href="https://github.com/theocsav">GitHub</a>
              <a href="https://www.linkedin.com/in/vasco-hinostroza/">LinkedIn</a>
              <a href="https://www.researchgate.net/profile/Vasco-Hinostroza-Fuentes">ResearchGate</a>
              <a href="mailto:vasco.hinostroza@ufl.edu">vasco.hinostroza@ufl.edu</a>
            </p>
          </footer>
        </div>
      </div>
    </>
  );
}
